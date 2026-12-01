"""Single-agent macro decisions around RaceTask."""
from collections import Counter
from dataclasses import replace
import json
from math import expm1, log
import time
import numpy as np

from env.spaces import SpaceSpec
from tasks.contracts import TaskStep
from hierarchical import COEFFICIENT_COSTS, high_level_reward_contract
from hierarchical.selectors import SkillExecutor, CompositionExecutor, make_selector, geometry_annotation
from hierarchical.composition import (CompositionExecution, coefficient_transform, hierarchical_action_spec,
                                      execution_coefficients, valid_duration_index, validate_execution_coefficients)


class HierarchicalTask:
    hierarchical = True

    def __init__(self, task, bank, config, *, evaluation=False):
        if len(task.possible_agents) != 1 or task.fixed_policy_agents:
            raise ValueError('Initial hierarchical task requires one solo racer')
        self.task, self.bank, self.config = task, bank, config
        self.high_level_reward = high_level_reward_contract(config)
        costs = self.high_level_reward or {}
        self.decision_cost = costs.get('decision_cost', 0.)
        self.coefficient_costs = {key: costs[key] for key in COEFFICIENT_COSTS if key in costs}
        self.aid = task.possible_agents[0]
        self.composition = config.get('composition', {})
        self.distribution = self.composition.get('distribution', 'categorical')
        self.n_skills = len(bank.manifest)
        layers = tuple(entry['layer'] for entry in getattr(bank, 'layer_contract', ()))
        self.action_contract = hierarchical_action_spec(config, layers=layers, n_skills=self.n_skills)
        self.composition_layout = self.action_contract.layout if self.action_contract.layerwise else None
        self.duration_layout = self.action_contract.duration_layout
        self.categorical = self.action_contract.categorical
        self.backend = self.action_contract.backend
        self.temperature = float(self.composition.get('temperature', 1.))
        if not np.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError('Composition temperature must be finite and positive')
        self.influence_every = self.composition.get('influence_every', 0)
        if type(self.influence_every) is not int or self.influence_every < 0:
            raise ValueError('Composition influence_every must be a nonnegative macro decision count')
        interval = config.get('interval', 5)
        self.executor = (SkillExecutor(bank, interval) if self.categorical else
                         CompositionExecutor(bank, interval, spec=self.action_contract))
        self.gamma = float(config.get('gamma', .99))
        if not 0 < self.gamma <= 1:
            raise ValueError('LL gamma must be in (0, 1]')
        scale = config.get('dwell_time_scale_seconds', 1.0)
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not np.isfinite(scale) or scale <= 0:
            raise ValueError('dwell_time_scale_seconds must be finite and positive')
        self.dwell_scale = float(scale)
        self.preview = dict(config.get('preview', {}))
        if type(self.preview.get('enabled', False)) is not bool:
            raise ValueError('HL preview enabled must be boolean')
        if self.preview.get('enabled', False):
            count = self.preview.get('samples', 20)
            if type(count) is not int or count < 1:
                raise ValueError('HL preview samples must be a positive integer')
            for key, default in (('spacing_m', .6), ('curvature_scale', 1.), ('width_scale', 1.)):
                value = self.preview.get(key, default)
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
                    raise ValueError(f'HL preview {key} must be finite and positive')
                self.preview[key] = float(value)
            self.preview['samples'] = count
        self.action_dim = self.action_contract.action_dim
        self.selector = self._make_selector()
        if not self.categorical and self.selector is not None and not evaluation:
            raise ValueError('Composition baselines are evaluation-only')
        history_dim = self.n_skills * (len(self.action_contract.layers) or 1)
        self.dim = bank.obs_dim + history_dim + 1 + bank.action_dim + (2 * self.preview['samples'] if self.preview.get('enabled', False) else 0)
        self.selector_rng = np.random.default_rng(np.random.SeedSequence([int(task.env.seed), 0x48524c]))
        self.dwell_seconds = 0.
        self._snapshot = None
        self.last_duration = 0
        self.total_ll = self.total_hl = self.total_seconds = self.episodes = 0
        self.selection_counts = np.zeros(self.n_skills, dtype=np.int64)
        self.execution_counts = np.zeros(self.n_skills, dtype=np.int64)
        self.transitions = np.zeros((self.n_skills, self.n_skills), dtype=np.int64)
        self.annotations = None
        self.ll_inference_seconds = 0.

    def _make_selector(self, seed=0):
        return make_selector(self.config.get('selector', {}), self.bank.manifest, seed,
                             composition=None if self.categorical else self.composition,
                             layers=self.action_contract.layers)

    def __getattr__(self, name):
        if name == 'task':
            raise AttributeError(name)
        return getattr(self.task, name)

    @property
    def spec(self):
        original = self.task.spec
        contract = {'version': 2, 'low_level': original.observation_contracts[self.aid],
                    'extensions': ['active_skill_one_hot', 'tanh_dwell_seconds', 'previous_action'],
                    'dwell_time_scale_seconds': self.dwell_scale,
                    'preview': self.preview,
                    'reset': {'active_skill': 'all_zero', 'since_switch': 0, 'previous_action': 0}}
        if not self.categorical:
            contract['extensions'][0] = 'previous_composition_coefficients'
            contract['composition_distribution'] = self.distribution
            if self.backend == 'shared_residual':
                contract['residual_layers'] = self.bank.layer_contract
            else:
                contract['composition_backend'] = self.backend
            contract['reset'] = {'composition': 'all_zero', 'since_dominant_change': 0, 'previous_action': 0}
            if self.composition_layout:
                contract['extensions'][0] = 'previous_layerwise_composition_coefficients'
                contract['composition_layout'] = self.composition_layout
        if self.duration_layout:
            contract['duration'] = self.duration_layout
        space = self.action_space(self.aid)
        return replace(original, observation_dims={self.aid: self.dim},
            observation_contracts={self.aid: contract},
            action_lows={self.aid: space.low}, action_highs={self.aid: space.high})

    def observation_space(self, agent):
        return SpaceSpec((self.dim,), -np.inf, np.inf)

    def action_space(self, agent):
        if durations := self.action_contract.durations:
            low = 0 if self.categorical or self.action_contract.simplex else -np.inf
            high = self.n_skills - 1 if self.categorical else 1 if self.action_contract.simplex else np.inf
            width = self.action_contract.composition_dim
            return SpaceSpec((self.action_dim,), [low] * width + [0], [high] * width + [len(durations) - 1],
                             dtype=np.int64 if self.categorical else np.float32)
        if self.categorical:
            return SpaceSpec((1,), 0, self.n_skills - 1, dtype=np.int64)
        return SpaceSpec((self.action_dim,), 0 if self.action_contract.simplex else -np.inf,
                         1 if self.action_contract.simplex else np.inf)

    def observation(self, ll):
        state = self.executor.state
        one_hot = np.zeros(self.n_skills, dtype=np.float32)
        if not self.categorical:
            one_hot = self.executor.coefficients.reshape(-1)
        elif state.active >= 0:
            one_hot[state.active] = 1
        parts = [ll, one_hot, [np.tanh(self.dwell_seconds / self.dwell_scale)], self.executor.last_action]
        if self.preview.get('enabled', False):
            geometry = self.task.env._track_preview_geometry
            if geometry is None:
                raise ValueError('HL preview requires existing track preview geometry')
            position = self.task.env.get_agent_state(self.aid).pose[:2]
            preview = geometry.preview(position, self.preview['samples'], spacing=self.preview['spacing_m'])
            parts.extend((preview['curvature'] / self.preview['curvature_scale'],
                          preview['width'] / self.preview['width_scale']))
        return np.concatenate(parts).astype(np.float32)

    def snapshot(self, snapshot):
        return replace(snapshot, observations={aid: self.observation(obs) for aid, obs in snapshot.observations.items()})

    def reset(self, *, seed=None, options=None):
        snapshot = self.task.reset(seed=seed, options=options)
        self.executor.reset()
        self.last_duration = 0
        self.trace = []
        if not self.categorical and self.config.get('record_trajectory', False):
            self.composition_trace = []
        elif (self.duration_layout or self.decision_cost) and self.config.get('record_trajectory', False):
            self.skill_trace = []
        self.composition_count = 0
        layer_shape = self.action_contract.layer_shape
        shape = (*layer_shape, self.n_skills)
        self.composition_sum = np.zeros(shape)
        self.composition_abs_sum = np.zeros(shape)
        self.composition_outer = np.zeros((*shape, self.n_skills))
        self.composition_min = np.full(shape, np.inf)
        self.composition_max = np.full(shape, -np.inf)
        self.composition_entropy, self.residual_entropy, self.composition_change = (np.zeros(layer_shape) for _ in range(3))
        self.composition_effective, self.negative_count, self.zero_residual = (np.zeros(layer_shape) for _ in range(3))
        if self.composition_layout:
            self.layer_selection_counts = np.zeros(shape, dtype=np.int64)
            self.layer_transition_counts = np.zeros((*shape, self.n_skills), dtype=np.int64)
            self.layer_disagreement = 0.
        self.influence_sums, self.influence_count = {}, 0
        if self.duration_layout:
            self.requested_durations = Counter(dict.fromkeys(self.action_contract.durations, 0))
            self.actual_durations = Counter()
            self.duration_execution = Counter()
            self.duration_by_geometry = Counter()
            self.early_macros = 0
            self.policy_entropy_sums, self.policy_entropy_counts = Counter(), Counter()
        self.previous_physical_action = None
        self.fallback_counts = {}
        self.dwell_times = []
        self.dwell_durations = []
        self.dwell_seconds = 0.
        self.episode_ll_return = self.episode_macro_return = self.episode_discounted_ll_return = 0.
        self.episode_discounted_decision_cost = 0.
        self.episode_coefficient_costs = {
            key: dict(penalty=np.zeros(layer_shape), undiscounted_cost=0., macro_cost=0., globally_discounted_cost=0.)
            for key in self.coefficient_costs}
        self.episode_inference_seconds = 0.
        self.net_progress_m = self.physical_distance_m = 0.
        self.last_position = np.asarray(self.task.env.get_agent_state(self.aid).pose[:2], dtype=float).copy()
        self.skill_distance = np.zeros(self.n_skills)
        self.episode_ll = self.episode_hl = 0
        self.selection_counts.fill(0)
        self.execution_counts.fill(0)
        self.transitions.fill(0)
        self.elapsed = self.distance = 0.
        self.episodes += 1
        if seed is not None:
            self.selector_rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0x48524c]))
        self.selector_seed = int(self.selector_rng.integers(0, 2**63))
        self.selector = self._make_selector(self.selector_seed)
        self.annotations = None
        if ((self.categorical and self.selector is not None) or self.duration_layout
                or self.config.get('record_trajectory', False)):
            path = self.task.env.yaml_path.with_name(self.task.env.yaml_path.stem + '_metadata.json')
            if path.exists():
                self.annotations = json.loads(path.read_text())
        self._snapshot = snapshot
        return self.snapshot(snapshot)

    def step(self, actions, *, on_physics_step=None):
        if self._snapshot is None or self.episode_done:
            raise RuntimeError('Reset before hierarchical stepping')
        if set(actions) != {self.aid}:
            raise ValueError('Supply exactly the active solo skill action')
        selected = actions[self.aid]
        record_trajectory = self.config.get('record_trajectory', False)
        evaluation = isinstance(selected, CompositionExecution)
        evaluation_coefficients = selected.coefficients if evaluation else None
        action = np.asarray(evaluation_coefficients if evaluation_coefficients is not None else selected)
        requested = self.executor.interval
        entropies = {}
        if durations := self.action_contract.durations:
            if evaluation:
                index = selected.duration_index
                if type(index) is not int:
                    raise ValueError('Invalid evaluation duration index')
                for name, value in (('joint_policy_entropy', selected.joint_entropy),
                                    ('routing_policy_entropy', selected.routing_entropy),
                                    ('duration_policy_entropy', selected.duration_policy_entropy)):
                    if value is not None:
                        if not np.isfinite(value):
                            raise ValueError('Invalid evaluation policy entropy')
                        entropies[name] = value
                if self.categorical:
                    if type(selected.skill) is not int:
                        raise ValueError('HL action requires one valid integer skill ID')
                    action = np.array([selected.skill, index], dtype=np.int64)
            else:
                if (action.shape != (self.action_dim,) or action.dtype.kind not in 'fiu'
                        or not np.isfinite(action).all()):
                    raise ValueError('Invalid composition action')
                index = action[-1]
            if not valid_duration_index(index, len(durations)):
                raise ValueError('Invalid categorical duration index')
            requested = durations[int(index)]
        elif evaluation and selected.duration_index is not None:
            raise ValueError('Duration indices require learned duration')
        if self.categorical:
            if action.shape != (self.action_dim,) or action.dtype.kind not in 'iu' or not 0 <= action[0] < self.n_skills:
                raise ValueError('HL action requires one valid integer skill ID')
            skill = int(action[0])
        else:
            if evaluation_coefficients is not None:
                validate_execution_coefficients(action, self.action_contract, self.n_skills)
                coefficients = action.astype(np.float32, copy=True)
                # The evaluation runner does not optimize this synthetic action.
                action = (coefficients if self.action_contract.simplex else coefficients[..., 1:]).reshape(-1)
                if durations:
                    action = np.append(action, np.float32(index))
            elif action.shape != (self.action_dim,) or not np.isfinite(action).all():
                raise ValueError('Invalid composition action')
            elif self.action_contract.simplex:
                simplex = coefficient_transform(action, self.action_contract)
                if (np.any(simplex < 0) or ((self.action_contract.layerwise or durations) and np.any(simplex > 1))
                        or not np.isclose(simplex.sum(axis=-1), 1., atol=1e-5).all()):
                    raise ValueError('Dirichlet action must lie on the simplex in each coefficient vector')
                coefficients = simplex.astype(np.float32, copy=True)
            else:
                coefficients = coefficient_transform(
                    action, self.action_contract, self.temperature).astype(np.float32, copy=False)
                coefficients = execution_coefficients(coefficients, self.action_contract)
            magnitude = np.abs(coefficients)
            skill = int(np.argmax(magnitude.mean(axis=0) if self.composition_layout else magnitude))
            penalties = self._record_composition(coefficients, skill, record_trajectory)
        if self.categorical and self.selector is not None:
            skill = self.selector.select(metadata=self.annotations,
                s=self._snapshot.infos[self.aid].get('centerline', {}).get('s', 0.0))
            reason = getattr(self.selector, 'last_fallback_reason', None)
            if reason:
                self.fallback_counts[reason] = self.fallback_counts.get(reason, 0) + 1
        before = self.snapshot(self._snapshot)
        old = self.executor.state.active
        old_dwell = self.executor.state.since_change
        self.executor.state.select(skill)
        if not self.categorical:
            self.executor.coefficients = coefficients
        if old != skill:
            if old >= 0:
                self.dwell_durations.append(self.dwell_seconds)
            self.dwell_seconds = 0.
        self.selection_counts[skill] += 1
        if old >= 0 and old != skill:
            self.dwell_times.append(old_dwell)
        if old >= 0:
            self.transitions[old, skill] += 1
        reward, components, substeps = 0., {}, []
        if record_trajectory and self.categorical and (durations or self.decision_cost):
            self.skill_trace.append({'hl_decision_index': self.episode_hl, 'skill': skill,
                'timestamp': self.elapsed, 'start_forward_centerline_progress_m': self.distance})
        for i in range(requested):
            previous_action = self.executor.last_action.copy()
            inference_started = time.perf_counter()
            if not self.categorical and self.influence_every and i == 0 and self.episode_hl % self.influence_every == 0:
                ll_action = self.executor.action(self._snapshot.observations[self.aid], collect_influence=True)
                self.influence_count += 1
                for name, value in self.executor.last_influence.items():
                    self.influence_sums[name] = self.influence_sums.get(name, 0.) + value
            else:
                ll_action = self.executor.action(self._snapshot.observations[self.aid])
            inference_elapsed = time.perf_counter() - inference_started
            self.ll_inference_seconds += inference_elapsed
            self.episode_inference_seconds += inference_elapsed
            result = self.task.step({self.aid: ll_action}, on_physics_step=on_physics_step)
            decision = result.decisions[self.aid]
            physical = np.asarray(decision.action_physical)
            physical_previous = physical if self.previous_physical_action is None else self.previous_physical_action
            self.elapsed += result.elapsed_seconds
            self.dwell_seconds += result.elapsed_seconds
            ll_reward = decision.individual_reward
            self.episode_ll_return += ll_reward
            self.episode_discounted_ll_return += self.gamma ** self.episode_ll * ll_reward
            self.episode_ll += 1
            distance = sum(max(0., substep.facts.info[self.aid].get('centerline', {}).get('progress_delta', 0.))
                           for substep in result.substeps) * self.task.env.centerline_track_length
            self.net_progress_m += sum(substep.facts.info[self.aid].get('centerline', {}).get('progress_delta', 0.)
                                       for substep in result.substeps) * self.task.env.centerline_track_length
            before_distance = self.distance
            for substep in result.substeps:
                position = np.asarray(substep.facts.agent_states[self.aid].pose[:2], dtype=float)
                self.physical_distance_m += float(np.linalg.norm(position - self.last_position))
                self.last_position = position.copy()
            self.distance += distance
            self.skill_distance[skill] += distance
            if record_trajectory or (self.duration_layout and self.annotations):
                annotation = geometry_annotation(self.annotations, decision.info.get('centerline', {}).get('s', 0.),
                                                 self.bank.manifest[skill]['name'])
                if self.duration_layout and annotation['geometry'] != 'unknown':
                    self.duration_by_geometry[annotation['geometry'], requested] += 1
            if record_trajectory:
                state = result.substeps[-1].facts.agent_states[self.aid]
                self.trace.append({**annotation,
                    'timestamp': self.elapsed, 'decision_dt': result.elapsed_seconds, 'distance_m': self.distance, 'forward_centerline_progress_m': self.distance, 'before_forward_centerline_progress_m': before_distance, 'x': float(state.pose[0]), 'y': float(state.pose[1]),
                    **({'skill': skill, **({'hl_decision_index': self.episode_hl} if durations or self.decision_cost else {})} if self.categorical else
                       {'dominant_option': skill, 'hl_decision_index': self.episode_hl}), 'action': ll_action.tolist(),
                    'physical_action': physical.tolist(),
                    'physical_steering_command_jump': float(abs(physical[0] - physical_previous[0])),
                    'physical_speed_command_jump': float(abs(physical[1] - physical_previous[1])),
                    'command_jump': float(np.linalg.norm(ll_action - previous_action)),
                    'steering_jump': float(abs(ll_action[0] - previous_action[0])),
                    'speed_command_jump': float(abs(ll_action[1] - previous_action[1])),
                    'collision': (bool(decision.info.get('collision', False)) if self.categorical else
                                  any(s.facts.info[self.aid].get('collision', False) for s in result.substeps)),
                    'terminated': bool(decision.terminated), 'truncated': bool(decision.truncated),
                    's': float(decision.info.get('centerline', {}).get('s', 0.)),
                    'lateral_error': float(decision.info.get('centerline', {}).get('d', 0.)),
                    'speed': float(np.linalg.norm(state.velocity)),
                    **({'switched': old >= 0 and old != skill and i == 0} if self.categorical else
                       {'dominant_changed': old >= 0 and old != skill and i == 0})})
            self.previous_physical_action = physical.copy()
            reward += self.gamma ** i * decision.individual_reward
            for name, value in decision.reward_components.items():
                components[name] = components.get(name, 0.) + self.gamma ** i * value
            substeps.extend(result.substeps)
            self._snapshot = result.after
            if decision.terminated or decision.truncated or result.after.episode_done:
                break
        k = i + 1
        macro = None
        if record_trajectory and (not self.categorical or durations or self.decision_cost):
            macro = (self.skill_trace if self.categorical else self.composition_trace)[-1]
            macro.update(duration_ll_decisions=k, duration_seconds=self.elapsed - macro['timestamp'],
                         end_forward_centerline_progress_m=self.distance)
            if durations:
                macro['requested_duration_ll_decisions'] = requested
            if self.decision_cost:
                macro['decision_cost'] = self.decision_cost
        if durations:
            self.requested_durations[requested] += 1
            self.actual_durations[k] += 1
            self.duration_execution[requested] += k
            self.early_macros += k < requested
            self.policy_entropy_sums.update(entropies)
            self.policy_entropy_counts.update(entropies.keys())
        self.episode_macro_return += reward
        if self.high_level_reward:
            start_discount = self.gamma ** (self.episode_ll - k)
            if self.decision_cost:
                self.episode_discounted_decision_cost += start_discount * self.decision_cost
                reward -= self.decision_cost
                components['hl_decision_cost'] = -self.decision_cost
            if self.coefficient_costs:
                reward -= self._charge_coefficient_costs(penalties, k, start_discount, components, macro)
        self.last_duration = k
        self.total_ll += k
        self.total_hl += 1
        self.episode_hl += 1
        self.execution_counts[skill] += k
        self.total_seconds += sum(s.timestep for s in substeps)
        transition_info = ({'skill': skill, 'switches': self.executor.state.switches} if self.categorical else
                           {'dominant_option': skill, 'dominant_transitions': self.executor.state.switches})
        if durations:
            transition_info['requested_duration'] = requested
        executed = np.array([skill], dtype=np.int64) if self.categorical and not durations else action.copy()
        final = replace(decision, observation=before.observations[self.aid],
            action_normalized=executed, individual_reward=reward,
            reward_components=components, next_observation=self.observation(decision.next_observation),
            info={**decision.info, 'hierarchical': {**transition_info, 'duration': k, 'discount': self.gamma ** k}})
        return TaskStep(before, self.snapshot(result.after), {self.aid: final}, 0., {}, tuple(substeps), ll_decisions=k)

    def _record_composition(self, coefficients, skill, record_trajectory):
        c = np.asarray(coefficients, dtype=np.float64)
        change = None
        if self.composition_count:
            change = np.abs(c - self.executor.coefficients).sum(axis=-1)
            self.composition_change += change
        self.composition_count += 1
        self.composition_sum += c
        magnitude = np.abs(c)
        self.composition_abs_sum += magnitude
        self.composition_outer += c[..., :, None] * c[..., None, :]
        self.composition_min = np.minimum(self.composition_min, c)
        self.composition_max = np.maximum(self.composition_max, c)
        self.negative_count += (c[..., 1:] < 0).sum(axis=-1)

        def entropy(values):
            total = values.sum(axis=-1, keepdims=True)
            p = values / np.where(total > 0, total, 1.)
            return -(p * np.log(np.where(p > 0, p, 1.))).sum(axis=-1)

        residual_weights = magnitude[..., 1:]
        residual = entropy(residual_weights)
        self.residual_entropy += residual
        self.composition_entropy += entropy(magnitude)
        zero = ~residual_weights.any(axis=-1)
        self.zero_residual += zero
        effective = np.where(zero, 0., np.exp(residual))
        self.composition_effective += effective
        if self.composition_layout:
            n_layers = len(c)
            layers = np.arange(n_layers)
            dominant = magnitude.argmax(axis=-1)
            self.layer_selection_counts[layers, dominant] += 1
            if change is not None:
                previous_dominant = np.abs(self.executor.coefficients).argmax(axis=-1)
                self.layer_transition_counts[layers, previous_dominant, dominant] += 1
            disagreement = float(np.abs(c[:, None] - c[None]).sum() / max(n_layers * (n_layers - 1), 1))
            self.layer_disagreement += disagreement
        if record_trajectory:
            previous = self.executor.state.active
            self.composition_trace.append({
                'hl_decision_index': self.episode_hl, 'coefficients': coefficients.tolist(),
                'start_forward_centerline_progress_m': self.distance, 'timestamp': self.elapsed,
                'coefficient_l1_change': change.tolist() if change is not None else None,
                'effective_residual_adapters': effective.tolist(),
                'dominant_option': skill, 'previous_dominant_option': previous if previous >= 0 else None,
                'dominant_changed': previous >= 0 and previous != skill,
            })
            if self.composition_layout:
                self.composition_trace[-1].update(layer_dominant_options=dominant.tolist(),
                    cross_layer_mean_pairwise_l1=disagreement)
        if not self.coefficient_costs:
            return None
        penalties = {}
        if 'temporal_cost' in self.coefficient_costs:
            penalties['temporal_cost'] = change if change is not None else np.zeros_like(self.composition_change)
        if 'sparsity_cost' in self.coefficient_costs:
            # The simplex may round slightly past a squared sum of one.
            penalties['sparsity_cost'] = (np.maximum(1. - np.square(c).sum(axis=-1), 0.)
                                          if self.action_contract.convex else residual_weights.mean(axis=-1))
        if 'magnitude_cost' in self.coefficient_costs:
            penalties['magnitude_cost'] = np.square(c[..., 1:]).mean(axis=-1)
        return penalties

    def _charge_coefficient_costs(self, penalties, duration, start_discount, components, macro):
        # Stable geometric sum over executed LL decisions, including gamma near one.
        exposure = duration if self.gamma == 1. else -expm1(duration * log(self.gamma)) / (1. - self.gamma)
        total = 0.
        if macro is not None:
            macro['regularization'] = {}
        for key, layer_penalties in penalties.items():
            penalty = float(layer_penalties.mean())
            unit_cost = self.coefficient_costs[key] * penalty
            undiscounted = unit_cost if key == 'temporal_cost' else unit_cost * duration
            applied = unit_cost if key == 'temporal_cost' else unit_cost * exposure
            discounted = start_discount * applied
            costs = dict(undiscounted_cost=undiscounted, macro_cost=applied, globally_discounted_cost=discounted)
            totals = self.episode_coefficient_costs[key]
            totals['penalty'] += layer_penalties
            for metric, cost in costs.items():
                totals[metric] += cost
            if macro is not None:
                row = {'penalty': penalty, **costs}
                if self.composition_layout:
                    row['layer_penalties'] = layer_penalties.tolist()
                macro['regularization'][key] = row
            components[f'hl_{key}'] = -applied
            total += applied
        return total

    def metrics(self):
        state = self.executor.state
        probabilities = self.selection_counts / max(self.episode_hl, 1)
        positive = probabilities[probabilities > 0]
        metrics = {'hierarchical/ll_decisions': self.episode_ll,
            'hierarchical/hl_decisions': self.episode_hl,
            'hierarchical/hl_decisions_per_ll_decision': self.episode_hl / max(self.episode_ll, 1),
            'hierarchical/hl_decisions_per_simulated_second': self.episode_hl / self.elapsed if self.elapsed else 0.,
            'hierarchical/hl_decisions_per_metre': self.episode_hl / self.distance if self.distance else 0.,
            'hierarchical/mean_actual_macro_duration': self.episode_ll / max(self.episode_hl, 1),
            'hierarchical/selection_entropy': float(-np.sum(positive * np.log(positive))),
            'hierarchical/switches': state.switches,
            'hierarchical/switches_per_metre': state.switches / max(self.distance, 1e-8),
            'hierarchical/switches_per_second': state.switches / max(self.elapsed, 1e-8),
            'hierarchical/mean_dwell_ll_decisions': float(np.mean(self.dwell_times + [state.since_change])),
            'hierarchical/ll_inference_seconds_total': self.ll_inference_seconds,
            'hierarchical/ll_inference_seconds_episode': self.episode_inference_seconds,
            'hierarchical/return_ll_undiscounted': self.episode_ll_return,
            'hierarchical/return_macro_discounted_sum': self.episode_macro_return,
            'hierarchical/return_ll_globally_discounted': self.episode_discounted_ll_return,
            'hierarchical/net_centerline_progress_m': self.net_progress_m,
            'hierarchical/forward_centerline_progress_m': self.distance,
            'hierarchical/physical_distance_m': self.physical_distance_m,
            'hierarchical/elapsed_simulated_seconds': self.elapsed,
            'hierarchical/mean_dwell_seconds': float(np.mean(self.dwell_durations + [self.dwell_seconds])),
            'hierarchical/bank_initialization_seconds': self.bank.initialization_seconds}
        if self.selector is None:
            total_cost = self.decision_cost * self.episode_hl
            costs = self.episode_coefficient_costs
            macro_cost = sum((term['macro_cost'] for term in costs.values()), total_cost)
            global_cost = sum((term['globally_discounted_cost'] for term in costs.values()),
                              self.episode_discounted_decision_cost)
            metrics.update({
                'hierarchical/return_macro_unregularized_sum': self.episode_macro_return,
                'hierarchical/return_macro_regularized_sum': self.episode_macro_return - macro_cost,
                'hierarchical/decision_cost_total': total_cost,
                'hierarchical/decision_cost_globally_discounted': self.episode_discounted_decision_cost,
                'hierarchical/return_regularized_globally_discounted': (
                    self.episode_discounted_ll_return - global_cost),
                'hierarchical/decision_cost_per_ll_decision': total_cost / max(self.episode_ll, 1),
            })
            if costs:
                metrics.update({
                    'regularization/undiscounted_cost': sum((term['undiscounted_cost'] for term in costs.values()), total_cost),
                    'regularization/macro_cost': macro_cost,
                    'regularization/globally_discounted_cost': global_cost,
                })
                if self.decision_cost:
                    metrics['regularization/decision_cost/mean_penalty'] = float(self.episode_hl > 0)
                for key, term in costs.items():
                    prefix = f'regularization/{key}/'
                    mean = term['penalty'] / max(self.episode_hl, 1)
                    metrics[f'{prefix}mean_penalty'] = float(mean.mean())
                    for metric in ('undiscounted_cost', 'macro_cost', 'globally_discounted_cost'):
                        metrics[f'{prefix}{metric}'] = term[metric]
                    metrics[f'{prefix}cost_per_ll_decision'] = term['undiscounted_cost'] / max(self.episode_ll, 1)
                    for layer, value in zip(self.action_contract.layers, np.atleast_1d(mean)):
                        metrics[f'{prefix}layer/{layer}/mean_penalty'] = float(value)
        if hasattr(self.selector, 'last_fallback_reason'):
            metrics['hierarchical/geometry_fallback_fraction'] = sum(self.fallback_counts.values()) / max(self.episode_hl, 1)
            for reason, count in self.fallback_counts.items():
                metrics[f'hierarchical/geometry_fallback_count/{reason}'] = count
        metrics['hierarchical/bank_tensor_storage_bytes'] = self.bank.accounting()['tensor_bytes']
        if self.duration_layout and self.episode_hl:
            n = self.episode_hl
            probabilities = np.asarray(list(self.requested_durations.values()), dtype=float) / n
            positive = probabilities[probabilities > 0]
            metrics.update({
                'duration/mean_requested_ll_decisions': sum(k * v for k, v in self.requested_durations.items()) / n,
                'duration/mean_actual_ll_decisions': self.episode_ll / n,
                'duration/early_termination_fraction': self.early_macros / n,
                'duration/selection_entropy': float(-np.sum(positive * np.log(positive))),
                'duration/hl_decisions_per_ll_decision': n / self.episode_ll,
                'duration/hl_decisions_per_simulated_second': n / self.elapsed if self.elapsed else 0.,
                'duration/hl_decisions_per_metre': n / self.distance if self.distance else 0.,
                **{f'duration/requested_count/{k}': v for k, v in self.requested_durations.items()},
                **{f'duration/actual_count/{k}': v for k, v in self.actual_durations.items()},
                **{f'duration/execution_ll_decisions/{k}': v for k, v in self.duration_execution.items()},
                **{f'duration/geometry_ll_decisions/{g}/{k}': v for (g, k), v in self.duration_by_geometry.items()},
            })
            metrics.update({f'duration/{name}': total / self.policy_entropy_counts[name]
                            for name, total in self.policy_entropy_sums.items()})
        if self.backend == 'action_mixture':
            decisions = max(self.episode_ll, 1)
            metrics['hierarchical/ll_policy_forward_passes_per_decision'] = self.executor.forward_passes / decisions
            if not self.action_contract.convex:
                metrics['composition/action_clipping_fraction'] = self.executor.clipped_decisions / decisions
                metrics['composition/mean_pre_clipping_action_excess'] = self.executor.action_excess / decisions
        for entry in self.bank.manifest:
            i, name = entry['id'], entry['name']
            metrics[f'hierarchical/selection_count/{name}'] = int(self.selection_counts[i])
            metrics[f'hierarchical/selection_fraction/{name}'] = float(self.selection_counts[i] / max(self.episode_hl, 1))
            metrics[f'hierarchical/execution_ll_decisions/{name}'] = int(self.execution_counts[i])
            metrics[f'hierarchical/forward_centerline_progress_m/{name}'] = float(self.skill_distance[i])
            # Legacy alias: this has always measured positive centerline progress.
            metrics[f'hierarchical/distance_m/{name}'] = float(self.skill_distance[i])
        if not self.categorical and self.composition_count:
            for key in ('selection_entropy', 'switches', 'switches_per_metre', 'switches_per_second',
                        'mean_dwell_ll_decisions', 'mean_dwell_seconds'):
                metrics['composition/dominant_' + key.replace('switches', 'transitions').replace('selection_', '')] = metrics.pop('hierarchical/' + key)
            for entry in self.bank.manifest:
                name = entry['name']
                for key in ('selection_count', 'selection_fraction', 'execution_ll_decisions', 'forward_centerline_progress_m', 'distance_m'):
                    metrics[f'composition/dominant_{key}/{name}'] = metrics.pop(f'hierarchical/{key}/{name}')
            n = self.composition_count
            mean = self.composition_sum / n
            covariance = self.composition_outer / n - mean[..., :, None] * mean[..., None, :]
            stats = {'residual_entropy': self.residual_entropy / n, 'routing_entropy': self.composition_entropy / n,
                'effective_residual_adapters': self.composition_effective / np.maximum(n - self.zero_residual, 1),
                'zero_residual_fraction': self.zero_residual / n,
                'negative_fraction': self.negative_count / (n * (self.n_skills - 1)),
                'mean_squared_residual_coefficient': self.composition_outer.diagonal(axis1=-2, axis2=-1)[..., 1:].mean(axis=-1) / n,
                'total_absolute_residual_weight': self.composition_abs_sum[..., 1:].sum(axis=-1) / n,
                'mean_l1_change': self.composition_change / max(n - 1, 1)}
            metrics['composition/dominant_transitions'] = state.switches
            if self.composition_layout:
                metrics['composition/cross_layer_mean_pairwise_l1'] = self.layer_disagreement / n
            if self.backend == 'shared_residual':
                metrics['composition/influence_samples'] = self.influence_count
                for name, value in self.influence_sums.items():
                    metrics[f'composition/influence/{name}'] = value / self.influence_count
            for idx, layer in enumerate(self.action_contract.layers or (None,)):
                index = idx if layer is not None else Ellipsis
                prefix = f'composition/layer/{layer}/' if layer is not None else 'composition/'
                metrics.update({f'{prefix}{key}': float(value[index]) for key, value in stats.items()})
                layer_cov = covariance[index]
                if layer is not None:
                    transitions = self.layer_transition_counts[idx]
                    metrics[f'{prefix}dominant_transitions'] = int(transitions.sum() - transitions.trace())
                for i, entry in enumerate(self.bank.manifest):
                    name = entry['name']
                    metrics.update({f'{prefix}mean/{name}': float(mean[index][i]),
                        f'{prefix}std/{name}': float(np.sqrt(max(layer_cov[i, i], 0.))),
                        f'{prefix}min/{name}': float(self.composition_min[index][i]),
                        f'{prefix}max/{name}': float(self.composition_max[index][i]),
                        f'{prefix}mean_absolute/{name}': float(self.composition_abs_sum[index][i] / n)})
                    if layer is not None:
                        count = int(self.layer_selection_counts[idx, i])
                        metrics[f'{prefix}dominant_selection_count/{name}'] = count
                        metrics[f'{prefix}dominant_selection_fraction/{name}'] = count / n
                    for j, other in enumerate(self.bank.manifest):
                        metrics[f'{prefix}covariance/{name}/{other["name"]}'] = float(layer_cov[i, j])
        return metrics
