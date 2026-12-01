"""One task-driven race runner for checkpoint selection and standalone evaluation."""
from dataclasses import dataclass
from time import perf_counter
from typing import Any

from adapters.rewards import RewardMapping
from hierarchical.reporting import regularization_summary
from metrics.racing_eval import (
    create_episode_facts, update_agent_step_facts, finalize_episode_facts,
    episode_race_record,
)


@dataclass(frozen=True)
class EvaluationEpisode:
    facts: Any
    snapshot: Any
    map_id: str
    spawn_context: dict
    record: dict
    physics: Any
    team_return: float
    team_components: dict


def run_evaluation_episode(task, actions_fn, *, episode, seed,
                           reward_mapping=RewardMapping(), completion="race",
                           render=False, progress=None, include_rewards=True, inference_policy=None):
    """Advance the physical race or stop when all exposed policy agents retire.

    actions_fn sees local composed observations only. Reward composers, physical
    actions, fixed controllers and resets remain exclusively owned by RaceTask.
    """
    if completion not in {"race", "policy"}:
        raise ValueError("Evaluation completion must be race or policy")
    hierarchical = getattr(task, 'hierarchical', False)
    categorical = getattr(task, 'categorical', True)
    time_high_level = hierarchical and (not categorical or getattr(task, 'selector', None) is None)
    hl_seconds = 0.
    begin = getattr(inference_policy, 'begin_evaluation_episode', None)
    inference_seed = begin(seed) if begin is not None else None
    snapshot = task.reset(seed=seed, options={"map_episode_index": episode,
                                           "spawn_episode_index": episode})
    spawn = task.episode_metadata.spawn_configuration
    map_id = task.episode_metadata.map_id
    facts = create_episode_facts(episode=episode, agent_ids=task.physical_agents,
                                trainable_ids=task.possible_agents,
                                opponent_ids=task.fixed_policy_agents)
    clean = dict.fromkeys(task.possible_agents, True)
    contacts = dict.fromkeys(task.possible_agents, False)
    boundary_violations = dict.fromkeys(task.possible_agents, False)
    team_return, team_components = 0.0, {}

    def observe(substep):
        raw = substep.facts
        update_agent_step_facts(facts, step_idx=substep.physics_step, infos=raw.info,
                                terminations=raw.terminations, truncations=raw.truncations,
                                agent_states=raw.agent_states)
        for aid in clean:
            info = raw.info.get(aid, {})
            contacts[aid] |= bool(info.get("collision", False))
            boundary_violations[aid] |= bool((info.get("track_limits") or {}).get("exceeded", False))
            clean[aid] &= not (contacts[aid] or boundary_violations[aid])
        if render:
            task.render()

    if progress:
        progress(facts, episode, 0, "starting")
    while not snapshot.episode_done and (completion == "race" or snapshot.agents):
        if time_high_level:
            started = perf_counter()
        actions = actions_fn(snapshot.agents, snapshot.observations) if snapshot.agents else {}
        if time_high_level:
            hl_seconds += perf_counter() - started
        step = task.step(actions, on_physics_step=observe)
        rewards = reward_mapping.from_step(step, task.possible_agents)
        if reward_mapping.mode == "team_shared" and rewards:
            team_return += next(iter(rewards.values()))
        for aid, decision in step.decisions.items():
            agent = facts.agents[aid]
            agent.individual_reward_total += decision.individual_reward
            agent.reward_total += rewards[aid]
            for name, value in decision.reward_components.items():
                agent.reward_components[name] = agent.reward_components.get(name, 0.0) + value
        for name, value in step.team_reward_components.items():
            team_components[name] = team_components.get(name, 0.0) + value
        snapshot = step.after
        if progress:
            progress(facts, episode, snapshot.physics_steps, "running")
    finalize_episode_facts(facts)
    if progress:
        progress(facts, episode, snapshot.physics_steps, "complete")
    record = {
        **episode_race_record(facts, timestep=task.timestep, include_rewards=include_rewards),
        "phase": "evaluation", "environment_episode": episode,
        "seed": seed, "map_id": map_id, "spawn_configuration": spawn,
        "strict_clean_finish": all(clean[aid] and facts.agents[aid].clean_finish
                                   for aid in task.possible_agents),
        "collision_observed": any(contacts.values()),
        "boundary_violation_observed": any(boundary_violations.values()),
    }
    if hierarchical:
        metrics = task.metrics()
        if time_high_level:
            metrics['hierarchical/hl_inference_seconds_episode'] = hl_seconds
            if task.episode_hl:
                metrics['hierarchical/hl_inference_seconds_per_decision'] = hl_seconds / task.episode_hl
        record['hierarchical'] = {'metrics': metrics, 'skills': task.bank.manifest,
            'routing_type': 'categorical' if categorical else 'composition',
            'backend': task.backend,
            **({'duration': task.duration_layout, 'collection_interval': task.executor.interval}
               if task.duration_layout else {'interval': task.executor.interval}),
            'transition_counts': task.transitions.tolist(),
            'dwell_ll_decisions': task.dwell_times + [task.executor.state.since_change],
            'dwell_seconds': task.dwell_durations + [task.dwell_seconds]}
        if task.high_level_reward:
            record['hierarchical']['high_level_reward'] = task.high_level_reward
        if not categorical:
            record['hierarchical'].update(distribution=task.distribution,
                coefficient_constraint=task.action_contract.coefficient_constraint,
                influence_every=task.influence_every)
            if task.composition_layout:
                record['hierarchical'].update(composition_layout=task.composition_layout,
                    layer_transition_counts=task.layer_transition_counts.tolist())
        elif task.duration_layout:
            record['hierarchical']['distribution'] = task.distribution
        if inference_seed is not None:
            record['hierarchical']['inference_seed'] = inference_seed
        if task.config.get('selector', {}).get('type') in ('random', 'random_composition'):
            record['hierarchical']['selector_seed'] = task.selector_seed
        if task.config.get('record_trajectory', False):
            record['hierarchical']['trajectory'] = task.trace
            if not categorical:
                record['hierarchical']['composition_trajectory'] = task.composition_trace
            elif task.duration_layout or task.decision_cost:
                record['hierarchical']['skill_trajectory'] = task.skill_trace
    if include_rewards:
        record.update(reward_mode=reward_mapping.mode,
                      team_reward_reduction=reward_mapping.reduction,
                      team_reward_components=team_components)
        if reward_mapping.mode == "team_shared":
            record["team_episode_reward"] = team_return
    physics = snapshot.infos.get(task.possible_agents[0], {}).get("physics")
    return EvaluationEpisode(facts, snapshot, map_id, spawn, record, physics,
                             team_return, team_components)


def hierarchical_return_means(records):
    """Summarize racing returns, macro learning returns and decision frequency."""
    hierarchy = [r['hierarchical'] for r in records if 'hierarchical' in r]
    rows = [row['metrics'] for row in hierarchy]
    if not rows:
        return {}
    reward = hierarchy[0].get('high_level_reward')
    if any(row.get('high_level_reward') != reward for row in hierarchy):
        raise ValueError('Cannot aggregate evaluation episodes with different high-level reward conventions or costs')
    keys = ('return_ll_undiscounted', 'return_macro_discounted_sum', 'return_ll_globally_discounted',
            'hl_decisions', 'll_decisions', 'll_inference_seconds_episode')
    if all('hierarchical/hl_inference_seconds_episode' in row for row in rows):
        keys += ('hl_inference_seconds_episode',)
    cost_accounting = all('hierarchical/decision_cost_total' in row for row in rows)
    if cost_accounting:
        keys += ('return_macro_unregularized_sum', 'return_macro_regularized_sum',
                 'decision_cost_total', 'decision_cost_globally_discounted',
                 'return_regularized_globally_discounted')
    summary = {f'mean_{key}': sum(row[f'hierarchical/{key}'] for row in rows) / len(rows) for key in keys}
    hl = sum(row['hierarchical/hl_decisions'] for row in rows)
    ll = sum(row['hierarchical/ll_decisions'] for row in rows)
    for rate, exposure in (('ll_decision', 'll_decisions'), ('simulated_second', 'elapsed_simulated_seconds'),
                           ('metre', 'forward_centerline_progress_m')):
        total = sum(row[f'hierarchical/{exposure}'] for row in rows)
        summary[f'hl_decisions_per_{rate}'] = hl / total if total else 0.
    summary['mean_actual_macro_duration'] = ll / hl if hl else 0.
    if reward:
        summary['high_level_reward'] = reward
    if cost_accounting:
        total_cost = sum(row['hierarchical/decision_cost_total'] for row in rows)
        summary['decision_cost_per_ll_decision'] = total_cost / ll if ll else 0.
    summary.update(regularization_summary(rows))
    return summary
