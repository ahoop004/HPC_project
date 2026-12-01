"""Synchronous TorchRL collection and the shared PPO/MAPPO update loop."""
import time
import json
import math
import sys
import logging
from contextlib import ExitStack, contextmanager, nullcontext
from functools import partial, wraps

try:
    import resource
except ImportError:  # Not available on Windows.
    resource = None

import torch
from tensordict import NonTensorData, TensorDict
from torchrl.collectors import Collector
from torchrl.envs import ParallelEnv, TransformedEnv

from adapters.native_torchrl import NativeRaceTorchRLEnv
from training.contracts import validate_team_reward_composers
from training.race_reporting import RaceTrainingReports
from training.runtime import (CudaCollectionProfile, preserve_random_state, tensor_payload,
                              profiling_sample_indices)
from utils.torch_io import synchronize_device, resolve_collection_device
from utils.cpu_affinity import cpu_placement


class _CollectionBoundary:
    """The supported Collector interruptor protocol, evaluated after each step."""
    def __init__(self, trainer):
        self.trainer = trainer

    def collection_stopped(self):
        t = self.trainer
        return (t.collection_budget_reached() or t._should_stop()
                or t._pending_learning_steps >= t.agent.n_steps
                or t.env.last_step is None)  # Collector has just auto-reset a race.


class OnPolicyTrainer:
    _HYBRID_COUNTERS = ("seconds", "input_speed", "target_speed", "abs_steering",
                        "blocked", "emergency_brake", "mode_switch", "no_gap",
                        "missing_scan", "invalid_state", "stopped", "braking",
                        "cold_start", "map_changed", "lidar_hits", "path_samples", "gap_candidates")
    _MPC_COUNTERS = ("seconds", "solver_seconds", "objective_seconds", "optimization_starts",
                     "nfev", "nit", "solver_failures", "outside_trajectory_evaluations",
                     "alternative_start_decisions", "alternative_starts", "braking_fallback",
                     "braking_selected", "warm_available", "warm_used", "new_plan", "cold_start",
                     "new_shoot_signatures")

    def __init__(self, task, agent, *, hooks=None, render=False, run_id="run",
                 focal_agent_id=None, algorithm=None, measure_services=False,
                 measure_stages=False, measure_mpc=False, measure_hybrid=False,
                 profiling_warmup_updates=1, measure_cuda_sync=False, profiling_detail_samples=0,
                 parallel_envs=1, envs_per_worker=1, scenario=None, scenario_dir=None, collection_device=None,
                 collection_backend="process", distributed=None):
        self.task, self.agent = task, agent
        self.distributed = distributed
        self._global_progress = None
        self._global_pending_steps = 0
        self._distributed_stop = False
        self._distributed_checkpoint = None
        self.rank_metrics = {}
        if type(parallel_envs) is not int or parallel_envs < 1:
            raise ValueError("parallel_envs must be a positive integer")
        if type(envs_per_worker) is not int or envs_per_worker < 1:
            raise ValueError("envs_per_worker must be a positive integer")
        self.envs_per_worker = envs_per_worker
        self.total_envs = parallel_envs * envs_per_worker
        if not isinstance(collection_backend, str) or collection_backend not in {"process", "centralized"}:
            raise ValueError("collection_backend must be process or centralized")
        self.collection_backend = collection_backend
        self.centralized_collection = collection_backend == "centralized"
        self.process_collection = self.total_envs > 1 or self.centralized_collection or distributed is not None
        self.worker_offset = distributed.rank * parallel_envs if distributed else 0
        self.environment_offset = self.worker_offset * envs_per_worker
        self.global_frames_per_batch = getattr(agent, "frames_per_batch", 1)
        if distributed:
            agent.frames_per_batch = math.ceil(agent.frames_per_batch / distributed.world_size)
        if self.process_collection:
            if scenario is None:
                raise ValueError("Process collection requires the task's scenario configuration")
            if render:
                raise ValueError("Process collection requires headless environments")
        self.parallel_envs, self.scenario = parallel_envs, scenario
        self.stop_after_steps = (scenario or {}).get("experiment", {}).get("stop_after_steps")
        if self.stop_after_steps is not None and (type(self.stop_after_steps) is not int
                                                 or self.stop_after_steps <= 0):
            raise ValueError("experiment.stop_after_steps must be a positive integer or null")
        self.measure_collector_startup = bool(scenario and scenario["experiment"].get("measure_collector_startup", False))
        self.collector_startup = {}
        self._process_placement = cpu_placement()
        self._process_placement.pop("cpu_topology")
        self._collection_batches = self._last_collection_batch_frames = 0
        self._batch_ll_since_update = []
        self._last_batch_ll_decisions = 0
        self.collection_device = resolve_collection_device(
            collection_device, agent.device, parallel_envs, envs_per_worker, collection_backend,
            distributed=distributed is not None)
        self.scenario_dir = str(scenario_dir) if scenario_dir is not None else None
        self._worker_policy_starts = {}
        self.algorithm = algorithm or ("mappo" if hasattr(agent, "global_state_dim") else "ppo")
        if self.algorithm not in {"ppo", "mappo"}:
            raise ValueError(f"Unsupported on-policy algorithm: {self.algorithm!r}")
        self.hooks, self.render, self.run_id = hooks or [], render, run_id
        if type(measure_services) is not bool:
            raise ValueError("measure_services must be a boolean")
        self.measure_services = measure_services
        self.service_seconds = dict(logging=0.0, evaluation=0.0, checkpoint=0.0)
        if type(measure_stages) is not bool:
            raise ValueError("measure_stages must be a boolean")
        if type(profiling_warmup_updates) is not int or profiling_warmup_updates < 0:
            raise ValueError("profiling_warmup_updates must be a nonnegative integer")
        if type(measure_mpc) is not bool:
            raise ValueError("measure_mpc must be a boolean")
        self.measure_mpc = measure_mpc
        self.mpc_totals = {}
        self.mpc_environment_decisions = {}
        if type(measure_hybrid) is not bool:
            raise ValueError("measure_hybrid must be a boolean")
        self.measure_hybrid = measure_hybrid
        self.hybrid_totals = {}
        self.hybrid_environment_decisions = {}
        self.measure_stages = measure_stages
        if type(measure_cuda_sync) is not bool:
            raise ValueError("measure_cuda_sync must be a boolean")
        self.measure_cuda_sync = measure_cuda_sync
        if type(profiling_detail_samples) is not int or not 0 <= profiling_detail_samples <= 32:
            raise ValueError("profiling_detail_samples must be an integer in [0, 32]")
        # Opt-in host samples: streams per collector batch / reconstruction, and
        # minibatches per learner update. Zero keeps standard attribution coarse.
        self.profiling_detail_samples = profiling_detail_samples
        self.profiling_warmup_updates = profiling_warmup_updates
        self.stage_seconds = {phase: {} for phase in ("initialization", "warmup", "steady")}
        self.stage_calls = {phase: {} for phase in self.stage_seconds}
        self.scope_seconds = {phase: {} for phase in self.stage_seconds}
        self.process_cpu_seconds = {phase: 0.0 for phase in self.stage_seconds}
        self._process_phase_started = None
        self._peak_rss_bytes = None
        self._timing_phase = "initialization"
        self.initialization_seconds = 0.0
        self._run_started = self._run_finished = self._steady_started = None
        self._steady_finished = None
        self._rate_baseline = self._steady_baseline = None
        self.boundary_seconds = {phase: {} for phase in self.stage_seconds}
        self.workload_counts = {phase: {} for phase in self.stage_seconds}
        self.boundary_calls = {phase: {} for phase in self.stage_seconds}
        self.worker_stage_seconds = {phase: {} for phase in self.stage_seconds}
        self.worker_stage_calls = {phase: {} for phase in self.stage_seconds}
        self.worker_scope_seconds = {phase: {} for phase in self.stage_seconds}
        self.worker_metrics = {}
        self.worker_batch_metrics = {}
        self.inference_profile = {phase: {} for phase in self.stage_seconds}
        self.cuda_copy_seconds = 0.
        self.cuda_copy_calls = 0
        self.cuda_upload_seconds = 0.
        self.cuda_upload_calls = 0
        self.trainable_ids = list(task.possible_agents)
        self.focal_id = focal_agent_id or self.trainable_ids[0]
        if self.focal_id not in self.trainable_ids:
            raise ValueError("Focal agent must be a policy agent")
        if self.algorithm == "ppo":
            if len(self.trainable_ids) != 1 or task.team_reward_agent_id is not None:
                raise ValueError("PPO requires exactly one learner and individual rewards")
        else:
            if list(agent.agent_ids) != self.trainable_ids:
                raise ValueError("Task policy agents must exactly match MAPPO agent ID order")
            validate_team_reward_composers(
                task.reward_composers, trainable_ids=self.trainable_ids,
                opponent_ids=list(task.fixed_controllers), reward_mode=agent.reward_mode,
                critic_mode=agent.critic_mode, team_return_mode=agent.team_return_mode,
                action_repeat=task.action_repeat)
            if task.action_repeat != 1:
                raise ValueError("Joint team returns require action_repeat=1")
        self._environment_steps = self._physics_steps = self._agent_steps = self._updates = 0
        # n_steps targets global active actor samples. Serial MAPPO overshoots
        # by at most learners - 1; processes stop at a physical batch boundary.
        self._pending_learning_steps = 0
        self.total_steps = self.n_episodes = None
        self.env = None
        self.reports = RaceTrainingReports(self)
        self._optimizer_steps = 0
        self._resume_state = None
        self.checkpoint_ready = False
        self.continual = None
        self._collection_rng = None
        for hook in self.hooks:
            bind = getattr(hook, "bind_trainer", None)
            if bind:
                bind(self)

    def measure_service(self, category, callback, *args, **kwargs):
        if not self.measure_services or category is None:
            return callback(*args, **kwargs)
        previous = sum(self.service_seconds.values())
        started = time.perf_counter()
        try:
            return callback(*args, **kwargs)
        finally:
            nested = sum(self.service_seconds.values()) - previous
            self.service_seconds[category] += max(0.0, time.perf_counter() - started - nested)

    def _stage_total(self):
        return sum(sum(values.values()) for values in self.stage_seconds.values())

    def measure_stage(self, category, callback, *args, device=None, **kwargs):
        if not self.measure_stages:
            return callback(*args, **kwargs)
        with self.measure_region(category, device=device):
            return callback(*args, **kwargs)

    @contextmanager
    def measure_region(self, category, *, device=None):
        """Exclusive wall time; extra CUDA synchronization is separately opt-in."""
        if not self.measure_stages:
            yield
            return
        phase = self._timing_phase
        previous = self._stage_total() + sum(self.service_seconds.values())
        started = time.perf_counter()
        sync = (self.measure_cuda_sync and device is not None
                and torch.device(device).type == "cuda")
        try:
            if sync:
                self.measure_stage("cuda_synchronization", synchronize_device, device)
            yield
        finally:
            if sync:
                self.measure_stage("cuda_synchronization", synchronize_device, device)
            elapsed = time.perf_counter() - started
            nested = self._stage_total() + sum(self.service_seconds.values()) - previous
            values, calls = self.stage_seconds[phase], self.stage_calls[phase]
            values[category] = values.get(category, 0.0) + max(0.0, elapsed - nested)
            calls[category] = calls.get(category, 0) + 1
            # Inclusive envelopes are reported separately and never summed with stages.
            scope = {"environment_adapter": "environment_step", "physics_overhead": "physics_step"}.get(category)
            if scope:
                totals = self.scope_seconds[phase]
                totals[scope] = totals.get(scope, 0.0) + elapsed

    def _instrument_stages(self, resources):
        # Only measured runs install wrappers. Restore existing instance methods
        # when collection ends; no global patches or private Collector state.
        def instrument(owner, name, category, device=None):
            original = getattr(owner, name, None)
            if original is None:
                return
            own_value = vars(owner).get(name)
            had_value = name in vars(owner)
            @wraps(original)
            def timed(*args, **kwargs):
                return self._profile_learning(category, original, *args, device=device, **kwargs)
            setattr(owner, name, timed)
            def restore():
                if had_value:
                    setattr(owner, name, own_value)
                else:
                    delattr(owner, name)
            resources.callback(restore)

        instrument(self.agent.gae, "forward", "gae", self.agent.device)
        self.agent.profile_call = self._profile_learning
        resources.callback(setattr, self.agent, "profile_call", None)
        # New attribution uses inclusive host boundaries only. In particular it
        # never adds CUDA waits, even when legacy stage completion timing is on.
        for name, value in (("profile_region", self.measure_boundary),
                            ("profile_count", self.record_workload),
                            ("profile_payload", self.record_payload),
                            ("profiling_detail_samples", self.profiling_detail_samples)):
            original = getattr(self.agent, name, None)
            setattr(self.agent, name, value if self.measure_stages else None)
            resources.callback(setattr, self.agent, name, original)
        if self.process_collection or not self.measure_stages:
            # Inference and environments live in workers. Never serialize a
            # policy wrapper closing over the parent trainer and its hooks.
            return
        # Worker policy-version transforms dispatch to the native methods;
        # the direct collector calls the public step/reset entrypoints.
        worker_local = self.agent.collection_policy is None
        instrument(self.env, "_step" if worker_local else "step", "environment_adapter")
        instrument(self.env, "_reset" if worker_local else "reset", "environment_reset")
        instrument(self.env, "_output", "tensor_construction")
        instrument(self.task, "step", "race_bookkeeping_reward")
        instrument(self.task.env, "step", "race_bookkeeping_reward")
        if self.collection_device == self.agent.device:
            instrument(self.agent.collection_policy, "forward", "policy_inference", self.collection_device)
        for composer in self.task.obs_composers.values():
            instrument(composer, "wrap", "observation_state")
        for composer in self.task.reward_composers.values():
            instrument(composer, "compute", "race_bookkeeping_reward")
        instrument(self.task, "_make_snapshot", "observation_state")
        for controller in self.task.fixed_controllers.values():
            instrument(controller, "act", "fixed_controller")
        for name in ("_split_obs", "_update_centerline_observation_facts", "_attach_central_state", "get_global_state"):
            instrument(self.task.env, name, "observation_state")
        simulator = getattr(self.task.env, "sim", None)
        if simulator is not None:
            instrument(simulator, "step", "physics_overhead")
            instrument(simulator, "refresh_scans", "lidar")
            instrument(simulator.scan_simulator, "scan", "lidar")
            for vehicle in simulator.agents:
                instrument(vehicle, "update_pose", "physics_dynamics")
                instrument(vehicle, "compute_scan", "lidar")
                instrument(vehicle, "check_ttc", "physics_collisions")
                instrument(vehicle, "ray_cast_agents", "lidar")
            original = getattr(simulator, "profile_region", None)
            simulator.profile_region = self.measure_region
            resources.callback(setattr, simulator, "profile_region", original)
        original = getattr(self.task, "profile_region", None)
        self.task.profile_region = self.measure_region
        resources.callback(setattr, self.task, "profile_region", original)
        self.env.profile_call = self.measure_stage
        resources.callback(setattr, self.env, "profile_call", None)

    def _profile_learning(self, category, callback, *args, device=None, **kwargs):
        # Coarse learning timers stay enabled in benchmarks. Detailed CUDA
        # completion timings remain opt-in through measure_cuda_sync.
        if category not in {"rollout_device_transfer", "gae", "optimization"}:
            return self.measure_stage(category, callback, *args, device=device, **kwargs)
        started = time.perf_counter()
        try:
            return self.measure_stage(category, callback, *args, device=device, **kwargs)
        finally:
            self._record_boundary(category, started)

    def _instrument_mpc(self, resources):
        from agents.mpc.racing import RacingMPCAgent
        from wrappers.actions.composer import WheelReferenceAdapter

        self._mpc_ids = []
        for aid, adapter in self.task.fixed_controllers.items():
            controller = adapter.controller if isinstance(adapter, WheelReferenceAdapter) else adapter
            if not isinstance(controller, RacingMPCAgent):
                continue
            self._mpc_ids.append(aid)
            self.mpc_totals.setdefault("agent", {}).setdefault(aid, {})
            original = controller.profile_mpc
            controller.profile_mpc = self._record_mpc
            resources.callback(setattr, controller, "profile_mpc", original)

    def _record_mpc(self, record):
        # Read the same live physical lifecycle used by RaceTask.step. Retired
        # wrecks can still be nearby traffic; they are not active vehicles.
        active = self.task.env.agents
        context = dict(phase=self._timing_phase, agent=record["agent_id"],
                       active_vehicles=len(active),
                       active_learners=sum(aid in active for aid in self.trainable_ids),
                       active_mpc=sum(aid in active for aid in self._mpc_ids),
                       traffic=record["traffic_count"], starts=record["optimization_starts"],
                       warm_used=record["warm_used"], cold_start=record["cold_start"],
                       new_shoot_signatures=int(record["new_shoot_signatures"] > 0))
        groups = [("all", "all"), *context.items(),
                  ("agent_phase", f"{context['agent']}/{context['phase']}")]
        for dimension, key in groups:
            bucket = self.mpc_totals.setdefault(dimension, {}).setdefault(str(key), {})
            bucket["calls"] = bucket.get("calls", 0)+1
            for name in self._MPC_COUNTERS:
                bucket[name] = bucket.get(name, 0)+record[name]
            for name in ("stages", "solver_statuses"):
                totals = bucket.setdefault(name, {})
                for stage, value in record[name].items():
                    totals[stage] = totals.get(stage, 0)+value

    @classmethod
    def _mpc_statistics(cls, bucket):
        result = {name: bucket.get(name, 0) for name in cls._MPC_COUNTERS}
        result["solver_statuses"] = dict(bucket.get("solver_statuses", {}))
        calls, seconds = bucket.get("calls", 0), bucket.get("seconds", 0.0)
        starts, nfev = bucket.get("optimization_starts", 0), bucket.get("nfev", 0)
        result.update(calls=calls, seconds=seconds,
                      mean_ms_per_call=1000*seconds/calls if calls else 0.0,
                      mean_nfev_per_optimization=nfev/starts if starts else 0.0,
                      mean_nit_per_optimization=bucket.get("nit", 0)/starts if starts else 0.0,
                      solver_failure_rate=bucket.get("solver_failures", 0)/starts if starts else 0.0,
                      mean_solver_ms=1000*bucket.get("solver_seconds", 0)/starts if starts else 0.0,
                      mean_objective_ms=1000*bucket.get("objective_seconds", 0)/nfev if nfev else 0.0)
        for name in ("braking_fallback", "braking_selected", "alternative_start_decisions", "warm_used"):
            result[f"{name}_rate"] = bucket.get(name, 0)/calls if calls else 0.0
        result["stages"] = {name: dict(seconds=value,
            mean_ms_per_call=1000*value/calls if calls else 0.0,
            percent_mpc=100*value/seconds if seconds else 0.0)
            for name, value in bucket.get("stages", {}).items()}
        return result

    def mpc_summary(self):
        if not self.measure_mpc:
            return {}
        groups = {dimension: {key: self._mpc_statistics(bucket) for key, bucket in values.items()}
                  for dimension, values in self.mpc_totals.items()}
        overall = groups.pop("all", {}).get("all", self._mpc_statistics({}))
        for dimension, keys in (("phase", self.stage_seconds), ("active_vehicles", range(1, 5))):
            values = groups.setdefault(dimension, {})
            for key in keys:
                values.setdefault(str(key), self._mpc_statistics({}))
        decisions = sum(self.mpc_environment_decisions.values())
        now = self._run_finished or time.perf_counter()
        elapsed = max(now-self._run_started, 0.0) if self._run_started is not None else 0.0
        overall.update(environment_decisions=decisions,
                       ms_per_environment_decision=1000*overall["seconds"]/decisions if decisions else 0.0,
                       end_to_end_seconds=elapsed,
                       percent_end_to_end=100*overall["seconds"]/elapsed if elapsed else 0.0)
        for phase, values in groups["phase"].items():
            count = self.mpc_environment_decisions.get(phase, 0)
            values["environment_decisions"] = count
            values["ms_per_environment_decision"] = 1000*values["seconds"]/count if count else 0.0
        return dict(overall=overall, **groups, definitions={
            "scope": "Training collection only; totals reset at each train() call and accumulate across episodes.",
            "seconds": "Wall time inside RacingMPCAgent.act, excluding adapter and post-call aggregation.",
            "stages": "Exclusive seconds; scipy_optimization excludes objective_evaluation. other includes bookkeeping.",
            "solver_seconds": "Inclusive minimize wall time; diagnostic only, do not add to exclusive stages.",
            "nfev_nit": "Summed SciPy OptimizeResult metadata; means divide by optimization_starts.",
            "environment_decisions": "All training joint decisions, including decisions with no active MPC opponents.",
            "percent_end_to_end": "MPC seconds / trainer wall time, including collection, updates, and hooks; excludes application setup.",
            "activity": "RaceEnv.agents; nearby traffic can include retired stationary vehicles.",
            "braking": "fallback means no feasible candidate; selected also counts feasible braking candidates.",
            "phase": "Collector initialization, then profiling_warmup_updates completed updates, then steady.",
            "cold_start": "First MPC decision of each episode; map/JIT work is included in its phase.",
            "new_shoot_signatures": "Calls adding Numba shooting signatures, including cache loads; not isolated JIT compile time.",
            "groups": "Each grouping is an independent partition; do not sum different dimensions."})

    def mpc_metrics(self):
        if not self.measure_mpc:
            return {}
        summary = self.mpc_summary()
        result = {}
        for prefix, values in [("all", summary["overall"]),
                               *[(f"agent/{key}", value) for key, value in summary.get("agent", {}).items()],
                               *[(f"phase/{key}", value) for key, value in summary["phase"].items()]]:
            for key, value in values.items():
                if isinstance(value, (int, float)):
                    result[f"perf/mpc/{prefix}/{key}"] = value
        return result

    def _instrument_hybrid(self, resources):
        from agents.fixed.hybrid import HybridPPFTGAgent
        from wrappers.actions.composer import WheelReferenceAdapter

        self._hybrid_ids = []
        for aid, adapter in self.task.fixed_controllers.items():
            controller = adapter.controller if isinstance(adapter, WheelReferenceAdapter) else adapter
            if not isinstance(controller, HybridPPFTGAgent):
                continue
            self._hybrid_ids.append(aid)
            self.hybrid_totals.setdefault("agent", {}).setdefault(aid, {})
            original = controller.profile_hybrid
            controller.profile_hybrid = self._record_hybrid
            resources.callback(setattr, controller, "profile_hybrid", original)

    def _record_hybrid(self, record):
        active = self.task.env.agents
        context = dict(phase=self._timing_phase, agent=record["agent_id"],
                       active_vehicles=len(active),
                       active_learners=sum(aid in active for aid in self.trainable_ids),
                       active_hybrid=sum(aid in active for aid in self._hybrid_ids),
                       traffic=record["traffic_count"], mode=record["mode"],
                       blocked=record["blocked"], emergency_brake=record["emergency_brake"],
                       invalid_state=record["invalid_state"], cold_start=record["cold_start"],
                       map_changed=record["map_changed"])
        groups = [("all", "all"), *context.items(),
                  ("agent_phase", f"{context['agent']}/{context['phase']}")]
        for dimension, key in groups:
            bucket = self.hybrid_totals.setdefault(dimension, {}).setdefault(str(key), {})
            bucket["calls"] = bucket.get("calls", 0) + 1
            for name in self._HYBRID_COUNTERS:
                bucket[name] = bucket.get(name, 0) + record[name]
            bucket["seconds_squared"] = bucket.get("seconds_squared", 0.) + record["seconds"] ** 2
            bucket["max_seconds"] = max(bucket.get("max_seconds", 0.), record["seconds"])
            for name in ("stages", "stage_calls"):
                totals = bucket.setdefault(name, {})
                for stage, value in record[name].items():
                    totals[stage] = totals.get(stage, 0) + value

    @classmethod
    def _hybrid_statistics(cls, bucket):
        mean_counters = {"input_speed", "target_speed", "abs_steering", "lidar_hits", "path_samples", "gap_candidates"}
        result = {name: bucket.get(name, 0) for name in cls._HYBRID_COUNTERS if name not in mean_counters}
        calls, seconds = bucket.get("calls", 0), bucket.get("seconds", 0.)
        mean = seconds / calls if calls else 0.
        result.update(calls=calls, mean_ms_per_call=1000 * mean,
                      max_ms_per_call=1000 * bucket.get("max_seconds", 0.),
                      std_ms_per_call=1000 * math.sqrt(max(0., bucket.get("seconds_squared", 0.) / calls - mean ** 2)) if calls else 0.)
        for name in cls._HYBRID_COUNTERS:
            if name == "seconds":
                continue
            key = f"mean_{name}" if name in mean_counters else f"{name}_rate"
            result[key] = bucket.get(name, 0) / calls if calls else 0.
        result["stages"] = {}
        for name in ("map_preparation", "pure_pursuit", "speed_planning", "lidar_preprocessing",
                     "traffic_prediction", "path_checks", "gap_selection", "smoothing", "other"):
            value = bucket.get("stages", {}).get(name, 0.)
            invocations = bucket.get("stage_calls", {}).get(name, 0)
            result["stages"][name] = dict(seconds=value, calls=invocations,
                mean_ms_per_call=1000 * value / calls if calls else 0.,
                mean_ms_per_invocation=1000 * value / invocations if invocations else 0.,
                percent_hybrid=100 * value / seconds if seconds else 0.)
        return result

    def hybrid_summary(self):
        if not self.measure_hybrid:
            return {}
        groups = {dimension: {key: self._hybrid_statistics(bucket) for key, bucket in values.items()}
                  for dimension, values in self.hybrid_totals.items()}
        overall = groups.pop("all", {}).get("all", self._hybrid_statistics({}))
        for dimension, keys in (("phase", self.stage_seconds), ("active_vehicles", range(1, 5)),
                                ("mode", ("pp", "ftg", "invalid"))):
            values = groups.setdefault(dimension, {})
            for key in keys:
                values.setdefault(str(key), self._hybrid_statistics({}))
        decisions = sum(self.hybrid_environment_decisions.values())
        now = self._run_finished or time.perf_counter()
        elapsed = max(now - self._run_started, 0.) if self._run_started is not None else 0.
        overall.update(environment_decisions=decisions,
                       ms_per_environment_decision=1000 * overall["seconds"] / decisions if decisions else 0.,
                       end_to_end_seconds=elapsed,
                       percent_end_to_end=100 * overall["seconds"] / elapsed if elapsed else 0.)
        for phase, values in groups["phase"].items():
            count = self.hybrid_environment_decisions.get(phase, 0)
            values["environment_decisions"] = count
            values["ms_per_environment_decision"] = 1000 * values["seconds"] / count if count else 0.
        for values in groups["mode"].values():
            values["fraction"] = values["calls"] / overall["calls"] if overall["calls"] else 0.
        return dict(overall=overall, **groups, definitions={
            "scope": "Training collection only; totals reset at each train() call and accumulate across episodes.",
            "seconds": "Wall time inside HybridPPFTGAgent.act, excluding adapter conversion and post-call aggregation.",
            "stages": "Exclusive sequential seconds; other covers bookkeeping and early-return work. Pure Pursuit is computed in FTG calls too.",
            "stage_means": "mean_ms_per_call divides by all controller calls; mean_ms_per_invocation divides by that stage's calls.",
            "environment_decisions": "All training joint decisions, including decisions with no active hybrid opponents.",
            "percent_end_to_end": "Hybrid seconds / trainer wall time including updates and hooks, excluding application setup.",
            "mode": "Final decision mode; invalid labels invalid pose, velocity, yaw, steering, or grip. FTG includes hysteresis and missing-scan stops.",
            "braking": "Commanded target speed below measured forward speed by more than 0.001 m/s; stopped means target <= 0.000001 m/s.",
            "mode_switch": "PP/FTG transitions within valid decisions; episode/map resets are not switches.",
            "no_gap": "FTG search returned no gap; missing scans and emergency traffic braking have separate counters.",
            "phase": "Collector initialization, then profiling_warmup_updates completed updates, then steady.",
            "cold_start": "First decision after episode/map reset; map preparation and any JIT/cache work remain in the calling stage.",
            "traffic": "Forward nearby cars used by the short traffic envelope, including retired stationary wrecks; active counts use RaceEnv.agents.",
            "dispersion": "Population standard deviation and maximum per-call time; no per-decision samples retained.",
            "work": "Mean lidar_hits counts occupied scan returns; path_samples counts centerline preview points; gap_candidates counts tested steering arcs across gap tiers.",
            "commands": "Mean input/target speed in m/s and absolute physical steering in radians, before adapter conversion.",
            "groups": "Each grouping is an independent partition; do not sum different dimensions."})

    def hybrid_metrics(self):
        if not self.measure_hybrid:
            return {}
        summary = self.hybrid_summary()
        result = {}
        for prefix, values in [("all", summary["overall"]),
                               *[(f"agent/{key}", value) for key, value in summary.get("agent", {}).items()],
                               *[(f"phase/{key}", value) for key, value in summary["phase"].items()],
                               *[(f"mode/{key}", value) for key, value in summary["mode"].items()]]:
            for key, value in values.items():
                if isinstance(value, (int, float)):
                    result[f"perf/hybrid/{prefix}/{key}"] = value
            for stage, fields in values["stages"].items():
                for key, value in fields.items():
                    result[f"perf/hybrid/{prefix}/stages/{stage}/{key}"] = value
        return result

    def _rate_counters(self):
        if self.distributed:
            progress = self.checkpoint_progress()
            return tuple(progress[name] for name in ("environment_steps", "physics_steps", "agent_steps", "optimizer_steps"))
        return (self._environment_steps, self._physics_steps, self._agent_steps, self._optimizer_steps)

    def _synchronize_progress(self):
        if self.distributed is None:
            return
        names = ("environment_steps", "physics_steps", "agent_steps", "completed_episodes")
        values = self.distributed.sum([self._environment_steps, self._physics_steps, self._agent_steps,
                                       self.reports.completed, self._pending_learning_steps]).tolist()
        self._global_pending_steps = values.pop()
        self._global_progress = dict(zip(names, values))
        self._global_progress["next_episode"] = int(self.distributed.maximum(self.reports.next_episode))
        self._distributed_stop = bool(self.distributed.maximum(int(self._should_stop())))

    def _dispatch_episodes(self, metrics):
        if self.distributed is None:
            return self.reports.dispatch(metrics)
        packets = self.distributed.gather(self.reports.pending_episodes)
        self.reports.pending_episodes.clear()
        if not self.distributed.primary:
            return
        episodes = [episode for packet in packets for episode in packet]
        first = self.checkpoint_progress()["completed_episodes"] - len(episodes)
        for index, (episode, reward, info, facts) in enumerate(episodes):
            values = {**metrics, **facts, **self.counter_metrics(), "episode/completion_index": first + index}
            race = values.get("race_record")
            if race is not None:
                race.update(completion_index=first + index, reported_at_environment_steps=self.collected_steps,
                            environment_decisions_total=self.collected_steps)
            for hook in self.hooks:
                self.call_hook(hook, "on_episode_end", episode, reward, info, values)

    def _cache_distributed_checkpoint(self):
        if self.distributed is None:
            return
        from agents.common.checkpoints import capture_rng
        local = {"progress": self._local_progress(), "rng": capture_rng(self.distributed.device),
                 "recovery_seed": getattr(self.task.env, "seed", None) or 0}
        self._distributed_checkpoint = {
            "world_size": self.distributed.world_size, "workers_per_rank": self.parallel_envs,
            "envs_per_worker": self.envs_per_worker, "ranks": self.distributed.gather(local)}

    def _finish_process_phase(self):
        if self._process_phase_started is not None:
            self.process_cpu_seconds[self._timing_phase] += time.process_time() - self._process_phase_started
            self._process_phase_started = None

    def _set_timing_phase(self, phase):
        self._finish_process_phase()
        self._timing_phase = phase
        self._process_phase_started = time.process_time()

    def _record_boundary(self, name, started):
        values = self.boundary_seconds[self._timing_phase]
        values[name] = values.get(name, 0.) + time.perf_counter() - started

    @contextmanager
    def measure_boundary(self, name, *, exclude_services=False):
        """Inclusive parent host wall time, nested in existing envelopes.

        No CUDA synchronization and no subtraction from historical stage timers.
        The optional nonservice variant excludes only existing service timers.
        """
        if not self.measure_stages:
            yield
            return
        services = sum(self.service_seconds.values()) if exclude_services else 0.
        started = time.perf_counter()
        try:
            yield
        finally:
            if exclude_services:
                started += sum(self.service_seconds.values()) - services
            self._record_boundary(name, started)
            calls = self.boundary_calls[self._timing_phase]
            calls[name] = calls.get(name, 0) + 1

    def record_workload(self, name, value=1):
        if self.measure_stages:
            counts = self.workload_counts[self._timing_phase]
            counts[name] = counts.get(name, 0) + value

    def record_payload(self, name, data, *, destination=None, trajectories=1):
        if not self.measure_stages:
            return
        # Count calls/leaves, not CUDA memcpy operations. Storage-span unions
        # avoid counting observation aliases twice without reading tensor data.
        # A grouped transfer is one call but still represents its original
        # physical trajectories; neither counter counts optimization samples.
        with self.measure_boundary("profiling_payload"):
            source = "cpu" if destination is not None else None
            if destination is not None and torch.device(destination).type != "cuda":
                return
            leaves, size = tensor_payload(data, source_device=source)
            self.record_workload(name + "_tensor_leaves", leaves)
            self.record_workload(name + "_storage_span_bytes", size)
            if destination is not None and leaves:
                self.record_workload("cpu_to_cuda_tensordict_calls")
                self.record_workload("transferred_trajectories", trajectories)

    @staticmethod
    def _merge_profile(target, source):
        for key, value in source.items():
            if isinstance(value, dict):
                OnPolicyTrainer._merge_profile(target.setdefault(key, {}), value)
            elif key == "max_seconds":
                target[key] = max(target.get(key, 0.), value)
            else:
                target[key] = target.get(key, 0) + value

    def _receive_worker_profile(self, worker, packet):
        self.worker_metrics[worker] = packet["process"]
        self._merge_profile(self.inference_profile[self._timing_phase], packet.get("inference", {}))
        for name in ("stage_seconds", "stage_calls", "scope_seconds"):
            target = getattr(self, "worker_" + name)
            for phase, values in packet.get(name, {}).items():
                phase = "initialization" if phase == "initialization" else self._timing_phase
                self._merge_profile(target[phase], values)
        for kind in ("mpc", "hybrid"):
            groups = packet.get(kind, {})
            for dimension in ("phase", "agent_phase"):
                groups[dimension] = {
                    (self._timing_phase if dimension == "phase" else key.rsplit("/", 1)[0] + "/" + self._timing_phase): values
                    for key, values in groups.get(dimension, {}).items()}
            self._merge_profile(getattr(self, kind + "_totals"), groups)

    def _sample_peak_rss(self):
        if resource is not None:
            # ru_maxrss is bytes on macOS and KiB on other supported Unix hosts.
            self._peak_rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
                1 if sys.platform == "darwin" else 1024)

    def performance_metrics(self):
        if self._run_started is None:
            return {}
        now = self._run_finished or time.perf_counter()
        elapsed = max(now - self._run_started, 1e-9)
        names = ("environment_steps", "physics_steps", "learner_samples", "optimizer_steps")
        result = {f"perf/{name}_per_second": (value - base) / elapsed
                  for name, value, base in zip(names, self._rate_counters(), self._rate_baseline)}
        result["perf/elapsed_seconds"] = elapsed
        if self._run_finished is not None:
            state = getattr(getattr(self.agent, "optimizer", None), "state", {})
            tensors = (value for parameter in state.values() for value in parameter.values()
                       if isinstance(value, torch.Tensor))
            result["perf/optimizer_state_tensor_bytes"] = sum(t.numel() * t.element_size() for t in tensors)
        from agents.common.compilation import compilation_metrics
        compilation = getattr(self.agent, "compilation_config", dict(actor=False, critic=False,
                                                                     backend="inductor", mode="default"))
        result.update({f"perf/compilation/{key}": value for key, value in compilation.items()})
        result["perf/compilation/cuda_graphs"] = False
        result["perf/compilation/gae_deactivate_vmap"] = compilation["critic"]
        if compilation["actor"] or compilation["critic"]:
            result.update({"perf/compilation/" + key: value for key, value in compilation_metrics().items()})
            result["perf/compilation/first_call_includes_execution"] = True
            result["perf/compilation/first_call_excludes_backward_and_later_recompiles"] = True
        result["perf/end_to_end_env_steps_per_second"] = result["perf/environment_steps_per_second"]
        result.update({"perf/collection_device": str(self.collection_device),
                       "perf/collection_backend": self.collection_backend,
                       "perf/learner_device": str(self.agent.device),
                       "perf/worker_count": self.parallel_envs,
                       "perf/envs_per_worker": self.envs_per_worker,
                       "perf/environment_slots": self.total_envs,
                       "perf/worker_wait_overlaps_collection": True,
                       "perf/worker_collection_includes_central_inference": self.centralized_collection,
                       "perf/learning_cuda_completion_timing": self.measure_stages and self.measure_cuda_sync,
                       "perf/action_transfer_in_collection": self.collection_device.type == "cuda"})
        if self.measure_stages and self.measure_cuda_sync and self.collection_device.type == "cuda":
            result["perf/cuda_collection/device_to_cpu_seconds"] = self.cuda_copy_seconds + sum(
                values.get("collection_device_to_cpu_seconds", 0.) for values in self.worker_metrics.values())
            result["perf/cuda_collection/device_to_cpu_calls"] = self.cuda_copy_calls + sum(
                values.get("collection_device_to_cpu_calls", 0) for values in self.worker_metrics.values())
            result["perf/cuda_collection/cpu_to_device_seconds"] = self.cuda_upload_seconds + sum(
                values.get("collection_cpu_to_device_seconds", 0.) for values in self.worker_metrics.values())
            result["perf/cuda_collection/cpu_to_device_calls"] = self.cuda_upload_calls + sum(
                values.get("collection_cpu_to_device_calls", 0) for values in self.worker_metrics.values())
        cuda_devices = {}
        for role, device in (("learner", self.agent.device), ("inference", self.collection_device)):
            device = torch.device(device)
            if device.type == "cuda":
                index = device.index if device.index is not None else torch.cuda.current_device()
                cuda_devices.setdefault(index, []).append(role)
        for index, roles in cuda_devices.items():
            device = torch.device("cuda", index)
            properties = torch.cuda.get_device_properties(device)
            prefix = f"perf/cuda_devices/{index}/"
            result.update({prefix + "roles": roles,
                           prefix + "name": properties.name,
                           prefix + "uuid": str(properties.uuid),
                           prefix + "parent_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                           prefix + "parent_peak_reserved_bytes": torch.cuda.max_memory_reserved(device)})
        if cuda_devices:
            # Retain the original single-device fields for older report readers.
            index = next(iter(cuda_devices))
            cuda_device = torch.device("cuda", index)
            result["perf/cuda_device_name"] = torch.cuda.get_device_name(cuda_device)
            result["perf/cuda_device_index"] = index
            result["perf/cuda_parent_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(cuda_device)
            result["perf/cuda_parent_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(cuda_device)
        result.update({f"perf/boundaries/{phase}/{name}_seconds": seconds
            for phase, values in self.boundary_seconds.items() for name, seconds in values.items()})
        for worker, values in self.worker_metrics.items():
            result.update({f"perf/workers/{worker}/{name}": value for name, value in values.items()})
        result.update(self.worker_batch_metrics)
        result.update({"perf/startup/" + name: value for name, value in self.collector_startup.items()})
        if self.measure_collector_startup:
            for stage in ("policy_ready", "environment_construction", "initial_weight_receive"):
                workers = {worker: values[f"startup/{stage}_seconds"]
                           for worker, values in self.worker_metrics.items()
                           if f"startup/{stage}_seconds" in values}
                if workers:
                    slowest = max(workers, key=workers.get)
                    result[f"perf/startup/slowest_{stage}_worker"] = slowest
                    result[f"perf/startup/slowest_{stage}_seconds"] = workers[slowest]
        if self.measure_stages:
            result["perf/inference/cuda_completion_timing"] = self.measure_cuda_sync
            result["perf/inference/worker_seconds_overlap"] = not self.centralized_collection
            for phase, values in self.inference_profile.items():
                if not values.get("calls"):
                    continue
                prefix = f"perf/inference/{phase}/"
                result.update({prefix + name: value for name, value in values.items()})
                result.update({prefix + "mean_environment_batch": values["environment_rows"] / values["calls"],
                               prefix + "mean_agent_batch": values["agent_rows"] / values["calls"],
                               prefix + "mean_latency_ms": 1000 * values["seconds"] / values["calls"]})
        result.update({f"perf/worker_stages/{phase}/{name}_seconds": seconds
            for phase, values in self.worker_stage_seconds.items() for name, seconds in values.items()})
        result.update({f"perf/worker_stages/{phase}/{name}_calls": calls
            for phase, values in self.worker_stage_calls.items() for name, calls in values.items()})
        result.update({f"perf/worker_scopes/{phase}/{name}_seconds": seconds
            for phase, values in self.worker_scope_seconds.items() for name, seconds in values.items()})
        cpu = dict(self.process_cpu_seconds)
        if self._process_phase_started is not None:
            cpu[self._timing_phase] += time.process_time() - self._process_phase_started
        result.update({f"perf/process/{phase}_cpu_seconds": seconds for phase, seconds in cpu.items()})
        result["perf/process/cpu_seconds"] = sum(cpu.values())
        result["perf/process/cpu_percent"] = 100 * sum(cpu.values()) / elapsed
        if self._run_finished is None:
            self._sample_peak_rss()
        if self._peak_rss_bytes is not None:
            result["perf/process/peak_rss_bytes"] = self._peak_rss_bytes
        result.update({f"perf/process/{name}": value for name, value in self._process_placement.items()})
        result["perf/collection_batches"] = self._collection_batches
        if self.distributed:
            result.update({"perf/distributed/world_size": self.distributed.world_size,
                           "perf/distributed/rank": self.distributed.rank,
                           "perf/distributed/global_workers": self.parallel_envs * self.distributed.world_size,
                           "perf/distributed/global_environment_slots": self.total_envs * self.distributed.world_size})
        result["perf/last_collection_batch_frames"] = self._last_collection_batch_frames
        if self._steady_started is not None:
            duration = max((self._steady_finished or now) - self._steady_started, 1e-9)
            result["perf/steady_elapsed_seconds"] = duration
            result.update({f"perf/steady_{name}": value - base
                for name, value, base in zip(names, self._rate_counters(), self._steady_baseline)})
            result.update({f"perf/steady_{name}_per_second": (value - base) / duration
                for name, value, base in zip(names, self._rate_counters(), self._steady_baseline)})
        if self.measure_stages:
            result.update({"perf/profiling/detail_samples": self.profiling_detail_samples,
                           "perf/profiling/attribution_adds_cuda_sync": False,
                           "perf/profiling/event_dispatch_excludes_measured_services": self.measure_services})
            result.update({f"perf/boundaries/{phase}/{name}_calls": calls
                           for phase, values in self.boundary_calls.items() for name, calls in values.items()})
            result.update({f"perf/workload/{phase}/{name}": value
                           for phase, values in self.workload_counts.items() for name, value in values.items()})
            for phase, values in self.workload_counts.items():
                if values.get("trajectory_count"):
                    result[f"perf/workload/{phase}/mean_trajectory_length"] = (
                        values["trajectory_rows"] / values["trajectory_count"])
            result.update({f"perf/stages/{phase}/{name}_seconds": seconds
                for phase, values in self.stage_seconds.items() for name, seconds in values.items()})
            result.update({f"perf/stages/{phase}/{name}_calls": calls
                for phase, values in self.stage_calls.items() for name, calls in values.items()})
            result.update({f"perf/scopes/{phase}/{name}_seconds": seconds
                for phase, values in self.scope_seconds.items() for name, seconds in values.items()})
            result["perf/measure_cuda_sync"] = self.measure_cuda_sync
            result["perf/initialization_seconds"] = self.initialization_seconds + sum(self.stage_seconds["initialization"].values())
            result["perf/warmup_seconds"] = sum(self.stage_seconds["warmup"].values())
        result.update(self.mpc_metrics())
        result.update(self.hybrid_metrics())
        result.update(self.rank_metrics)
        return result

    def call_hook(self, hook, method, *args):
        callback = getattr(hook, method, None)
        if callback:
            return self.measure_service(getattr(hook, "service_name", None), callback, *args)

    def service_metrics(self):
        return ({f"perf/{name}_seconds": seconds for name, seconds in self.service_seconds.items()}
                if self.measure_services else {})

    def _local_progress(self):
        return {"environment_steps": self._environment_steps, "agent_steps": self._agent_steps,
                "physics_steps": self._physics_steps, "completed_episodes": self.reports.completed,
                "updates": self._updates, "optimizer_steps": self._optimizer_steps,
                "next_episode": self.reports.next_episode}

    def checkpoint_progress(self):
        return {**self._local_progress(), **(self._global_progress or {}),
                "updates": self._updates, "optimizer_steps": self._optimizer_steps}

    def counter_metrics(self):
        progress = self.checkpoint_progress()
        metrics = {"train/" + key: progress[key] for key in (
            "environment_steps", "physics_steps", "agent_steps", "completed_episodes", "updates")}
        if getattr(self.agent, "hierarchical", None):
            metrics.update({"hierarchical/ll_decisions": progress["environment_steps"],
                            "hierarchical/hl_decisions": progress["agent_steps"],
                            "hierarchical/hl_learner_samples": progress["agent_steps"],
                            "hierarchical/simulated_seconds": progress["physics_steps"] * self.task.timestep})
        metrics["train/optimizer_steps_total"] = self._optimizer_steps
        if self.continual is not None:
            metrics.update(self.continual.progress_metrics())
        if self.process_collection:
            metrics.update({
                "train/budget_step_overshoot": max(0, progress["environment_steps"] - self.total_steps) if self.total_steps is not None else 0,
                "train/budget_episode_overshoot": max(0, progress["completed_episodes"] - self.n_episodes) if self.total_steps is None and self.n_episodes is not None else 0,
            })
        return metrics

    def checkpoint_state(self):
        """Recovery at a completed update; the next collection starts a new race.

        Simulator/controller state and partial episodes are deliberately not
        serialized. Map/spawn/friction generators restart at recovery_seed.
        This is deterministic recovery, not an exact next-transition resume.
        """
        from agents.common.checkpoints import RESUME_BOUNDARY, capture_rng, optimization_contract
        if not self.checkpoint_ready or getattr(self.agent, "_pending_batches", []):
            raise ValueError("Resumable checkpoints require a completed update with no pending trajectories")
        if self.distributed and self._distributed_checkpoint is None:
            raise ValueError("Distributed checkpoints require a synchronized checkpoint boundary")
        progress = self.checkpoint_progress()
        completed, total = ((progress["environment_steps"], self.total_steps) if self.total_steps is not None
                            else (progress["completed_episodes"], self.n_episodes))
        return {"boundary": RESUME_BOUNDARY, "optimizer": self.agent.optimizer.state_dict(),
                "scheduler": self.agent.scheduler.state_dict() if self.agent.scheduler is not None else None,
                "optimization_contract": optimization_contract(self.agent),
                "schedule_progress": completed / max(total, 1), "progress": self.checkpoint_progress(),
                "budget": {"total_steps": self.total_steps, "n_episodes": self.n_episodes},
                "rng": capture_rng(self.distributed.device if self.distributed else None),
                "recovery_seed": getattr(self.task.env, "seed", None) or 0,
                "hooks": {type(hook).__name__: hook.state_dict() for hook in self.hooks
                          if hasattr(hook, "state_dict")},
                "recovery": {"discard_partial_episode": True, "environment_schedules": "restart_at_seed"},
                **({"distributed": self._distributed_checkpoint} if self.distributed else {})}

    def restore_training_state(self, state):
        distributed_state = state.get("distributed")
        if bool(distributed_state) != bool(self.distributed):
            raise ValueError("Training recovery must retain distributed execution mode; use transfer to change mode")
        if self.distributed:
            expected = (self.distributed.world_size, self.parallel_envs, self.envs_per_worker)
            actual = tuple(distributed_state[key] for key in ("world_size", "workers_per_rank", "envs_per_worker"))
            if expected != actual:
                raise ValueError("Distributed recovery requires the same world size and collector layout")
            self._global_progress = dict(state["progress"])
            local = distributed_state["ranks"][self.distributed.rank]
            state = {**state, **local}
            state["progress"] = {**local["progress"], "next_episode": self._global_progress["next_episode"]}
        self._resume_state = state
        progress = state["progress"]
        self._environment_steps, self._agent_steps, self._physics_steps = (
            progress["environment_steps"], progress["agent_steps"], progress["physics_steps"])
        self._updates, self._optimizer_steps = progress["updates"], progress["optimizer_steps"]
        self.reports.completed = progress["completed_episodes"]
        self.reports.next_episode = progress["next_episode"]
        for hook in self.hooks:
            if hasattr(hook, "load_state_dict"):
                if type(hook).__name__ not in state["hooks"]:
                    raise ValueError(f"Resume checkpoint missing state for {type(hook).__name__}")
                hook._environment_steps, hook._policy_version = self.checkpoint_progress()["environment_steps"], self._updates
                hook.load_state_dict(state["hooks"][type(hook).__name__])

    @property
    def collected_steps(self):
        return self.checkpoint_progress()["environment_steps"]

    def _should_stop(self):
        return self._distributed_stop or bool(getattr(self.agent, "should_stop", False)) or any(
            getattr(hook, "should_stop", False) for hook in self.hooks)

    def budget_reached(self):
        if self.continual is not None:
            return self.continual.complete
        if self.total_steps is not None:
            return self.checkpoint_progress()["environment_steps"] >= self.total_steps
        return self.n_episodes is not None and self.checkpoint_progress()["completed_episodes"] >= self.n_episodes

    def collection_budget_reached(self):
        return (self.continual.stage_reached() if self.continual is not None
                else self.budget_reached())

    def _diagnostic_stop_reached(self):
        # This limit is execution-only: it never shortens collection rollouts,
        # the LR horizon or the immutable budget stored for recovery.
        return self.stop_after_steps is not None and self.collected_steps >= self.stop_after_steps

    def _set_progress(self):
        setter = getattr(self.agent, "set_training_progress", None)
        if setter:
            progress = self.checkpoint_progress()
            completed, total = ((progress["environment_steps"], self.total_steps) if self.total_steps is not None
                                else (progress["completed_episodes"], self.n_episodes))
            setter(completed / max(total, 1))

    def _process_factories(self):
        from training.process_collection import RaceEnvFactory
        seed = (self._resume_state["recovery_seed"] if self._resume_state is not None
                else self.scenario["experiment"].get("seed"))
        # A missing seed still gets a reproducible worker schedule for this run.
        seed = 0 if seed is None else seed
        options = {name: getattr(self.agent, name, default) for name, default in (
            ("reward_mode", "individual"), ("team_reward_reduction", "mean"),
            ("team_return_mode", None), ("critic_mode", None))}
        return [RaceEnvFactory(
            self.scenario, self.scenario_dir, self.algorithm, self.run_id, worker + self.worker_offset,
            self.parallel_envs * (self.distributed.world_size if self.distributed else 1),
            self.reports.next_episode, (seed + (worker + self.worker_offset) * self.envs_per_worker) % 2**32,
            options, bool(self.reports.transition_hooks), self.focal_id,
            dict(measure_stages=self.measure_stages, measure_mpc=self.measure_mpc,
                 measure_hybrid=self.measure_hybrid, measure_cuda_sync=self.measure_cuda_sync),
            "cpu" if self.centralized_collection else str(self.collection_device), self.envs_per_worker,
            tuple(self._process_placement["cpu_affinity"]) if self._process_placement["cpu_affinity"] is not None else None)
            for worker in range(self.parallel_envs)]

    def _process_batch_steps(self, batch):
        """Validate worker/slot/time axes without indexing any TensorDict leaves."""
        expected_dims = 3 if self.envs_per_worker > 1 else 2
        if batch.ndim != expected_dims or batch.batch_size[0] != self.parallel_envs:
            raise RuntimeError(f"Unexpected process batch layout: {batch.batch_size}")
        if self.envs_per_worker > 1 and batch.batch_size[1] != self.envs_per_worker:
            raise RuntimeError(f"Unexpected grouped process batch layout: {batch.batch_size}")
        return batch.batch_size[-1]

    def _process_streams(self, batch):
        """Yield one chronological time stream per independent race slot."""
        steps = self._process_batch_steps(batch)
        # Unbind each leaf once instead of recursively indexing the TensorDict
        # for every slot. At the parent handoff, batch is already an owned clone;
        # its views survive collector reuse. Merging axes preserves slot order.
        streams = batch.reshape(self.total_envs, steps).unbind(0)
        for environment, stream in enumerate(streams):
            worker, local = divmod(environment, self.envs_per_worker)
            yield worker, local, stream

    def _receive_process_batch(self, batch):
        """Aggregate actual worker decisions, including fixed-only continuations."""
        # The next-state tag is stamped at the action's environment step. The
        # root tag can still describe the previous batch's last observation.
        expected = self._updates - self._initial_updates
        with self.measure_boundary("batch_policy_validation"):
            if not (batch["next", "policy_version"] == expected).all():
                raise RuntimeError(f"Collected a stale policy batch; expected version {expected}")
        if self.measure_collector_startup:
            self.collector_startup["last_collected_policy_version"] = expected
            self.collector_startup["workers_with_verified_policy_version"] = self.parallel_envs
        steps = self._process_batch_steps(batch)
        # Read numerical leaves once. All reporting arithmetic stays on the CPU;
        # the time axis remains independent for every worker/environment slot.
        # Attribute batched work here; sampled scopes below time only the
        # remaining per-slot validation and selected-counter preparation.
        with self.measure_boundary("batch_reporting_numerics"):
            environments = batch["environment_id"].reshape(self.total_envs, steps)
            valid_environments = (environments == (torch.arange(
                self.total_envs, device=environments.device) + self.environment_offset).unsqueeze(-1)).all(dim=1).tolist()
            episodes = batch["environment_episode"].reshape(self.total_envs, steps)
            starts = [[] for _ in range(self.total_envs)]
            for environment, index in (episodes[:, 1:] != episodes[:, :-1]).nonzero().tolist():
                starts[environment].append(index + 1)
            counters = torch.stack((
                batch["next", "decision_physics_steps"].reshape(self.total_envs, steps),
                batch["next", "agent_steps"].reshape(self.total_envs, steps)), dim=-1).cumsum(dim=1)
        ll_durations = batch.get(("next", "steps_to_next_obs"), None)
        ll_prefix = (ll_durations.reshape(self.total_envs, steps).cumsum(dim=1).tolist()
                     if getattr(self.agent, "hierarchical", None) else None)
        profiles = batch.get("worker_profile")
        legacy_events = batch.get(("next", "race_events"), None)
        durations = []
        samples = (profiling_sample_indices(self.total_envs, self.profiling_detail_samples)
                   if self.measure_stages else ())
        report_events = episode_events = 0
        for environment in range(self.total_envs):
            worker, local = divmod(environment, self.envs_per_worker)
            detail = self.measure_boundary if worker * self.envs_per_worker + local in samples else None
            if detail:
                self.record_workload("sampled_reporting_streams")
            if local == 0:
                with detail("sampled_worker_metadata") if detail else nullcontext():
                    location = (worker, 0, 0) if self.envs_per_worker > 1 else (worker, 0)
                    packet = profiles[location].data
                    self._receive_worker_profile(worker, packet)
                    durations.append(packet["collection_seconds"])
            with detail("sampled_stream_validation") if detail else nullcontext():
                if not valid_environments[environment]:
                    raise RuntimeError(f"Unexpected environment ID in worker {worker}, slot {local}")
            with detail("sampled_event_reconstruction") if detail else nullcontext():
                if "race_events" in packet:
                    events = dict(packet["race_events"].get(environment + self.environment_offset, ()))
                else:
                    location = (worker, local) if self.envs_per_worker > 1 else worker
                    events = {index: value for index, value in enumerate(legacy_events[location].tolist())
                              if value}
            # Only reporting and episode boundaries require Python work. Prefix
            # sums preserve the exact counters visible to each hook, including
            # fixed-only decisions and rows without any reporting events.
            with detail("sampled_prefix_counters") if detail else nullcontext():
                positions = sorted({0, steps - 1, *starts[environment], *events})
                selected_counters = counters[environment, positions].tolist()
                selected_episodes = episodes[environment, positions].tolist()
            previous_index, previous_physics, previous_samples = -1, 0, 0
            with detail("sampled_event_dispatch_nonservice", exclude_services=True) if detail else nullcontext():
                for index, local_episode, (physics, samples_count) in zip(positions, selected_episodes, selected_counters):
                    key = environment, local_episode
                    self._worker_policy_starts.setdefault(key, self._updates)
                    decisions = index - previous_index
                    ll_decisions = (ll_prefix[environment][index] - (ll_prefix[environment][previous_index] if previous_index >= 0 else 0)
                                    if ll_prefix is not None else decisions)
                    self._environment_steps += ll_decisions
                    self._physics_steps += physics - previous_physics
                    self._agent_steps += samples_count - previous_samples
                    self._pending_learning_steps += samples_count - previous_samples
                    previous_index, previous_physics, previous_samples = index, physics, samples_count
                    for enabled, counts in ((self.measure_mpc, self.mpc_environment_decisions),
                                            (self.measure_hybrid, self.hybrid_environment_decisions)):
                        if enabled:
                            counts[self._timing_phase] = counts.get(self._timing_phase, 0) + decisions
                    for method, args in events.get(index, ()):
                        if self.measure_stages:
                            report_events += 1
                            episode_events += method in {"on_episode_start", "on_episode_end"}
                        if method == "on_episode_start":
                            self.reports.next_episode = max(self.reports.next_episode, args[0]["episode"] + 1)
                        if method == "on_episode_end":
                            episode, reward, info, metrics = args
                            self.reports.completed += 1
                            race = metrics["race_record"]
                            race.update(environment_decisions_total=self._environment_steps,
                                        reported_at_environment_steps=self._environment_steps,
                                        policy_version_start=self._worker_policy_starts.pop(key),
                                        policy_version_end=self._updates,
                                        worker_id=worker + self.worker_offset)
                            metrics.update(self.counter_metrics())
                            self.reports.pending_episodes.append((episode, reward, info, metrics))
                        else:
                            hooks = self.reports.transition_hooks if method == "on_step" else self.hooks
                            for hook in hooks:
                                self.call_hook(hook, method, *args)
        if self.measure_stages:
            self.record_workload("reporting_streams", self.parallel_envs * self.envs_per_worker)
            self.record_workload("report_events", report_events)
            self.record_workload("episode_events", episode_events)
        self.worker_batch_metrics = {
            "perf/workers/batch_collection_min_seconds": min(durations),
            "perf/workers/batch_collection_max_seconds": max(durations),
            "perf/workers/batch_collection_mean_seconds": sum(durations) / len(durations),
            "perf/workers/batch_imbalance_ratio": max(durations) / max(sum(durations) / len(durations), 1e-9),
        }
        values = self.boundary_seconds[self._timing_phase]
        for name, value in (("worker_collection_sum", sum(durations)),
                            ("worker_collection_max", max(durations)),
                            ("worker_collection_min", min(durations)),
                            ("worker_wait", len(durations) * max(durations) - sum(durations))):
            values[name] = values.get(name, 0.) + value

    @staticmethod
    def _process_rollouts(pending, *, profile=None):
        """Join time within environment slots and split physical races before GAE."""
        rollouts = []
        samples = profiling_sample_indices(len(pending), profile.profiling_detail_samples) if profile else ()
        for index, chunks in enumerate(pending.values()):
            detail = profile.measure_boundary if index in samples else None
            if detail:
                profile.record_workload("sampled_reconstruction_streams")
            with detail("sampled_trajectory_concatenation") if detail else nullcontext():
                data = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
            with detail("sampled_inactive_filtering") if detail else nullcontext():
                active = data["agents", "active"].any(dim=(-2, -1))
                if not active.all():
                    data = data[active]
            if not data.batch_size.numel():
                continue
            with detail("sampled_trajectory_splitting") if detail else nullcontext():
                episodes = data["environment_episode"].squeeze(-1)
                boundaries = (episodes[1:] != episodes[:-1]).nonzero().flatten().add(1).tolist()
                start = 0
                for end in [*boundaries, len(data)]:
                    rollouts.append(data[start:end])
                    start = end
        if profile:
            profile.record_workload("trajectory_count", len(rollouts))
            profile.record_workload("trajectory_rows", sum(len(rollout) for rollout in rollouts))
        return rollouts

    def train(self, n_episodes=0, *, total_steps=None, finalize=True):
        self._run_started, self._run_finished = time.perf_counter(), None
        self._process_placement = cpu_placement()
        self._process_placement.pop("cpu_topology")
        self._collection_batches = self._last_collection_batch_frames = 0
        self._steady_started = self._steady_finished = None
        self.boundary_seconds = {phase: {} for phase in self.stage_seconds}
        self.workload_counts = {phase: {} for phase in self.stage_seconds}
        self.boundary_calls = {phase: {} for phase in self.stage_seconds}
        self.worker_stage_seconds = {phase: {} for phase in self.stage_seconds}
        self.worker_stage_calls = {phase: {} for phase in self.stage_seconds}
        self.worker_scope_seconds = {phase: {} for phase in self.stage_seconds}
        self.worker_metrics = {}
        self.worker_batch_metrics = {}
        self.inference_profile = {phase: {} for phase in self.stage_seconds}
        self.cuda_copy_seconds = 0.
        self.cuda_copy_calls = 0
        self.cuda_upload_seconds = 0.
        self.cuda_upload_calls = 0
        self._rate_baseline = self._rate_counters()
        self._initial_updates = self._updates
        self._synchronize_progress()
        self.process_cpu_seconds = dict.fromkeys(self.stage_seconds, 0.0)
        self._set_timing_phase("initialization")
        self.mpc_totals = {}
        self.mpc_environment_decisions = {}
        self.hybrid_totals = {}
        self.hybrid_environment_decisions = {}
        if total_steps is not None and (type(total_steps) is not int or total_steps <= 0):
            raise ValueError("total_steps must be a positive integer")
        if total_steps is None and (type(n_episodes) is not int or n_episodes < 0):
            raise ValueError("n_episodes must be a nonnegative integer")
        if self.stop_after_steps is not None and total_steps is None:
            raise ValueError("experiment.stop_after_steps requires a total_steps budget")
        if self._resume_state is not None:
            from utils.torch_io import validate_checkpoint_compatibility
            validate_checkpoint_compatibility(self._resume_state["budget"], {
                "total_steps": total_steps, "n_episodes": n_episodes})
        for hook in self.hooks:
            bind = getattr(hook, "bind_trainer", None)
            if bind:
                bind(self)
        self.total_steps, self.n_episodes = total_steps, n_episodes
        self.env = NativeRaceTorchRLEnv(
            self.task, reward_mode=getattr(self.agent, "reward_mode", "individual"),
            team_reward_reduction=getattr(self.agent, "team_reward_reduction", "mean"))
        self.env.render_mode = "human" if self.render else None
        process = self.process_collection
        if not process:
            self.env.on_reset = self.reports.reset
            self.env.on_decision = self.reports.decision
            self.env.on_physics_step = self.reports.physics
        if self.measure_stages:
            self.initialization_seconds += time.perf_counter() - self._run_started
        pending = {} if process else []
        collection_started = time.perf_counter()
        collection_service_seconds = sum(self.service_seconds.values())
        metrics = {}
        collector = None
        central_env = None
        central_threads = None
        update_environment_steps, update_physics_steps, update_agent_steps = self._rate_counters()[:3]
        self._set_progress()

        def report_update(updated, update_started):
            nonlocal collection_started, update_environment_steps, update_physics_steps, update_agent_steps
            nonlocal collection_service_seconds
            if updated:
                if self.distributed:
                    names = ("train/rollout_steps", "train/rollout_agent_samples")
                    totals = self.distributed.sum([updated[name] for name in names]).tolist()
                    updated.update(zip(names, totals))
                self._updates += 1
                self._optimizer_steps += int(updated["train/optimizer_steps"])
                decisions, physics, samples = self._rate_counters()[:3]
                updated.update({
                    **self.counter_metrics(),
                    **self.service_metrics(),
                    **self.performance_metrics(),
                    "train/update_environment_steps": decisions - update_environment_steps,
                    "train/update_physics_steps": physics - update_physics_steps,
                    **({"hierarchical/last_collection_batch_ll_decisions": self._last_batch_ll_decisions,
                        "hierarchical/collection_batch_ll_decisions": json.dumps(self._batch_ll_since_update)}
                       if getattr(self.agent, "hierarchical", None) else {}),
                    "train/update_agent_samples": samples - update_agent_steps,
                    "perf/update_seconds": time.perf_counter() - update_started,
                    "perf/collection_seconds": max(0.0, update_started - collection_started - (
                        sum(self.service_seconds.values()) - collection_service_seconds)),
                })
                if process:
                    frames = (int(self.distributed.sum(self._last_collection_batch_frames))
                              if self.distributed else self._last_collection_batch_frames)
                    requested = self.global_frames_per_batch
                    updated.update({
                        "train/update_sample_overshoot": max(0, updated["train/rollout_agent_samples"] - self.agent.n_steps),
                        "train/collection_batch_requested_frames": requested,
                        "train/collection_batch_frames": frames,
                        "train/collection_batch_rounding": max(0, frames - requested),
                    })
                update_environment_steps, update_physics_steps, update_agent_steps = decisions, physics, samples
                if self.distributed:
                    diagnostics = self.distributed.gather({
                        **{key: value for key, value in self.performance_metrics().items()
                           if not key.startswith("perf/ranks/")},
                        "perf/local_environment_steps": self._environment_steps,
                        "perf/local_agent_steps": self._agent_steps})
                    self.rank_metrics = {f"perf/ranks/{rank}/{name.removeprefix('perf/')}": value
                                         for rank, record in enumerate(diagnostics) for name, value in record.items()}
                    updated.update(self.rank_metrics)
                for hook in self.hooks:
                    self.call_hook(hook, "on_update", updated)
                self._batch_ll_since_update.clear()
                collection_started = time.perf_counter()
                collection_service_seconds = sum(self.service_seconds.values())
            return updated

        def checkpoint_boundary():
            self.checkpoint_ready = True
            self._cache_distributed_checkpoint()
            for hook in self.hooks:
                self.call_hook(hook, "on_checkpoint_boundary")
            if self.distributed:
                self.distributed.broadcast(True)  # Rank-zero checkpoint writes have finished.

        def optimize(data):
            self._set_progress()
            def sync_update():
                if self.measure_stages and torch.device(self.agent.device).type == "cuda":
                    self.measure_stage("cuda_synchronization", synchronize_device, self.agent.device)
                else:
                    synchronize_device(self.agent.device)
            sync_update()
            update_started = time.perf_counter()
            update = self.agent.update_rollouts if process else self.agent.update
            updated = (self.measure_stage("update", update, data, device=self.agent.device)
                       if self.measure_stages else update(data))
            # The trainer owns cadence, including final rollouts smaller than
            # the legacy PPO minimum used by direct update_rollouts callers.
            if not updated and getattr(self.agent, "_pending_batches", []):
                updated = (self.measure_stage("update", self.agent.flush_pending_update, device=self.agent.device)
                           if self.measure_stages else self.agent.flush_pending_update())
            sync_update()
            self._record_boundary("update", update_started)
            if updated and (process or self.collection_device != self.agent.device):
                # Synchronous workers are idle here. Publish the new actor before
                # any next() call; native version tags verify worker application.
                sync_started = time.perf_counter()
                # The TensorDict form works for both direct policy copies and
                # process collectors in TorchRL 0.14 (the direct module form
                # is not converted to weights by its fallback updater).
                collector.update_policy_weights_(TensorDict.from_module(self.agent.collection_policy).data)
                self._record_boundary("weight_sync", sync_started)
            return report_update(updated, update_started)

        stage_resources = ExitStack()
        try:
            if self.measure_mpc and not process:
                self._instrument_mpc(stage_resources)
            if self.measure_hybrid and not process:
                self._instrument_hybrid(stage_resources)
            self._instrument_stages(stage_resources)
            require_source = getattr(self.agent, "_require_lora_source", None)
            if require_source:
                require_source()
            if not self.collection_budget_reached() and not self._diagnostic_stop_reached():
                # Serial interrupts at an exact decision boundary. Processes
                # consume whole synchronous batches and report their overshoot.
                # Neither path introduces artificial trajectory truncations.
                if self._resume_state is not None:
                    self.env.set_seed(self._resume_state["recovery_seed"])
                def create_collector():
                    nonlocal central_env, central_threads
                    if self.centralized_collection:
                        from training.process_collection import reset_inference_profile, inference_profile
                        central_threads = torch.get_num_threads()
                        # Shared buffers avoid per-step tensor serialization.
                        # Metadata probes reuse factories that seed their process;
                        # preserve the parent's policy RNG while they run.
                        with preserve_random_state():
                            central_env = ParallelEnv(
                                self.parallel_envs, [partial(factory) for factory in self._process_factories()],
                                use_buffers=True, mp_start_method="spawn", serial_for_single=False,
                                num_threads=central_threads,
                                num_sub_threads=self.scenario["experiment"].get("torch_threads", 1))

                        def receive_reports(batch):
                            if self.measure_stages:
                                self._merge_profile(self.inference_profile[self._timing_phase], inference_profile())
                            packets = central_env.end_collection()
                            batch["worker_profile"] = torch.stack([
                                NonTensorData(packet, batch_size=batch.batch_size[1:])
                                for packet in packets], dim=0)

                        def begin_batch():
                            reset_inference_profile()
                            central_env.begin_collection()

                        return Collector(
                            TransformedEnv(central_env), self.agent.collection_policy,
                            backend="direct", frames_per_batch=self.agent.frames_per_batch,
                            total_frames=-1, policy_device=self.collection_device,
                            env_device="cpu", storing_device="cpu",
                            no_cuda_sync=not self.measure_cuda_sync,
                            reset_at_each_iter=False, set_truncated=False, use_buffers=False,
                            auto_register_policy_transforms=False, track_policy_version=True,
                            pre_collect_hook=begin_batch, post_collect_hook=receive_reports)
                    if process:
                        from training.process_collection import (
                            pre_collect_profile, post_collect_profile, instrument_policy_inference)
                        if self.measure_stages:
                            instrument_policy_inference(self.agent.collection_policy, stage_resources,
                                                        cuda_sync=self.measure_cuda_sync)
                        startup_options = {}
                        if self.measure_collector_startup:
                            from training.process_collection import (
                                StartupProfileCollector, StartupProfileWeightSync, begin_worker_startup)
                            scheme = StartupProfileWeightSync()
                            startup_options = dict(collector_class=StartupProfileCollector,
                                                   init_fn=begin_worker_startup,
                                                   weight_sync_schemes={"policy": scheme})
                        result = Collector(
                            self._process_factories(), self.agent.collection_policy,
                            backend="process", num_collectors=self.parallel_envs, sync=True,
                            frames_per_batch=self.agent.frames_per_batch, total_frames=-1,
                            policy_device=self.collection_device, env_device="cpu", storing_device="cpu",
                            no_cuda_sync=not self.measure_cuda_sync,
                            reset_at_each_iter=False, set_truncated=False, use_buffers=False,
                            auto_register_policy_transforms=False, track_policy_version=True,
                            pre_collect_hook=pre_collect_profile, post_collect_hook=post_collect_profile,
                            backend_options={"cat_results": "stack", "num_sub_threads": self.scenario["experiment"].get("torch_threads", 1),
                                             **startup_options})
                        if self.measure_collector_startup:
                            ready = time.perf_counter()
                            self.collector_startup.update({
                                "worker_spawning_seconds": scheme.startup["worker_spawning_seconds"],
                                "spawned_workers": scheme.startup["spawned_workers"],
                                "initial_weight_dispatch_seconds": scheme.startup["initial_weight_dispatch_seconds"],
                                "readiness_wait_seconds": ready - scheme.startup["weight_dispatch_finished"],
                                "initialized_workers": self.parallel_envs,
                                "environment_slots": self.total_envs,
                            })
                        return result
                    return Collector(
                        self.env, self.agent.collection_policy, backend="direct",
                        frames_per_batch=self.agent.frames_per_batch, total_frames=-1,
                        policy_device=self.collection_device, env_device="cpu", storing_device="cpu",
                        no_cuda_sync=not self.measure_cuda_sync,
                        reset_at_each_iter=False, set_truncated=False, use_buffers=True,
                        auto_register_policy_transforms=False,
                        # Buffered interruption pads unused rows with traj_ids=-1.
                        postproc=lambda batch: batch[batch["collector", "traj_ids"] >= 0],
                        interruptor=_CollectionBoundary(self))
                startup_started = time.perf_counter()
                try:
                    collector = (self.measure_stage("collector_initialize", create_collector)
                                 if self.measure_stages else create_collector())
                except Exception:
                    if self.measure_collector_startup:
                        logging.getLogger("torchrl").exception("Collector initialization failed after %.3fs",
                                                             time.perf_counter() - startup_started)
                    raise
                if self.measure_collector_startup:
                    self.collector_startup["collector_initialize_seconds"] = time.perf_counter() - startup_started
                    self.collector_startup["collection_ready"] = True
                    logging.getLogger("torchrl").info("Collector ready: %s workers, %s environment slots, %.3fs",
                                                    self.parallel_envs, self.total_envs,
                                                    self.collector_startup["collector_initialize_seconds"])
                if self.centralized_collection and self.measure_stages:
                    from training.process_collection import instrument_policy_inference
                    instrument_policy_inference(collector.policy, stage_resources,
                                                cuda_sync=self.measure_cuda_sync)
                if not process and self.measure_stages and self.collection_device != self.agent.device:
                    # Instrument the copy only after TorchRL creates it; wrapping
                    # the source's forward would survive deepcopy with a bound
                    # reference to the learner on the wrong device.
                    original_forward = collector.policy.forward
                    collector.policy.forward = lambda *args, **kwargs: self.measure_stage(
                        "policy_inference", original_forward, *args, device=self.collection_device, **kwargs)
                    stage_resources.callback(setattr, collector.policy, "forward", original_forward)
                self._record_boundary("worker_startup" if process else "collector_startup", startup_started)
                self._set_timing_phase("warmup" if self.profiling_warmup_updates else "steady")
                if self._timing_phase == "steady":
                    self._steady_started, self._steady_baseline = time.perf_counter(), self._rate_counters()
                if self._resume_state is not None:
                    from agents.common.checkpoints import restore_rng
                    restore_rng(self._resume_state["rng"])
                elif self._collection_rng is not None:
                    from agents.common.checkpoints import restore_rng
                    restore_rng(self._collection_rng)
                self._collection_rng = None
                iterator = iter(collector)
                while True:
                    try:
                        batch_ll_start = self._rate_counters()[0]
                        batch_started = time.perf_counter()
                        if self.measure_collector_startup and not self._collection_batches:
                            self.collector_startup["first_collection_begin_seconds"] = batch_started - startup_started
                            logging.getLogger("torchrl").info("First collection begins")
                        with CudaCollectionProfile((not process or self.centralized_collection)
                                                   and self.measure_stages and self.measure_cuda_sync
                                                   and self.collection_device.type == "cuda") as copy_profile:
                            data = (self.measure_stage("collector", next, iterator)
                                    if self.measure_stages else next(iterator))
                        if copy_profile.enabled:
                            self.cuda_copy_seconds += copy_profile.device_to_cpu_seconds
                            self.cuda_copy_calls += copy_profile.device_to_cpu_calls
                            self.cuda_upload_seconds += copy_profile.cpu_to_device_seconds
                            self.cuda_upload_calls += copy_profile.cpu_to_device_calls
                        self._record_boundary("collection", batch_started)
                    except StopIteration:
                        break
                    self.checkpoint_ready = False
                    self._collection_batches += 1
                    self._last_collection_batch_frames = data.numel()
                    updated = False
                    metrics = {}
                    aggregation_started = time.perf_counter()
                    # Fixed-only continuation counts toward the physical budget,
                    # but follows the learner endpoint and needs no GAE rows.
                    if process:
                        with self.measure_boundary("batch_reporting"):
                            self._receive_process_batch(data)
                        # Own the retained tensors before the next collector
                        # batch; per-environment slices can then safely be views.
                        with self.measure_boundary("retained_batch_clone"):
                            owned = self.agent.select_rollout(data, retain_episode=True).clone()
                        if self.measure_stages:
                            self.record_payload("retained", owned)
                        with self.measure_boundary("stream_extraction"):
                            for worker, local, fragment in self._process_streams(owned):
                                environment = worker * self.envs_per_worker + local
                                pending.setdefault(environment, []).append(fragment)
                        if self.measure_stages:
                            self.record_workload("fragment_count", self.total_envs)
                    else:
                        data = self.agent.select_rollout(data)
                        data = data[data["agents", "active"].any(dim=(-2, -1))]
                        if data.batch_size.numel():
                            pending.append(data)
                            if self.measure_stages:
                                self.record_payload("retained", data)
                                self.record_workload("fragment_count")
                    self._record_boundary("aggregation", aggregation_started)
                    self._synchronize_progress()
                    if getattr(self.agent, "hierarchical", None):
                        self._last_batch_ll_decisions = self._rate_counters()[0] - batch_ll_start
                        self._batch_ll_since_update.append(self._last_batch_ll_decisions)
                    ready = ((self._global_pending_steps if self.distributed else self._pending_learning_steps)
                             >= self.agent.n_steps or self.collection_budget_reached())
                    if ready and (pending or self.distributed):
                        prepare_started = time.perf_counter()
                        with self.measure_boundary("trajectory_reconstruction"):
                            rollouts = (self._process_rollouts(pending, profile=self if self.measure_stages else None)
                                        if process else torch.cat(pending, dim=0))
                        if self.measure_stages and not process:
                            self.record_workload("trajectory_count")
                            self.record_workload("trajectory_rows", len(rollouts))
                        self._record_boundary("aggregation", prepare_started)
                        metrics = optimize(rollouts)
                        pending, self._pending_learning_steps = ({} if process else []), 0
                        updated = bool(metrics)
                    with self.measure_boundary("episode_dispatch_nonservice", exclude_services=True):
                        self._dispatch_episodes(metrics)
                    if updated:
                        checkpoint_boundary()
                        if (self._timing_phase == "warmup"
                                and self._updates - self._initial_updates >= self.profiling_warmup_updates):
                            self._set_timing_phase("steady")
                            self._steady_started, self._steady_baseline = time.perf_counter(), self._rate_counters()
                    self._synchronize_progress()
                    if (self.collection_budget_reached() or self._should_stop()
                            or (updated and self._diagnostic_stop_reached())):
                        break
                if not self._should_stop() and pending:
                    prepare_started = time.perf_counter()
                    with self.measure_boundary("trajectory_reconstruction"):
                        rollouts = (self._process_rollouts(pending, profile=self if self.measure_stages else None)
                                    if process else torch.cat(pending, dim=0))
                    if self.measure_stages and not process:
                        self.record_workload("trajectory_count")
                        self.record_workload("trajectory_rows", len(rollouts))
                    self._record_boundary("aggregation", prepare_started)
                    metrics = optimize(rollouts)
                    pending, self._pending_learning_steps = ({} if process else []), 0
                    if metrics:
                        checkpoint_boundary()
            self._steady_finished = time.perf_counter()
            if finalize:
                for hook in self.hooks:
                    self.call_hook(hook, "on_training_end")
            if self.distributed:
                self.distributed.broadcast(True)
        finally:
            stage_resources.close()
            shutdown_started = time.perf_counter()
            try:
                if collector is not None:
                    collector.shutdown()
                    if self.measure_collector_startup:
                        self.collector_startup["shutdown_returned"] = True
                        self.collector_startup["shutdown_seconds"] = time.perf_counter() - shutdown_started
            finally:
                try:
                    if central_env is not None and not central_env.is_closed:
                        central_env.close()
                finally:
                    try:
                        if process or collector is None:
                            self.env.close()
                    finally:
                        # ParallelEnv.close adjusts the parent's thread pool.
                        if central_threads is not None:
                            torch.set_num_threads(central_threads)
            self._record_boundary("shutdown", shutdown_started)
            self._run_finished = time.perf_counter()
            self._finish_process_phase()
            if self.measure_stages:
                self._sample_peak_rss()
