"""Budget, trigger and sampling contracts of the shared native pipeline."""
import csv
import json
import math
from types import SimpleNamespace

import pytest
import torch
from torchrl.data import LazyTensorStorage, SamplerWithoutReplacement, TensorDictReplayBuffer
from tensordict import NonTensorData, TensorDict

from test_torchrl_ppo import Capture, trainer, agent, rollout
from training.hooks import CSVHook, CheckpointHook, EvaluationCheckpointHook, WandbHook
from loggers.csv_logger import CSVLogger


@pytest.mark.parametrize("available,count,requested", [
    (False, 0, "cuda"), (False, 0, "cuda:0"), (False, 0, "cuda:1"),
    (True, 1, "cuda:1"), (True, 2, "cuda:2"),
])
def test_explicit_cuda_requests_never_fall_back(monkeypatch, available, count, requested):
    from utils.torch_io import resolve_device, resolve_collection_device
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: count)
    for resolve in (lambda: resolve_device([requested]),
                    lambda: resolve_collection_device(requested, "cpu", 2, 2, "centralized")):
        with pytest.raises(ValueError, match="visible CUDA device"):
            resolve()
    assert resolve_device(["cpu"]) == torch.device("cpu")
    if not available:
        monkeypatch.delenv("F110_DEVICE", raising=False)
        assert resolve_device() == torch.device("cpu")


def test_explicit_cuda_indices_and_default_current_device(monkeypatch):
    from utils.torch_io import resolve_device
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    assert resolve_device(["cuda:0"]) == torch.device("cuda:0")
    assert resolve_device(["cuda:1"]) == torch.device("cuda:1")
    assert resolve_device(["cuda"]) == torch.device("cuda")


def test_cuda_metrics_report_both_roles_and_the_actual_current_device(monkeypatch):
    training, _ = trainer(Capture(False))
    training.agent.device = torch.device("cuda")
    training.collection_device = torch.device("cuda:0")
    training._run_started = 1.
    training._rate_baseline = training._rate_counters()
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda device: SimpleNamespace(name=f"gpu{device.index}", uuid=f"uuid{device.index}"))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: f"gpu{device.index}")
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 100 + device.index)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda device: 200 + device.index)
    try:
        metrics = training.performance_metrics()
        assert metrics["perf/cuda_device_index"] == 1
        assert metrics["perf/cuda_devices/1/roles"] == ["learner"]
        assert metrics["perf/cuda_devices/0/roles"] == ["inference"]
        assert metrics["perf/cuda_devices/1/parent_peak_allocated_bytes"] == 101
        assert metrics["perf/cuda_devices/0/parent_peak_reserved_bytes"] == 200
    finally:
        training.task.close()


def test_startup_diagnostics_with_two_workers_and_eight_slots(monkeypatch):
    """Two real synchronous rounds verify initial and updated actor weights."""
    import multiprocessing
    from core.configuration import PROJECT_ROOT
    from core.scenario import load_and_expand_scenario
    from core.task_builder import create_race_task
    from training.algorithms import create_learner, learner_params
    from training.on_policy import OnPolicyTrainer

    scenario = load_and_expand_scenario(PROJECT_ROOT / "scenarios/ppo_lap_completion_pretrain.yaml",
                                       overrides=["experiment.measure_collector_startup=true",
                                                  "execution.params.device=cpu",
                                                  "algorithm.params.n_steps=32",
                                                  "++algorithm.params.frames_per_batch=32",
                                                  "algorithm.params.n_epochs=1",
                                                  "algorithm.params.batch_size=32"])
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    task = create_race_task(scenario, scenario_dir=PROJECT_ROOT / "scenarios")
    policy = create_learner("ppo", task.spec, learner_params(scenario, task.spec, "ppo"))
    capture = Capture(False)
    training = OnPolicyTrainer(task, policy, hooks=[capture], parallel_envs=2, envs_per_worker=8,
                               scenario=scenario, collection_device="cpu")
    receive = training._receive_process_batch
    versions = []
    def check_batch(data):
        assert tuple(data.batch_size) == (2, 8, 2)
        assert set(data["environment_id"].unique().tolist()) == set(range(16))
        current = data.clone()
        current["observation"] = current["agents", "observation"].squeeze(-2)
        with torch.no_grad():
            log_prob = policy.probabilistic_actor.get_dist(current).log_prob(current["raw_action"])
        torch.testing.assert_close(log_prob, current["raw_log_prob"], atol=2e-5, rtol=2e-5)
        versions.append(data["next", "policy_version"].unique().tolist())
        receive(data)
    monkeypatch.setattr(training, "_receive_process_batch", check_batch)
    initial = {key: value.clone() for key, value in policy.actor.state_dict().items()}
    try:
        training.train(total_steps=64)
        assert versions == [[0], [1]]
        assert len(capture.updates) == 2
        assert all(update["train/optimizer_steps"] == 1 for update in capture.updates)
        assert any(not torch.equal(initial[key], value) for key, value in policy.actor.state_dict().items())
        metrics = training.performance_metrics()
        assert metrics["perf/startup/spawned_workers"] == metrics["perf/startup/initialized_workers"] == 2
        assert metrics["perf/startup/environment_slots"] == 16
        assert metrics["perf/startup/collection_ready"]
        assert metrics["perf/startup/shutdown_returned"]
        assert metrics["perf/startup/last_collected_policy_version"] == 1
        assert metrics["perf/startup/workers_with_verified_policy_version"] == 2
        assert metrics["perf/startup/first_collection_begin_seconds"] >= metrics["perf/startup/collector_initialize_seconds"]
        for worker in range(2):
            prefix = f"perf/workers/{worker}/startup/"
            assert metrics[prefix + "initial_weight_receive_started_seconds"] >= metrics[prefix + "environment_ready_seconds"]
            assert metrics[prefix + "policy_ready_seconds"] >= metrics[prefix + "initial_weight_receive_started_seconds"]
        pids = {metrics[f"perf/workers/{worker}/pid"] for worker in range(2)}
        assert len(pids) == 2
        assert not pids.intersection(child.pid for child in multiprocessing.active_children())
        print({key: value for key, value in metrics.items()
               if key.startswith("perf/startup/") or key.endswith("peak_rss_bytes")})
    finally:
        task.close()
        torch.set_num_threads(threads)


@pytest.mark.parametrize("lap_completion", [False, True])
def test_console_reports_every_completed_episode_with_lap_fields(lap_completion):
    from training.hooks import ConsoleHook

    messages = []
    hook = ConsoleHook(SimpleNamespace(print_info=messages.append),
                       summary_every=25, lap_completion=lap_completion)
    for episode in (0, 1, 7, 25):
        hook.on_episode_end(episode, -2.5, {"outcome": "timeout"}, {
            "agent_rewards": {"car_0": -1, "car_1": -1.5},
            "agent_outcomes": {"car_0": "timeout", "car_1": "finished"},
            "race_record": {"mean_learner_laps": 0.5},
            "lap_time_s": 12.345,
        })
    episodes = [message for message in messages if message.startswith("ep ")]
    assert episodes == [
        f"ep {episode:>6}  reward=-2.50  mean=-2.50  "
        "laps=0.5  lap_time=12.35s  outcome=car_0:timeout car_1:finished"
        for episode in (0, 1, 7, 25)
    ]


@pytest.mark.parametrize("algorithm", ["ppo"])
@pytest.mark.parametrize("learner_device,collection_device,workers,envs_per_worker,collection_backend", [
    (*case, "process") for case in [
        ("cpu", None, 1, 1), ("cpu", None, 2, 1), ("cpu", None, 2, 2),
        ("cpu", None, 2, 4),
        ("cpu", None, 1, 2), ("cuda", "cpu", 2, 2),
        ("cuda", "cpu", 2, 1), ("cuda", "cuda", 2, 1), ("cuda", "cpu", 1, 1),
    ]
] + [
    ("cpu", "cpu", 1, 1, "centralized"),
    ("cpu", "cpu", 2, 1, "centralized"),
    ("cpu", "cpu", 2, 2, "centralized"),
    ("cpu", "cpu", 2, 4, "centralized"),
    ("cuda", "cpu", 2, 2, "centralized"),
    ("cuda", "cuda", 2, 2, "centralized"),
    ("cuda", "cuda", 2, 4, "centralized"),
    ("cuda:0", "cuda:0", 2, 2, "centralized"),
    ("cuda:0", "cuda:1", 2, 2, "centralized"),
    ("cpu", "cuda:0", 2, 2, "centralized"),
])
def test_collection_devices_sync_batches_and_checkpoint_loading(
        algorithm, learner_device, collection_device, workers, envs_per_worker, collection_backend,
        tmp_path, monkeypatch):
    for value in (learner_device, collection_device):
        if value is not None and value.startswith("cuda"):
            device = torch.device(value)
            if not torch.cuda.is_available() or (device.index or 0) >= torch.cuda.device_count():
                pytest.skip(f"Requested CUDA hardware unavailable: {value}")
    from core.configuration import PROJECT_ROOT
    from core.scenario import load_and_expand_scenario
    from core.task_builder import create_race_task
    from training.algorithms import create_learner, learner_params
    from training.on_policy import OnPolicyTrainer

    scenario_name = ("mappo_2v2_completion_scratch.yaml" if algorithm == "mappo" and envs_per_worker > 1
                     else f"{algorithm}_serial_profile.yaml")
    scenario = load_and_expand_scenario(
        PROJECT_ROOT / "scenarios" / scenario_name, overrides=[
            f"experiment.parallel_envs={workers}", "environment.max_steps=12",
            f"experiment.envs_per_worker={envs_per_worker}",
            "algorithm.params.n_steps=16", f"++algorithm.params.frames_per_batch={7 if envs_per_worker > 1 else 8}",
            "algorithm.params.n_epochs=1", "algorithm.params.batch_size=8",
            f"execution.params.device={learner_device}",
        ])
    if envs_per_worker > 1:
        scenario["environment"]["max_steps"] = 3
    process = workers * envs_per_worker > 1 or collection_backend == "centralized"
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    task = create_race_task(scenario, scenario_dir=PROJECT_ROOT / "scenarios")
    params = learner_params(scenario, task.spec, algorithm)
    policy = create_learner(algorithm, task.spec, params)
    initial = {key: value.clone() for key, value in policy.actor.state_dict().items()}
    capture = Capture(envs_per_worker > 1)
    training = OnPolicyTrainer(task, policy, hooks=[capture], parallel_envs=workers,
                               envs_per_worker=envs_per_worker,
                               scenario=scenario, collection_device=collection_device,
                               collection_backend=collection_backend,
                               measure_stages=(collection_backend == "centralized" or
                                               (workers, envs_per_worker) == (2, 2)))
    learner_placement = next(policy.actor.parameters()).device
    inference_devices = []
    inference_policy_refs = []
    inference_handles = []
    if collection_backend == "centralized":
        import weakref
        import training.on_policy as pipeline
        from utils.torch_io import resolve_device
        expected_inference = resolve_device([collection_device])
        if expected_inference.type == "cuda" and expected_inference.index is None:
            expected_inference = torch.device("cuda", torch.cuda.current_device())
        factory = pipeline.Collector
        def checked_collector(*args, **kwargs):
            collector = factory(*args, **kwargs)
            assert collector.env_device == collector.storing_device == torch.device("cpu")
            assert {p.device for p in collector.policy.parameters()} == {expected_inference}
            inference_policy_refs.append(weakref.ref(collector.policy))
            def check_inference(module, args):
                device = args[0]["agents", "observation"].device
                assert device == expected_inference
                inference_devices.append(device)
            inference_handles.append(collector.policy.register_forward_pre_hook(check_inference))
            return collector
        monkeypatch.setattr(pipeline, "Collector", checked_collector)
    update = policy.update_rollouts if process else policy.update
    seen_batches = []
    physical_batches = []
    collector_batches = []
    collector_storages = set()
    reference_pending = {}
    receive = training._receive_process_batch

    def check_process_batch(data):
        time_steps = math.ceil(policy.frames_per_batch / (workers * envs_per_worker))
        expected = ((workers, envs_per_worker, time_steps) if envs_per_worker > 1
                    else (workers, time_steps))
        assert tuple(data.batch_size) == expected
        physical_batches.append(data.numel())
        collector_batches.append(data)  # Keep compared storages alive to prevent allocator reuse.
        collector_storages.update(value.untyped_storage().data_ptr() for value in data.values(True, True)
                                  if isinstance(value, torch.Tensor))
        receive(data)
        # Capture full streams before pruning. Their identities and values must
        # reconstruct exactly the same races as the smaller retained payload.
        for worker in range(workers):
            for local in range(envs_per_worker):
                stream = data[worker, local] if envs_per_worker > 1 else data[worker]
                reference_pending.setdefault(worker * envs_per_worker + local, []).append(stream.clone())

    monkeypatch.setattr(training, "_receive_process_batch", check_process_batch)

    def check_then_update(data):
        fragments = data if isinstance(data, list) else [data]
        references = training._process_rollouts(reference_pending) if process else fragments
        reference_pending.clear()
        assert len(references) == len(fragments)
        for fragment, reference in zip(fragments, references):
            if process:
                assert fragment.ndim == 1
                assert reference["environment_id"].unique().numel() == 1
                assert fragment["environment_episode"].unique().numel() == 1
                assert reference["collector", "traj_ids"].unique().numel() == 1
                decisions = reference["decision_steps"].squeeze(-1)
                assert (decisions[1:] == decisions[:-1] + 1).all()
                assert not reference[:-1]["next", "done"].any()
                assert fragment["agents", "active"].any(dim=(-2, -1)).all()
                expected = policy.select_rollout(reference, retain_episode=True)
                assert set(fragment.keys(True, True)) == set(expected.keys(True, True))
                for key in expected.keys(True, True):
                    torch.testing.assert_close(fragment[key], expected[key], rtol=0, atol=0)
                assert "physical" not in fragment and "collector" not in fragment
                for key, value in fragment.items(True, True):
                    if isinstance(value, torch.Tensor):
                        assert value.untyped_storage().data_ptr() not in collector_storages, key
            assert all(value.device.type == "cpu" for value in fragment.values(True, True)
                       if isinstance(value, torch.Tensor))
            current = fragment.to(policy.device).clone()
            if algorithm == "ppo":
                raw_key, log_key = "raw_action", "raw_log_prob"
            else:
                raw_key, log_key = ("agents", "raw_action"), ("agents", "raw_log_prob")
            with torch.no_grad():
                log_prob = policy.probabilistic_actor.get_dist(current).log_prob(current[raw_key])
            torch.testing.assert_close(log_prob, current[log_key], atol=2e-5, rtol=2e-5)
            seen_batches.append(fragment)
        return update(data)

    monkeypatch.setattr(policy, "update_rollouts" if process else "update", check_then_update)
    gae_devices = []
    handle = policy.gae.register_forward_pre_hook(
        lambda module, args: gae_devices.append(args[0]["next", "observation"].device
                                               if algorithm == "ppo" else args[0]["state"].device))
    try:
        training.train(total_steps=23 if envs_per_worker > 1 else 24)
        assert torch.get_num_threads() == 1
        assert seen_batches and len(capture.updates) >= 2
        assert set(gae_devices) == {learner_placement}
        assert {p.device for p in policy.actor.parameters()} == {learner_placement}
        assert {p.device for p in policy.critic.parameters()} == {learner_placement}
        if collection_backend == "centralized":
            assert inference_devices and set(inference_devices) == {expected_inference}
            if expected_inference != learner_placement:
                import gc
                gc.collect()
                assert all(ref() is None for ref in inference_policy_refs)
        assert any(not torch.equal(initial[key], value) for key, value in policy.actor.state_dict().items())
        if process:
            assert training.collected_steps == sum(physical_batches) == 24
            assert training._agent_steps == sum(int(f["agents", "active"].sum()) for f in seen_batches)
            metrics = training.performance_metrics()
            assert metrics["perf/collection_backend"] == collection_backend
            roles = {}
            for role, device in (("learner", learner_placement), ("inference", training.collection_device)):
                if device.type == "cuda":
                    index = device.index if device.index is not None else torch.cuda.current_device()
                    roles.setdefault(index, []).append(role)
            for index, expected_roles in roles.items():
                prefix = f"perf/cuda_devices/{index}/"
                assert metrics[prefix + "roles"] == expected_roles
                assert metrics[prefix + "uuid"]
                # Worker-policy allocations live in other processes.
                if collection_backend == "centralized" or learner_placement.type == "cuda":
                    assert metrics[prefix + "parent_peak_allocated_bytes"] > 0
            if training.measure_stages:
                batch_size = workers * envs_per_worker if collection_backend == "centralized" else envs_per_worker
                for phase, profile in training.inference_profile.items():
                    if profile.get("calls"):
                        assert metrics[f"perf/inference/{phase}/mean_environment_batch"] == batch_size
                        assert metrics[f"perf/inference/{phase}/mean_agent_batch"] == batch_size * len(task.possible_agents)
                assert sum(p.get("environment_rows", 0) for p in training.inference_profile.values()) == 24
                assert sum(p.get("calls", 0) for p in training.inference_profile.values()) == 24 // batch_size
                workload = training.workload_counts.values()
                assert sum(c.get("fragment_count", 0) for c in workload) == len(physical_batches) * training.total_envs
                assert sum(c.get("reporting_streams", 0) for c in workload) == len(physical_batches) * training.total_envs
                assert sum(c.get("trajectory_count", 0) for c in workload) == len(seen_batches)
                assert sum(c.get("retained_storage_span_bytes", 0) for c in workload) > 0
                for name in ("batch_reporting", "retained_batch_clone", "stream_extraction", "trajectory_reconstruction"):
                    assert sum(c.get(name, 0) for c in training.boundary_calls.values()) > 0
            assert metrics["perf/collection_batches"] == len(physical_batches)
            assert metrics["perf/last_collection_batch_frames"] == physical_batches[-1]
            parent_cpus = metrics["perf/process/cpu_affinity"]
            worker_pids = set()
            for worker in range(workers):
                prefix = f"perf/workers/{worker}/"
                worker_pids.add(metrics[prefix + "pid"])
                if parent_cpus is not None:
                    assert metrics[prefix + "cpu_affinity"] == parent_cpus
                    assert metrics[prefix + "cpu_affinity_within_parent"]
                    assert metrics[prefix + "cpu_affinity_matches_parent"]
                    assert metrics[prefix + "cpu_sockets"] == metrics["perf/process/cpu_sockets"]
                    assert metrics[prefix + "numa_nodes"] == metrics["perf/process/numa_nodes"]
            assert len(worker_pids) == workers and metrics["perf/process/pid"] not in worker_pids
            import multiprocessing
            assert not worker_pids.intersection(child.pid for child in multiprocessing.active_children())
        if envs_per_worker > 1:
            assert training.counter_metrics()["train/budget_step_overshoot"] == 1
            assert len(capture.steps) == training._agent_steps
            assert capture.updates[-1]["train/collection_batch_frames"] == 8
            assert capture.updates[-1]["train/collection_batch_requested_frames"] == 7
            assert capture.updates[-1]["train/collection_batch_rounding"] == 1
            races = [metrics["race_record"] for _, _, _, metrics in capture.episodes]
            assert len(races) == training.reports.completed == 8
            assert len({race["episode_id"] for race in races}) == 8
            assert {race["environment_id"] for race in races} == set(range(workers * envs_per_worker))
            assert all(race["environment_seed"] == 42 + race["environment_id"] for race in races)
            assert all(race["worker_id"] == race["environment_id"] // envs_per_worker for race in races)
        if process or learner_device != str(training.collection_device):
            assert sum(values.get("weight_sync", 0.) for values in training.boundary_seconds.values()) > 0
        checkpoint = tmp_path / "devices.pt"
        policy.save_checkpoint(checkpoint, training_state=training.checkpoint_state())
        for device in {"cpu", learner_device}:
            restored = create_learner(algorithm, task.spec, {**params, "device": device})
            restored.resume_training(checkpoint)
            for key, value in policy.actor.state_dict().items():
                torch.testing.assert_close(restored.actor.state_dict()[key].cpu(), value.cpu(), rtol=0, atol=0)
            assert all(value.device == next(restored.actor.parameters()).device for state in restored.optimizer.state.values()
                       for key, value in state.items() if isinstance(value, torch.Tensor) and key != "step")
    finally:
        handle.remove()
        for inference_handle in inference_handles:
            inference_handle.remove()
        task.close()
        torch.set_num_threads(previous_threads)


@pytest.mark.parametrize("envs_per_worker", [1, 2])
@pytest.mark.parametrize("transport", ["transition", "batch"])
@pytest.mark.parametrize("detail_samples", [None, 0, 2])
def test_process_reporting_keeps_prefix_counters_and_policy_starts(envs_per_worker, transport, detail_samples, monkeypatch):
    training, _ = trainer(Capture(False))
    training.parallel_envs, training.envs_per_worker = 2, envs_per_worker
    training.total_envs = 2 * envs_per_worker
    training.measure_stages = detail_samples is not None
    training.profiling_detail_samples = detail_samples or 0
    training.process_collection = True
    training._updates, training._initial_updates = 2, 0
    training._environment_steps, training._physics_steps, training._agent_steps = 10, 20, 30
    training._pending_learning_steps = 5
    training._worker_policy_starts = {(0, 0): 1}
    phase = training._timing_phase
    monkeypatch.setattr(training, "_receive_worker_profile", lambda *args: None)
    seen = []
    training.hooks = training.reports.transition_hooks = [object()]
    monkeypatch.setattr(training, "call_hook", lambda hook, method, *args: seen.append(
        (method, args, training._environment_steps, training._physics_steps, training._agent_steps,
         training._pending_learning_steps)))
    streams = []
    for environment in range(2 * envs_per_worker):
        rows = []
        for index, (physics, samples) in enumerate(zip([2, 1, 3, 2, 4], [2, 1, 2, 0, 0])):
            events = []
            if environment == 0:
                if index == 0:
                    events = [("on_step", ("first",))]
                elif index in (1, 4):
                    events = [("on_episode_end", (index, 7., {}, {"race_record": {}}))]
                elif index == 2:
                    events = [("on_episode_start", ({"episode": 8},)), ("on_step", ("next",))]
            rows.append(TensorDict({
                "environment_id": torch.tensor([environment]),
                "environment_episode": torch.tensor([int(environment == 0 and index >= 2)]),
                "next": TensorDict({"decision_physics_steps": torch.tensor([physics]),
                                    "agent_steps": torch.tensor([samples]),
                                    "policy_version": torch.tensor([2]),
                                    "race_events": NonTensorData(events)}, []),
            }, []))
        streams.append(torch.stack(rows))
    batch = torch.stack(streams).reshape((2, envs_per_worker, 5) if envs_per_worker > 1 else (2, 5))
    packet = {"collection_seconds": 1.}
    if transport == "batch":
        packet["race_events"] = {environment: [(index, events) for index, events in enumerate(
            stream.get(("next", "race_events")).tolist()) if events]
            for environment, stream in enumerate(streams)}
        batch = batch.exclude(("next", "race_events"))
    batch["worker_profile"] = NonTensorData(packet, batch_size=batch.batch_size)
    # The root version belongs to the observation, not the collected action.
    batch["policy_version"] = torch.full((*batch.batch_size, 1), -1)
    training._receive_process_batch(batch)
    assert seen == [
        ("on_step", ("first",), 11, 22, 32, 7),
        ("on_episode_start", ({"episode": 8},), 13, 26, 35, 10),
        ("on_step", ("next",), 13, 26, 35, 10),
    ]
    episodes = training.reports.pending_episodes
    assert [metrics["train/environment_steps"] for _, _, _, metrics in episodes] == [12, 15]
    assert [metrics["train/physics_steps"] for _, _, _, metrics in episodes] == [23, 32]
    assert [metrics["train/agent_steps"] for _, _, _, metrics in episodes] == [33, 35]
    assert [metrics["race_record"]["policy_version_start"] for _, _, _, metrics in episodes] == [1, 2]
    assert all(metrics["race_record"]["policy_version_end"] == 2 for _, _, _, metrics in episodes)
    assert training.reports.completed == 2 and training.reports.next_episode == 9
    capture = Capture(False)
    training.hooks = [capture]
    monkeypatch.setattr(training, "call_hook", lambda hook, method, *args: getattr(hook, method)(*args))
    training.reports.dispatch({})
    assert [row[0] for row in capture.episodes] == [1, 4]
    assert [row[3]["episode/completion_index"] for row in capture.episodes] == [0, 1]
    assert [row[3]["race_record"]["completion_index"] for row in capture.episodes] == [0, 1]
    assert [row[3]["train/environment_steps"] for row in capture.episodes] == [12, 15]
    assert training._worker_policy_starts == {(environment, 0): 2 for environment in range(1, 2 * envs_per_worker)}
    assert training._environment_steps == 10 + batch.numel()
    assert training._physics_steps == 20 + 12 * 2 * envs_per_worker
    assert training._agent_steps == 30 + 5 * 2 * envs_per_worker
    assert training._pending_learning_steps == 5 + 5 * 2 * envs_per_worker
    if detail_samples is not None:
        counts = training.workload_counts[phase]
        assert counts["reporting_streams"] == 2 * envs_per_worker
        assert counts["report_events"] == 5 and counts["episode_events"] == 3
        assert training.boundary_calls[phase].get("sampled_prefix_counters", 0) == detail_samples
    else:
        assert not training.workload_counts[phase] and not training.boundary_calls[phase]
    batch["next", "policy_version"].fill_(1)
    with pytest.raises(RuntimeError, match="stale policy"):
        training._receive_process_batch(batch)
    batch["next", "policy_version"].fill_(2)
    batch["environment_id"].reshape(-1)[-1] = -1
    training.hooks = training.reports.transition_hooks = []
    with pytest.raises(RuntimeError, match="Unexpected environment ID"):
        training._receive_process_batch(batch)


def test_worker_batch_reports_preserve_reset_order_and_packet_lifetime(monkeypatch):
    from dataclasses import asdict, is_dataclass
    import numpy as np
    from torchrl.envs import step_mdp
    from adapters.native_torchrl import NativeRaceTorchRLEnv
    from test_native_torchrl_env import team_task, zero_policy
    from training import process_collection as collection

    retirements = {1: (("car_0",), False, ("car_0",), ()),
                   3: (("car_1",), False, ("car_1",), ()),
                   5: ((), True, (), ("car_2", "car_3"))}
    envs = [NativeRaceTorchRLEnv(team_task(retirements), reward_mode="team_shared",
                               environment_id=0, batch_reports=buffered) for buffered in (False, True)]
    reporters = []
    for env in envs:
        reports = collection._WorkerReports(
            env, algorithm="mappo", run_id="reports", worker=0, workers=2, episode_offset=0,
            agent_options=dict(reward_mode="team_shared", team_reward_reduction="mean",
                               team_return_mode="joint", critic_mode="shared_team"),
            transitions=True, focal_id="car_0")
        reports.worker_id = 0
        env.on_reset, env.on_physics_step, env.on_decision = reports.reports.reset, reports.reports.physics, reports.decision
        reporters.append(reports)
    monkeypatch.setattr(collection, "_worker_reports", {0: reporters[1]})
    monkeypatch.setattr(collection, "_collection_wall", 0.)
    monkeypatch.setattr(collection, "_collection_cpu", 0.)

    def comparable(rows):
        return [(index, [(method, [asdict(arg) if is_dataclass(arg) else arg for arg in args])
                         for method, args in events]) for index, events in rows]

    packets, expected = [], []
    try:
        assert "race_events" in envs[0].observation_spec and "race_events" not in envs[1].observation_spec
        current = [env.reset(seed=17) for env in envs]
        for frames in (4, 1, 4, 1, 2):
            collection.pre_collect_profile()
            legacy = []
            for index in range(frames):
                for slot, env in enumerate(envs):
                    transition = env.step(zero_policy(current[slot]))
                    if slot == 0 and transition["next", "race_events"]:
                        legacy.append((index, transition["next", "race_events"]))
                    current[slot] = env.reset() if env.snapshot.episode_done else step_mdp(transition)
            batch = TensorDict({}, [frames])
            collection.post_collect_profile(batch)
            packet = batch[0]["worker_profile"]
            np.testing.assert_equal(comparable(legacy), comparable(packet["race_events"][0]))
            expected.append(comparable(legacy))
            packets.append(packet)
        # Later collection and resets must leave earlier attached events intact.
        for packet, rows in zip(packets, expected):
            np.testing.assert_equal(comparable(packet["race_events"][0]), rows)
        assert packets[-1]["process"]["environment_steps"] == 12
        assert packets[-1]["process"]["completed_episodes"] == 2
        assert reporters[0].trainer._agent_steps == reporters[1].trainer._agent_steps
        for packet in packets:
            for _, events in packet["race_events"][0]:
                for method, args in events:
                    if method == "on_episode_end":
                        assert "episode/completion_index" not in args[3]
    finally:
        for env in envs:
            env.close()


@pytest.mark.parametrize("budget", [1, 3, 4, 6, 7, 9])
@pytest.mark.parametrize("frames_per_batch", [1, 2, 16])
def test_exact_decision_budgets_include_no_collector_padding(budget, frames_per_batch, monkeypatch):
    hook = Capture(True)
    training, controller = trainer(hook, frames_per_batch=frames_per_batch)
    batches = []
    update = training.agent.update
    select = training.agent.select_rollout
    collected_rows = []

    def check_collected(data, **kwargs):
        if "collector" in data:
            assert (data["collector", "traj_ids"] >= 0).all()
            collected_rows.append(data.numel())
        return select(data, **kwargs)

    def capture(data):
        batches.append(data.clone())
        return update(data)

    monkeypatch.setattr(training.agent, "update", capture)
    monkeypatch.setattr(training.agent, "select_rollout", check_collected)
    training.train(total_steps=budget)
    assert training.collected_steps == controller.calls == len(hook.steps) == budget
    assert training._physics_steps == training._agent_steps == budget
    assert sum(batch.numel() for batch in batches) == budget
    assert sum(collected_rows) == budget
    assert all("collector" not in batch for batch in batches)
    assert [row["train/rollout_steps"] for row in hook.updates] == (
        [4] * (budget // 4) + ([budget % 4] if budget % 4 else []))
    assert len(hook.episodes) == budget // 3
    assert controller.resets == budget // 3 + 1
    assert len(hook.starts) == math.ceil(budget / 3)
    assert sum(row["train/update_environment_steps"] for row in hook.updates) == budget
    assert sum(row["train/update_agent_samples"] for row in hook.updates) == budget
    assert hook.updates[-1]["train/completed_episodes"] == budget // 3
    assert hook.updates[-1]["train/optimizer_steps_total"] == sum(
        row["train/optimizer_steps"] for row in hook.updates)
    data = torch.cat(batches)
    assert data["next", "observation"].flatten().tolist() == [i % 3 + 1 for i in range(budget)]


@pytest.mark.parametrize("measure_services", [False, True])
def test_csv_wandb_evaluation_and_checkpoint_triggers_share_exact_counters(tmp_path, measure_services):
    hook = Capture(False)
    training, _ = trainer(hook)
    training.measure_services = measure_services
    messages = []
    logger = SimpleNamespace(log_metrics=messages.append, should_log=lambda group: True)
    evaluation_calls = []

    def evaluate():
        evaluation_calls.append(training.collected_steps)
        return dict(completion_rate=0., collision_rate=0., mean_net_progress=float(len(evaluation_calls)))

    evaluator = SimpleNamespace(evaluate=evaluate)
    training.hooks += [
        CSVHook(CSVLogger(str(tmp_path))), WandbHook(logger),
        CheckpointHook(training.agent, str(tmp_path), save_every_steps=4),
        EvaluationCheckpointHook(training.agent, str(tmp_path), evaluator, evaluate_every=1,
                                 evaluate_every_steps=4),
    ]
    training.train(total_steps=9)
    assert evaluation_calls == [4, 8]
    with (tmp_path / "update_metrics.csv").open() as stream:
        assert [int(row["train/environment_steps"]) for row in csv.DictReader(stream)] == [4, 8, 9]
    with (tmp_path / "episode_metrics.csv").open() as stream:
        assert [int(row["environment_steps"]) for row in csv.DictReader(stream)] == [3, 6, 9]
    assert [row["train/environment_steps"] for row in messages if "train/environment_steps" in row] == [4, 8, 9, 9]
    assert [row["episode/environment_steps"] for row in messages if "episode/environment_steps" in row] == [3, 6, 9]
    assert (tmp_path / "latest.pt").exists()
    assert (tmp_path / "best.pt").exists()
    final = torch.load(tmp_path / "final.pt", weights_only=True)
    assert final["metadata"]["progress"]["environment_steps"] == 9
    assert final["metadata"]["progress"]["updates"] == 3
    assert final["training"] is None
    latest = torch.load(tmp_path / "latest.pt", weights_only=True)
    assert latest["training"]["progress"]["environment_steps"] == 9
    history = [json.loads(line) for line in (tmp_path / "evaluation_history.jsonl").read_text().splitlines()]
    assert [row["environment_steps"] for row in history] == [4, 8]
    assert history[-1]["is_best"]
    summary = json.loads((tmp_path / "run_summary.json").read_text())
    assert summary["environment_steps"] == summary["physics_steps"] == summary["agent_steps"] == 9
    assert summary["completed_episodes"] == 3 and summary["updates"] == 3
    service_metrics = training.service_metrics()
    if measure_services:
        assert set(service_metrics) == {"perf/logging_seconds", "perf/evaluation_seconds", "perf/checkpoint_seconds"}
        assert all(value > 0 for value in service_metrics.values())
        assert all(key in hook.updates[-1] for key in service_metrics)
    else:
        assert service_metrics == {} and not any(training.service_seconds.values())


def test_service_timers_exclude_nested_work_and_record_failures(monkeypatch):
    training, _ = trainer(Capture(False))
    training.measure_services = True
    ticks = iter([0., 1., 3., 5., 6., 9.])
    monkeypatch.setattr("training.on_policy.time.perf_counter", lambda: next(ticks))
    training.measure_service("logging", lambda: training.measure_service("evaluation", lambda: None))
    assert training.service_seconds == dict(logging=3., evaluation=2., checkpoint=0.)
    def fail():
        raise OSError("interrupted save")
    with pytest.raises(OSError, match="interrupted save"):
        training.measure_service("checkpoint", fail)
    assert training.service_seconds["checkpoint"] == 3.


def test_stage_timers_are_exclusive_and_optional(monkeypatch):
    training, _ = trainer(Capture(False))
    monkeypatch.setattr("training.on_policy.time.perf_counter", lambda: pytest.fail("disabled timer read the clock"))
    assert training.measure_stage("physics", lambda: 7) == 7
    assert training._stage_total() == 0
    training.measure_stages = True
    training._timing_phase = "warmup"
    ticks = iter([0., 1., 3., 5.])
    monkeypatch.setattr("training.on_policy.time.perf_counter", lambda: next(ticks))
    training.measure_stage("physics", lambda: training.measure_stage("lidar", lambda: None))
    assert training.stage_seconds["warmup"] == dict(physics=3., lidar=2.)
    assert training.stage_calls["warmup"] == dict(physics=1, lidar=1)


def test_attribution_boundaries_are_optional_inclusive_and_phase_scoped(monkeypatch):
    training, _ = trainer(Capture(False))
    monkeypatch.setattr("training.on_policy.time.perf_counter", lambda: pytest.fail("disabled clock"))
    monkeypatch.setattr("training.on_policy.tensor_payload", lambda *a, **k: pytest.fail("disabled payload scan"))
    with training.measure_boundary("outer"):
        training.record_payload("retained", None)
        training.record_workload("fragment_count")
    assert not any(training.workload_counts.values())
    training.measure_stages = training.measure_services = True
    training._timing_phase = "warmup"
    ticks = iter([0., 1., 3., 5., 6., 9.])
    monkeypatch.setattr("training.on_policy.time.perf_counter", lambda: next(ticks))
    with training.measure_boundary("outer"):
        with training.measure_boundary("inner"):
            pass
    # Boundaries overlap; neither is subtracted from the historical stage timer.
    assert training.boundary_seconds["warmup"] == dict(outer=5., inner=2.)
    assert not any(training.stage_seconds.values())
    training._timing_phase = "steady"
    with training.measure_boundary("dispatch_nonservice", exclude_services=True):
        training.service_seconds["logging"] += 2.
    assert training.boundary_seconds["steady"]["dispatch_nonservice"] == 1.
    assert training.boundary_calls["steady"]["dispatch_nonservice"] == 1


def test_payload_footprint_deduplicates_aliases_without_tensor_movement(monkeypatch):
    from training.runtime import tensor_payload, profiling_sample_indices

    base = torch.arange(12, dtype=torch.float32)
    data = TensorDict({"a": base[1:9], "alias": base[1:9], "b": base[5:11],
                       "expanded": base[1].expand(8), "event": NonTensorData("ignored")}, [])
    rng = torch.random.get_rng_state()
    assert profiling_sample_indices(4000, 8) == {0, 571, 1142, 1713, 2285, 2856, 3427, 3999}
    assert not profiling_sample_indices(4000, 0)
    assert torch.equal(rng, torch.random.get_rng_state())
    for method in ("cpu", "to", "clone"):
        monkeypatch.setattr(torch.Tensor, method, lambda *a, **k: pytest.fail("payload moved a tensor"))
    assert tensor_payload(data) == (4, 40)
    assert tensor_payload(data, source_device="cuda") == (0, 0)


@pytest.mark.parametrize("source,destination,size", [
    ("cpu", "cpu", 1), ("cpu", "cpu", 3), ("cpu", "cuda", 1),
    ("cpu", "cuda", 3), ("cuda", "cuda", 1), ("cuda", "cuda", 3),
    ("mixed", "cuda", 1),
])
def test_rollout_group_transfer_owns_all_leaves(source, destination, size):
    from agents.torchrl_rollouts import rollout_groups, transfer_rollout_group, batch_gae

    if destination == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA hardware unavailable")
    policy, cpu = agent(device=destination), agent()
    counts = {}
    policy.profile_count = lambda name, value=1: counts.update({name: counts.get(name, 0) + value})
    policy.critic.load_state_dict(cpu.critic.state_dict())
    sources = [rollout(cpu.policy, [index, index + 1]) for index in range(size)]
    for data in sources:
        if source == "cuda":
            data.update(data.to("cuda"))
        elif source == "mixed":
            data["action"] = data["action"].to("cuda")
    reference = [policy.select_rollout(data).to(destination).clone() for data in sources]
    groups = list(rollout_groups(policy, sources))
    assert len(groups) == 1
    data, _ = transfer_rollout_group(policy, groups[0])
    assert counts["transfer_batch_count"] == 1
    assert counts.get("learner_clone_batches", 0) == int(size == 1 and (source != "cpu" or destination == "cpu"))
    before = data.clone()
    # Simulate source buffer reuse, including leaves already on the learner.
    for original in sources:
        for value in original.values(True, True):
            value.fill_(1)
    for key in before.keys(True, True):
        torch.testing.assert_close(data[key], before[key], rtol=0, atol=0)
    mutated_sources = [original.clone() for original in sources]
    batch_gae(policy, data, size)
    with torch.no_grad():
        for fragment in reference:
            policy.gae(fragment)
    for name in ("advantage", "value_target"):
        torch.testing.assert_close(data[name].reshape(-1), torch.cat([item[name] for item in reference]).reshape(-1))
    for actual, expected in zip(sources, mutated_sources):
        for key in actual.keys(True, True):
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)


def test_rollout_group_limits_and_layout_fallback_preserve_order():
    from agents.torchrl_rollouts import rollout_groups

    policy = SimpleNamespace(select_rollout=lambda data: data)
    for slots in (32, 128, 256, 512):
        streams = (TensorDict({"observation": torch.full((2, 1), index)}, [2]) for index in range(slots))
        groups = list(rollout_groups(policy, streams))
        assert all(len(group) <= 64 for group in groups)
        assert [int(item["observation"][0]) for group in groups for item in group] == list(range(slots))
    streams = [TensorDict({"observation": torch.zeros(length, 1)}, [length]) for length in (2, 2, 3, 2)]
    assert [len(group) for group in rollout_groups(policy, streams)] == [2, 1, 1]
    assert [len(group) for group in rollout_groups(policy, streams, max_bytes=8)] == [1] * 4
    assert [len(group) for group in rollout_groups(policy, streams[:2], max_rows=3)] == [1, 1]
    streams[1]["observation"] = streams[1]["observation"].double()
    assert [len(group) for group in rollout_groups(policy, streams)] == [1] * 4
    nested = [TensorDict({"agents": TensorDict({"observation": torch.zeros(2, 2, 1)}, shape)}, [2])
              for shape in ([2, 2], [2])]
    assert [len(group) for group in rollout_groups(policy, nested)] == [1, 1]


def test_parent_attribution_with_reused_collector_batch(monkeypatch):
    """Exercise the parent handoff without processes or a physics benchmark."""
    training, _ = trainer(Capture(False), n_steps=16, n_epochs=1, batch_size=4, frames_per_batch=8)
    training.parallel_envs = training.envs_per_worker = 2
    training.total_envs, training.process_collection = 4, True
    training.scenario = {"experiment": {"seed": 42}}
    training.measure_stages, training.profiling_detail_samples = True, 2
    streams = []
    for environment in range(4):
        stream = rollout(training.agent.policy, [0, 1])
        stream["agents"] = TensorDict({"active": torch.ones(2, 1, 1, dtype=torch.bool)}, [2, 1])
        stream["environment_id"] = torch.full((2, 1), environment)
        stream["environment_episode"] = torch.zeros(2, 1, dtype=torch.int64)
        for name in ("decision_physics_steps", "agent_steps"):
            stream["next", name] = torch.ones(2, 1, dtype=torch.int64)
        stream["next", "policy_version"] = torch.zeros(2, 1, dtype=torch.int64)
        streams.append(stream)
    batch = torch.stack(streams).reshape(2, 2, 2)
    batch["worker_profile"] = NonTensorData({"collection_seconds": 0.001, "process": {},
                                            "race_events": {}}, batch_size=batch.batch_size)
    class ReusedCollector:
        def __init__(self, *args, **kwargs):
            pass
        def __iter__(self):
            for offset in (0, 10):
                batch["observation"].copy_(torch.tensor([offset, offset + 1]).reshape(1, 1, 2, 1))
                batch["next", "observation"] = batch["observation"] + 1
                with torch.no_grad():
                    training.agent.policy(batch)
                yield batch
        def update_policy_weights_(self, weights):
            pass
        def shutdown(self):
            pass
    seen = []
    handle = training.agent.gae.register_forward_pre_hook(
        lambda m, a: seen.append(a[0]["observation"].flatten().tolist()))
    monkeypatch.setattr("training.on_policy.Collector", ReusedCollector)
    try:
        training.train(total_steps=16)
    finally:
        handle.remove()
    assert seen == [[0, 1, 10, 11] * 4]
    counts = training.workload_counts["warmup"]
    assert counts["fragment_count"] == counts["reporting_streams"] == 8
    assert counts["trajectory_count"] == 4 and counts["trajectory_rows"] == 16
    assert counts["gae_batch_count"] == 1 and counts["gae_trajectories_processed"] == 4
    assert counts["transfer_batch_count"] == 1 and counts.get("learner_clone_batches", 0) == 0
    assert counts["retained_storage_span_bytes"] > 0
    assert counts["ppo_minibatches"] == 4 and counts["replay_samples"] == 16
    calls = training.boundary_calls["warmup"]
    assert calls["retained_batch_clone"] == calls["stream_extraction"] == 2
    assert calls["trajectory_reconstruction"] == 1
    assert calls["sampled_stream_validation"] == 4
    assert training.performance_metrics()["perf/workload/warmup/mean_trajectory_length"] == 4


@pytest.mark.parametrize("algorithm", ["ppo"])
@pytest.mark.parametrize("detail_samples", [0, 2])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_learner_attribution_preserves_gae_gradients_optimizer_and_rng(algorithm, detail_samples, device, monkeypatch):
    from contextlib import ExitStack

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA hardware unavailable")
    source = agent(n_epochs=2)
    plain, measured = agent(n_epochs=2, device=device), agent(n_epochs=2, device=device)
    for module in ("actor", "critic"):
        for policy in (plain, measured):
            getattr(policy, module).load_state_dict(getattr(source, module).state_dict())
    fragments = [rollout(source.policy, [1, 2], done=[False, True]), rollout(source.policy, [10, 11, 12])]
    training, _ = trainer(Capture(False))
    training.agent, training.process_collection = measured, True
    training.measure_stages, training.profiling_detail_samples = True, detail_samples
    training._timing_phase = "steady"
    rng = torch.random.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state() if device == "cuda" else None
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **k: pytest.fail("attribution added a CUDA wait"))
    results = []
    for policy in (plain, measured):
        torch.random.set_rng_state(rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng)
        gradients, gae, losses = [], [], []
        with ExitStack() as resources:
            for parameter in policy._optim_parameters:
                resources.callback(parameter.register_hook(lambda g: gradients.append(g.detach().clone())).remove)
            value_keys = ["advantage", "value_target"]
            resources.callback(policy.gae.register_forward_hook(
                lambda m, a, out: gae.append(tuple(out[key].detach().clone() for key in value_keys))).remove)
            resources.callback(policy.loss_module.register_forward_hook(
                lambda m, a, out: losses.append(out["loss_objective"].detach().clone())).remove)
            if policy is measured:
                training._instrument_stages(resources)
            metrics = policy.update_rollouts([fragment.clone() for fragment in fragments])
        results.append((metrics, gradients, gae, losses, policy.optimizer.state_dict(),
                        [p.detach().clone() for p in policy._optim_parameters], torch.random.get_rng_state(),
                        torch.cuda.get_rng_state() if device == "cuda" else None))
    torch.testing.assert_close(results[0], results[1], rtol=0, atol=0)
    counts = training.workload_counts["steady"]
    assert counts["ppo_minibatches"] == results[0][0]["train/optimizer_steps"] == 6
    assert counts["replay_samples"] == 10
    assert counts["optimization_actor_forwards"] == counts["ppo_minibatches"]
    assert counts.get("cpu_to_cuda_tensordict_calls", 0) == (2 if device == "cuda" else 0)
    for name in ("replay_construction", "replay_population", "optimizer_loop", "final_metric_aggregation",
                 "rollout_preparation", "learner_rollout_clone", "pending_rollout_concatenation"):
        assert math.isfinite(training.boundary_seconds["steady"][name])
        assert training.boundary_seconds["steady"][name] >= 0
    calls = training.boundary_calls["steady"]
    for name in ("minibatch_sampling", "kl", "loss_forward", "entropy", "backward", "gradient_clipping", "optimizer_step"):
        assert calls.get("sampled_" + name, 0) == detail_samples
    assert measured.profile_region is None and measured.profile_count is None


@pytest.mark.parametrize("algorithm", ["ppo"])
@pytest.mark.parametrize("detail_samples", [None, 2])
def test_kl_gate_preserves_parameters_before_first_optimizer_step(algorithm, detail_samples):
    from contextlib import ExitStack

    policy = agent(target_kl=1e-6)
    data = rollout(policy.policy, [0, 1, 2])
    with torch.no_grad():
        policy.actor.net[0].bias.add_(10)
    before = {key: value.clone() for key, value in policy.actor.state_dict().items()}
    with ExitStack() as resources:
        if detail_samples is not None:
            training, _ = trainer(Capture(False))
            training.agent, training.process_collection = policy, True
            training.measure_stages, training.profiling_detail_samples = True, detail_samples
            training._instrument_stages(resources)
        metrics = policy.update(data)
    assert metrics["train/kl_early_stop"] == 1 and metrics["train/optimizer_steps"] == 0
    for key, value in policy.actor.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)
    if detail_samples is not None:
        assert training.workload_counts["initialization"]["ppo_minibatches"] == 1
        assert training.workload_counts["initialization"]["replay_samples"] == 2
        assert training.workload_counts["initialization"]["optimization_actor_forwards"] == 1
        assert training.boundary_calls["initialization"]["sampled_kl"] == 1
        assert "sampled_backward" not in training.boundary_calls["initialization"]


def test_minibatch_sampler_visits_every_sample_once_including_short_tail():
    data = TensorDict({"sample_id": torch.arange(5)}, [5])
    replay = TensorDictReplayBuffer(storage=LazyTensorStorage(5),
                                   sampler=SamplerWithoutReplacement(drop_last=False), batch_size=2)
    replay.extend(data)
    for _ in range(3):
        samples = [replay.sample()["sample_id"] for _ in range(3)]
        assert [sample.numel() for sample in samples] == [2, 2, 1]
        assert torch.cat(samples).sort().values.tolist() == list(range(5))


@pytest.mark.parametrize("algorithm", ["ppo"])
def test_disabling_kl_gate_preserves_losses_and_optimizer_behavior(algorithm):
    policy = agent()
    checked = agent(target_kl=100)
    checked.actor.load_state_dict(policy.actor.state_dict())
    checked.critic.load_state_dict(policy.critic.state_dict())
    data = rollout(policy.policy, list(range(5)))
    rng = torch.random.get_rng_state()
    calls = []
    with policy.actor.register_forward_hook(lambda *args: calls.append(None)):
        metrics = policy.update(data.clone())
    assert len(calls) == metrics["train/optimizer_steps"]
    torch.random.set_rng_state(rng)
    calls.clear()
    with checked.actor.register_forward_hook(lambda *args: calls.append(None)):
        checked_metrics = checked.update(data.clone())
    assert len(calls) == 2 * checked_metrics["train/optimizer_steps"]
    assert metrics == checked_metrics
    for module in ("actor", "critic"):
        for name, value in getattr(policy, module).state_dict().items():
            torch.testing.assert_close(value, getattr(checked, module).state_dict()[name], rtol=0, atol=0)
