"""Versioned checkpoint safety, compatibility and update-boundary recovery."""
from copy import deepcopy
import json
import random

import numpy as np
import pytest
import torch

from agents.common.checkpoints import read_checkpoint, restore_rng
from agents.common.ppo_policy import PPOPolicy
from application.checkpoints import resolve_checkpoint_path, validate_resume_experiment
from training.hooks import CheckpointHook, EvaluationCheckpointHook
from training.on_policy import OnPolicyTrainer
from test_torchrl_ppo import Capture, agent, trainer, rollout
from utils.torch_io import atomic_save, safe_load


def test_checkpoint_directories_select_files_by_operation(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    for name in ("best.pt", "latest.pt", "final.pt"):
        (source / name).write_bytes(b"path resolution only")
    monkeypatch.chdir(tmp_path.parent)
    for operation in ("evaluation", "resume"):
        expected = "latest.pt" if operation == "resume" else "best.pt"
        assert resolve_checkpoint_path("source", operation=operation, base_dir=tmp_path) == source / expected
    (source / "best.pt").unlink()
    assert resolve_checkpoint_path(str(source)) == source / "final.pt"
    (source / "final.pt").unlink()
    with pytest.raises(FileNotFoundError, match="best.pt"):
        resolve_checkpoint_path(str(source))


@pytest.mark.parametrize("field", ["schema", "implementation", "network", "observation", "physics", "routing", "tensor"])
def test_incompatible_checkpoints_reject_before_model_mutation(field, tmp_path):
    source = agent()
    path = tmp_path / "model.pt"
    source.save_checkpoint(path)
    payload = read_checkpoint(path)
    if field == "schema":
        payload["schema_version"] = 99
    elif field == "implementation":
        payload["metadata"]["implementation"] = "unsupported_policy.v99"
    elif field == "network":
        payload["metadata"]["network"]["activation"] = "relu"
    elif field == "observation":
        payload["metadata"]["contracts"]["observations"]["policy"]["contract"] = {"order": ["changed"]}
    elif field == "physics":
        payload["metadata"]["contracts"]["physics"] = {"timestep": 123.}
    elif field == "routing":
        payload["metadata"]["structure"]["routing"]["policy"] = 1
    else:
        payload["models"]["actor"]["net.0.weight"] = torch.zeros(3, 3)
    atomic_save(payload, path)
    destination = agent()
    before = {name: value.clone() for name, value in destination.actor.state_dict().items()}
    with pytest.raises(ValueError, match="Incompatible|Unsupported"):
        destination.load_for_evaluation(path)
    for name, value in destination.actor.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


def test_atomic_failure_preserves_valid_file_and_cleans_temporary(tmp_path, monkeypatch):
    path = tmp_path / "latest.pt"
    atomic_save({"value": torch.tensor(1)}, path)
    previous = path.read_bytes()

    def fail(*args, **kwargs):
        raise OSError("simulated interrupted write")

    monkeypatch.setattr(torch, "save", fail)
    with pytest.raises(OSError):
        atomic_save({"value": torch.tensor(2)}, path)
    assert path.read_bytes() == previous
    assert [item.name for item in tmp_path.iterdir()] == ["latest.pt"]


def test_background_selection_bounds_work_and_publishes_in_policy_order(tmp_path):
    from agents.common.checkpoints import checkpoint_sha256

    class Background:
        def __init__(self):
            self.starts = []
            self.ready = {2}  # A later result is available, but the earlier policy wins score ties.

        def snapshot(self, version):
            return tmp_path / f"{version}.pt"

        def start(self, version):
            self.starts.append(version)

        def result(self, version, *, wait=False):
            if wait or version in self.ready:
                return {"completion_rate": 0., "episode_results": [{}], "evaluation_started_unix": 0.,
                        "snapshot_sha256": checkpoint_sha256(self.snapshot(version))}, 3.

        def prune(self, versions):
            pass

    learner, background = agent(), Background()
    hook = EvaluationCheckpointHook(learner, tmp_path, None, evaluate_every=100,
                                    evaluate_every_steps=4, background=background, selection_strategy="lap_time")
    hook.on_update({"train/environment_steps": 4, "train/updates": 1})
    assert background.starts == []  # Work starts after the recovery checkpoint boundary.
    hook.on_checkpoint_boundary()
    snapshot = read_checkpoint(background.snapshot(1))
    with torch.no_grad():
        for parameter in learner.actor.parameters():
            parameter.add_(1)
    hook.on_update({"train/environment_steps": 8, "train/updates": 2})
    hook.on_checkpoint_boundary()
    assert background.starts == [1] and not (tmp_path / "best.pt").exists()
    recovery_state = hook.state_dict()
    assert [job["policy_version"] for job in recovery_state["pending_evaluations"]] == [1, 2]

    hook.on_update({"train/environment_steps": 12, "train/updates": 3})
    hook.on_checkpoint_boundary()
    assert background.starts == [1, 2]

    hook.on_training_end()
    best = read_checkpoint(tmp_path / "best.pt")
    history = [json.loads(line) for line in (tmp_path / "evaluation_history.jsonl").read_text().splitlines()]
    assert [row["environment_steps"] for row in history] == [4, 8, 12]
    assert [row["is_best"] for row in history] == [True, False, False]
    assert best["metadata"]["selection"] == history[0]
    assert best["metadata"]["progress"] == {"environment_steps": 4, "updates": 1}
    assert history[0]["policy_version"] == 1
    assert history[0]["episode_results"][0]["reported_at_environment_steps"] == 12
    for role, model in best["models"].items():
        for name, value in model.items():
            torch.testing.assert_close(value, snapshot["models"][role][name], rtol=0, atol=0)

    (tmp_path / "best.pt").unlink()  # Simulate interruption just after the journal commit.
    resumed = EvaluationCheckpointHook(learner, tmp_path, None, evaluate_every=100, selection_strategy="lap_time",
                                       evaluate_every_steps=4, background=Background())
    resumed.load_state_dict(recovery_state)
    assert resumed.state_dict() == hook.state_dict()
    assert read_checkpoint(tmp_path / "best.pt")["metadata"]["selection"] == history[0]


def test_historical_and_arbitrary_object_checkpoints_have_no_loading_fallback(tmp_path):
    path = tmp_path / "old.pt"
    torch.save({"actor": {"weight": torch.zeros(1)}}, path)
    with pytest.raises(ValueError, match="historical"):
        read_checkpoint(path)
    torch.save({"object": np.ones(1)}, path)
    with pytest.raises(Exception, match="Weights only load failed"):
        safe_load(path)


@pytest.mark.parametrize("asset", ["yaml", "image", "centerline", "walls"])
def test_application_recovery_rejects_changed_map_yaml_hashes(asset):
    from core.provenance import collect_map_protocols
    from core.scenario import load_and_expand_scenario

    scenario = load_and_expand_scenario("scenarios/ppo_lap_completion_pretrain.yaml")
    metadata = {"configuration": scenario, "provenance": {
        "map_protocols": collect_map_protocols(scenario["environment"])}}
    validate_resume_experiment(metadata, scenario)
    first = next(iter(metadata["provenance"]["map_protocols"].values()))
    if asset == "yaml":
        first["yaml_sha256"] = "changed_map_contents"
    else:
        first["assets"][asset]["sha256"] = "changed_map_contents"
    with pytest.raises(ValueError, match="map_protocols"):
        validate_resume_experiment(metadata, scenario)


def test_old_provenance_recovers_with_its_existing_yaml_checks():
    from core.provenance import collect_map_protocols
    from core.scenario import load_and_expand_scenario
    scenario = load_and_expand_scenario("scenarios/ppo_lap_completion_pretrain.yaml")
    maps = collect_map_protocols(scenario["environment"])
    for details in maps.values():
        details.pop("assets")
    validate_resume_experiment({"configuration": scenario, "provenance": {
        "version": "1.0", "map_protocols": maps}}, scenario)


def test_latest_restores_optimizer_progress_rng_and_recovers_a_fresh_episode(tmp_path):
    class Stop(Capture):
        def on_update(self, metrics):
            super().on_update(metrics)
            self.should_stop = True

    hook = Stop(False)
    original, controller = trainer(hook, lr_schedule="linear", learning_rate_end=1e-4)
    original.hooks.append(CheckpointHook(original.agent, str(tmp_path), save_every_steps=4))
    original.hooks[-1].bind_trainer(original)
    original.train(total_steps=9)
    assert original.collected_steps == 4 and controller.calls == 4
    assert (tmp_path / "latest.pt").exists() and not (tmp_path / "final.pt").exists()
    saved = read_checkpoint(tmp_path / "latest.pt")
    assert saved["training"]["progress"]["completed_episodes"] == 1
    assert saved["training"]["recovery"]["discard_partial_episode"]
    assert saved["training"]["recovery"]["environment_schedules"] == "restart_at_seed"
    assert resolve_checkpoint_path(str(tmp_path), operation="resume").name == "latest.pt"

    recoveries = []
    for _ in range(2):
        capture = Capture(True)
        recovered, fixed = trainer(capture, lr_schedule="linear", learning_rate_end=1e-4)
        latest = CheckpointHook(recovered.agent, str(tmp_path / "recovered"), save_every_steps=4)
        recovered.hooks.append(latest)
        latest.bind_trainer(recovered)
        state, _ = recovered.agent.resume_training(tmp_path / "latest.pt")
        recovered.restore_training_state(state)
        assert recovered.agent.optimizer.state
        assert recovered.agent.optimizer.param_groups[0]["lr"] == pytest.approx(
            original.agent.optimizer.param_groups[0]["lr"])
        for key, value in original.agent.actor.state_dict().items():
            torch.testing.assert_close(value, recovered.agent.actor.state_dict()[key])
        restore_rng(state["rng"])
        expected = (random.random(), np.random.random(), torch.rand(2))
        restore_rng(state["rng"])
        actual = (random.random(), np.random.random(), torch.rand(2))
        assert expected[:2] == actual[:2]
        torch.testing.assert_close(expected[2], actual[2])
        recovered.train(total_steps=9)
        assert recovered.collected_steps == 9 and fixed.calls == len(capture.steps) == 5
        assert capture.steps[0].step_idx == 0
        assert [row["train/environment_steps"] for row in capture.updates] == [8, 9]
        assert recovered.agent.optimizer.param_groups[0]["lr"] == pytest.approx(1e-4)
        recoveries.append((capture.steps, deepcopy(recovered.agent.actor.state_dict())))
    for a, b in zip(recoveries[0][0], recoveries[1][0]):
        np.testing.assert_array_equal(a.action_norm, b.action_norm)
    for key, value in recoveries[0][1].items():
        torch.testing.assert_close(value, recoveries[1][1][key], rtol=0, atol=0)


@pytest.mark.parametrize("resumed_limit, expected_steps", [(None, 140), (128, 128), (120, 120)])
def test_diagnostic_stop_completes_updates_evaluates_and_resumes_full_budget(
        tmp_path, resumed_limit, expected_steps):
    # Scale samples per update to four; retain 30 updates and evaluation at 10/20/30.
    capture = Capture(False)
    original, fixed = trainer(capture, n_epochs=1, batch_size=4,
                              learning_rate=.001, lr_schedule="linear", learning_rate_end=.0001)
    original = OnPolicyTrainer(original.task, original.agent, hooks=[capture],
                               scenario={"experiment": {"stop_after_steps": 120}})
    evaluations = []

    class Evaluator:
        def evaluate(self):
            evaluations.append((original._updates, original.collected_steps))
            return {"completion_rate": 0., "collision_rate": 1., "mean_net_progress": 0.}

    original.hooks.extend([
        CheckpointHook(original.agent, tmp_path, save_every_steps=10),
        EvaluationCheckpointHook(original.agent, tmp_path, Evaluator(), evaluate_every=100,
                                 evaluate_every_steps=40),
    ])
    original.train(total_steps=140)
    assert original.collected_steps == fixed.calls == 120
    assert original._updates == original._optimizer_steps == 30
    assert original._pending_learning_steps == 0 and not original.budget_reached()
    assert evaluations == [(10, 40), (20, 80), (30, 120)]
    saved = read_checkpoint(tmp_path / "latest.pt")
    assert not (tmp_path / "final.pt").exists()
    state = saved["training"]
    assert state["budget"] == {"total_steps": 140, "n_episodes": 0}
    assert state["schedule_progress"] == pytest.approx(120 / 140)
    assert state["progress"]["environment_steps"] == 120
    assert state["progress"]["updates"] == state["progress"]["optimizer_steps"] == 30
    assert state["hooks"]["EvaluationCheckpointHook"]["evaluation_count"] == 3
    expected_lr = .001 + (120 / 140) * (.0001 - .001)
    assert original.agent.optimizer.param_groups[0]["lr"] == pytest.approx(expected_lr)

    resumed_capture = Capture(False)
    recovered, resumed_fixed = trainer(resumed_capture, n_epochs=1, batch_size=4,
                                      learning_rate=.001, lr_schedule="linear", learning_rate_end=.0001)
    recovered = OnPolicyTrainer(recovered.task, recovered.agent, hooks=[resumed_capture],
                                scenario={"experiment": {"stop_after_steps": resumed_limit}})
    recovered_evaluations = []

    class ResumedEvaluator:
        def evaluate(self):
            recovered_evaluations.append(recovered.collected_steps)
            return {"completion_rate": 0., "collision_rate": 1., "mean_net_progress": 0.}

    recovered.hooks.extend([
        CheckpointHook(recovered.agent, tmp_path / "resume", save_every_steps=10),
        EvaluationCheckpointHook(recovered.agent, tmp_path / "resume", ResumedEvaluator(),
                                 evaluate_every=100, evaluate_every_steps=40),
    ])
    recovery_state, _ = recovered.agent.resume_training(tmp_path / "latest.pt")
    recovered.restore_training_state(recovery_state)
    for name in ("actor", "critic"):
        for key, value in getattr(original.agent, name).state_dict().items():
            torch.testing.assert_close(value, getattr(recovered.agent, name).state_dict()[key], rtol=0, atol=0)
    before, after = original.agent.optimizer.state_dict(), recovered.agent.optimizer.state_dict()
    assert before["param_groups"] == after["param_groups"]
    for key, values in before["state"].items():
        for name, value in values.items():
            torch.testing.assert_close(value, after["state"][key][name], rtol=0, atol=0)
    with pytest.raises(ValueError, match="total_steps"):
        recovered.train(total_steps=141)
    recovered.train(total_steps=140)
    assert recovered.collected_steps == expected_steps
    assert resumed_fixed.calls == expected_steps - 120
    assert recovered._updates == recovered._optimizer_steps == expected_steps // 4
    assert [row["train/environment_steps"] for row in resumed_capture.updates] == list(
        range(124, expected_steps + 1, 4))
    assert recovered_evaluations == []  # Evaluation at update 30 is not repeated.
    assert recovered.agent.optimizer.param_groups[0]["lr"] == pytest.approx(
        .001 + (expected_steps / 140) * (.0001 - .001))


def test_diagnostic_limit_between_updates_waits_for_complete_update():
    capture = Capture(False)
    training, fixed = trainer(capture, n_epochs=1, batch_size=4)
    training.stop_after_steps = 5
    training.train(total_steps=20)
    assert training.collected_steps == fixed.calls == 8
    assert training._updates == 2 and training.checkpoint_ready
