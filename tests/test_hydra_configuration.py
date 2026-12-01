"""Hydra composition, frozen configurations, and current experiment contracts."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest
import yaml

from application.configuration import validate_experiment_scenario
from core.configuration import PROJECT_ROOT, compose_configuration, source_path
from core.scenario import ScenarioError, load_and_expand_scenario, load_yaml_config
from training.algorithms import resolve_training_params
from training.evaluation_config import resolve_evaluation_protocol


PRETRAIN = "scenarios/ppo_lap_completion_pretrain.yaml"
BACKBONE = "scenarios/ppo_backbone.yaml"


@pytest.mark.parametrize("value", [0, -1, True, "12"])
def test_diagnostic_stop_rejects_invalid_configuration(value):
    config = load_and_expand_scenario(PRETRAIN)
    config["experiment"]["stop_after_steps"] = value
    with pytest.raises(ScenarioError, match="stop_after_steps"):
        validate_experiment_scenario(config)


def test_diagnostic_stop_requires_a_full_decision_budget():
    config = load_and_expand_scenario(PRETRAIN)
    config["experiment"].update(total_steps=None, stop_after_steps=1)
    with pytest.raises(ScenarioError, match="stop_after_steps"):
        validate_experiment_scenario(config)


def test_historical_reward_preset_is_explicit_and_only_changes_rewards():
    baseline = load_and_expand_scenario(PRETRAIN)
    selected = load_and_expand_scenario(PRETRAIN, overrides=["reward=solo_completion_historical"])
    validate_experiment_scenario(selected)
    assert selected["_configuration"]["choices"]["reward"] == "solo_completion_historical"
    for key in ("environment", "algorithm", "network", "training_defaults", "experiment", "evaluation"):
        assert selected[key] == baseline[key]
    for aid in baseline["agents"]:
        expected, actual = deepcopy(baseline["agents"][aid]), deepcopy(selected["agents"][aid])
        reward = actual.pop("reward")
        original = expected.pop("reward")
        assert actual == expected
        for name, component in original["reward"].items():
            changed = dict(reward["reward"][name])
            if name in {"progress_delta_bonus", "lap_completion"}:
                assert changed.pop("event_semantics") == "f110_71a3e0f"
            assert changed == component
    for scenario in (PRETRAIN, BACKBONE):
        config = load_and_expand_scenario(scenario)
        for agent in config["agents"].values():
            if agent.get("trainable"):
                assert all("event_semantics" not in component for component in agent["reward"]["reward"].values())
    assert load_and_expand_scenario(PRETRAIN) == baseline


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


COMPLETION_PRESETS = [PRETRAIN, BACKBONE, "scenarios/ppo_serial_profile.yaml"]


@pytest.mark.parametrize("path", COMPLETION_PRESETS)
def test_current_presets_preserve_effective_configuration_when_frozen(path, tmp_path):
    config = load_and_expand_scenario(path)
    validate_experiment_scenario(config)
    frozen = tmp_path / "resolved.yaml"
    frozen.write_text(yaml.safe_dump(config))
    restored = load_and_expand_scenario(frozen)
    validate_experiment_scenario(restored)
    for key in ("experiment", "environment", "agents", "evaluation", "wandb", "training_defaults"):
        assert restored.get(key) == config.get(key)
    for aid, agent in config["agents"].items():
        if agent.get("trainable"):
            assert resolve_training_params(restored["agents"][aid], restored) == resolve_training_params(agent, config)
    assert "includes" not in config
    assert config["_configuration"]["source"] == str(source_path(path))


def test_hydra_merge_list_null_deletion_and_addition_semantics(tmp_path):
    (tmp_path / "base.yaml").write_text("mapping: {left: 1, right: 2}\nitems: [1, 2]\noptional: 3\n")
    (tmp_path / "primary.yaml").write_text("defaults: [base, _self_]\nmapping: {left: 4}\nitems: [7]\n")
    config = load_yaml_config(tmp_path / "primary.yaml")
    assert config["mapping"] == {"left":4, "right":2} and config["items"] == [7]
    config = compose_configuration(tmp_path / "primary.yaml", [
        "mapping={left:8}", "items=[5,6]", "optional=null", "+new_value=true",
    ])
    assert config["mapping"] == {"left":8, "right":2}
    assert config["items"] == [5,6] and config["optional"] is None and config["new_value"]
    assert "optional" not in compose_configuration(tmp_path / "primary.yaml", ["~optional"])
    with pytest.raises(ScenarioError, match="Could not override"):
        load_and_expand_scenario(tmp_path / "primary.yaml", validate=False, overrides=["typo=1"])
    (tmp_path / "old.yaml").write_text("includes: [base.yaml]\n")
    with pytest.raises(ScenarioError, match="includes.*removed"):
        load_yaml_config(tmp_path / "old.yaml")


def test_overrides_apply_once_and_dedicated_cli_flags_take_precedence(monkeypatch, capsys):
    from application.cli import main
    import sys

    monkeypatch.setattr(sys, "argv", ["run.py", "--scenario", PRETRAIN,
        "--resolve-config", "--seed", "71", "--total-steps", "9", "--max-speed", "5",
        "--set", "experiment.seed=12", "experiment.total_steps=13", "environment.max_speed=7",
        "++experiment.optional=1", "~experiment.optional"])
    main()
    config = yaml.safe_load(capsys.readouterr().out)
    assert config["experiment"]["seed"] == 71 and config["experiment"]["total_steps"] == 9
    assert config["environment"]["max_speed"] == 5
    actuators = config["environment"]["vehicle_params"]["wheel_actuators"]
    assert actuators["wheel_speed_max"] * actuators["wheel_radius"] == pytest.approx(5.0)
    assert "optional" not in config["experiment"]


def test_task_factory_loads_project_relative_scenarios_outside_project(tmp_path, monkeypatch):
    from core.task_builder import create_race_task

    monkeypatch.chdir(tmp_path)
    task = create_race_task(PRETRAIN)
    try:
        snapshot = task.reset(seed=7)
        assert task.episode_metadata.map_id == "circle_map"
        assert snapshot.observations["car_0"].shape == (158,)
        assert task.spec.state_dim == 17
        assert Path.cwd() == tmp_path
    finally:
        task.close()


def test_map_provenance_uses_explicit_geometry_paths(tmp_path):
    from core.provenance import collect_map_protocols
    config = load_and_expand_scenario(PRETRAIN)
    centerline = tmp_path / "custom_centerline.csv"
    centerline.write_text("custom geometry fingerprint\n")
    config["environment"].update(centerline_csv=str(centerline), walls_autoload=False)
    assets = collect_map_protocols(config["environment"])["circle_map"]["assets"]
    assert assets["centerline"] == dict(path=str(centerline), sha256=hashlib.sha256(centerline.read_bytes()).hexdigest())
    assert "walls" not in assets


@pytest.mark.parametrize("path", COMPLETION_PRESETS)
def test_completion_training_and_evaluation_share_horizons_and_termination(path):
    from core.environment_config import resolve_environment_config
    config = load_and_expand_scenario(path)
    training = resolve_environment_config(config)
    evaluated = resolve_environment_config(config, mode="eval")
    assert training["max_steps"] == 80000
    assert training["max_speed"] == evaluated["max_speed"] == 8.0
    for environment in (training, evaluated):
        actuators = environment["vehicle_params"]["wheel_actuators"]
        assert actuators["wheel_speed_max"] * actuators["wheel_radius"] == pytest.approx(environment["max_speed"])
    for key in ("target_laps", "max_steps", "episode_termination", "terminate_on_collision", "track_limits"):
        assert evaluated[key] == training[key]
    for protocol in ("selection", "final"):
        resolved = resolve_evaluation_protocol(config, protocol)
        assert resolved["target_laps"] == training["target_laps"]
        assert resolved["max_steps"] == training["max_steps"]


@pytest.mark.parametrize("value", ["-1", "33", "true", "1.5"])
def test_detail_profiling_requires_bounded_sample_budget(value):
    config = load_and_expand_scenario("scenarios/ppo_serial_profile.yaml", overrides=[
        f"++experiment.profiling_detail_samples={value}"])
    with pytest.raises(ScenarioError, match="profiling_detail_samples"):
        validate_experiment_scenario(config)


def test_detail_profiling_hydra_override():
    config = load_and_expand_scenario("scenarios/ppo_serial_profile.yaml", overrides=[
        "++experiment.measure_stages=true", "++experiment.profiling_detail_samples=8"])
    validate_experiment_scenario(config)
    assert config["experiment"]["profiling_detail_samples"] == 8
