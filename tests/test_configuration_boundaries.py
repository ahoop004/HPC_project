"""Task construction and experiment validation have independent contracts."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from application.configuration import validate_experiment_scenario
from core.agent_roles import resolve_agent_roles
from core.environment_config import resolve_environment_config
from core.scenario import ScenarioError, load_and_expand_scenario, validate_scenario
from core.task_builder import create_race_task
from env.spaces import SpaceSpec
from env.types import GlobalState


SCENARIOS = Path(__file__).resolve().parents[1] / "scenarios"


def ppo_scenario():
    return load_and_expand_scenario(str(SCENARIOS / "ppo_lap_completion_pretrain.yaml"))


def test_cli_parameter_overrides_preserve_action_ownership_and_cpu_threads():
    from application.cli import apply_cli_overrides

    scenario = load_and_expand_scenario(str(SCENARIOS / "ppo_lap_completion_pretrain.yaml"),
                                       overrides=["++agents.car_0.params.n_steps=7"])
    scenario["agents"]["car_0"].pop("trainable", None)
    args = SimpleNamespace(
        seed=None, episodes=None, wandb=False, no_wandb=False,
        render=False, no_render=False, torch_threads=2,
        parameter_overrides=["agents.car_0.params.n_steps=7"],
    )
    overridden = apply_cli_overrides(scenario, args)
    assert overridden["agents"]["car_0"]["params"]["n_steps"] == 7
    assert overridden["experiment"]["torch_threads"] == 2
    assert resolve_agent_roles(overridden["agents"]).policy_agents == ("car_0",)
    validate_experiment_scenario(overridden)


@pytest.mark.parametrize("setting", [
    "experiment.num_envs=1",
    "experiment.num_workers=1",
    "experiment.collector_scheduling=synchronous",
    "experiment.collector_progress_interval_s=15",
    "experiment.worker_startup_batch_size=16",
    "experiment.worker_startup_timeout_s=600",
    "experiment.worker_response_timeout_s=120",
    "experiment.terminal_recent_episodes=100",
    "experiment.terminal_every_updates=1",
    "experiment.terminal_diagnostic_every_updates=100",
    "experiment.terminal_episode_detail=false",
    "evaluation.num_workers=auto",
    "training_defaults.rollout_steps_per_env=256",
    "agents.car_0.params.rollout_steps_per_env=256",
    "logging.collector_progress=false",
    "wandb.logging.groups.collector=false",
])
def test_removed_parallel_settings_fail_clearly_after_cli_overrides(setting):
    from application.cli import apply_cli_overrides

    args = SimpleNamespace(seed=None, episodes=None, wandb=False, no_wandb=False,
                           render=False, no_render=False, parameter_overrides=[setting])
    scenario = load_and_expand_scenario(str(SCENARIOS / "ppo_lap_completion_pretrain.yaml"),
                                       overrides=[f"++{setting}"])
    scenario = apply_cli_overrides(scenario, args)
    with pytest.raises(ScenarioError, match="Unsupported parallel setting") as error:
        validate_experiment_scenario(scenario)
    assert setting.split("=", 1)[0] in str(error.value)


@pytest.mark.parametrize("backend", ["async", None, 1, []])
def test_unknown_collection_backend_fails_clearly(backend):
    scenario = ppo_scenario()
    scenario["experiment"]["collection_backend"] = backend
    with pytest.raises(ScenarioError, match="collection_backend"):
        validate_experiment_scenario(scenario)


def test_task_specification_needs_no_reset_and_owns_its_data(monkeypatch):
    monkeypatch.setenv("PYGLET_HEADLESS", "true")
    task = create_race_task(ppo_scenario(), scenario_dir=SCENARIOS)
    try:
        spec = task.spec
        assert not task.agents
        spec.action_lows["car_0"].fill(1000)
        spec.observation_contracts["car_0"].clear()
        assert (task.spec.action_lows["car_0"] < 1000).all()
        assert task.spec.observation_contracts["car_0"]
    finally:
        task.close()


def test_episode_metadata_is_stable_and_detached_after_steps_and_resets(monkeypatch):
    monkeypatch.setenv("PYGLET_HEADLESS", "true")
    task = create_race_task(ppo_scenario(), scenario_dir=SCENARIOS)
    try:
        task.reset(seed=11)
        metadata = task.episode_metadata
        initial = deepcopy(metadata.spawn_configuration)
        task.step({"car_0": np.zeros(2, dtype=np.float32)})
        assert task.episode_metadata == metadata
        metadata.spawn_configuration.clear()
        assert task.episode_metadata.spawn_configuration == initial
        task.reset(seed=12)
        assert initial["initial_states"]["car_0"]
    finally:
        task.close()


def test_resolution_preserves_source_nested_configuration():
    scenario = ppo_scenario()
    original = deepcopy(scenario)
    resolved = resolve_environment_config(scenario, mode="eval", scenario_dir=SCENARIOS)
    resolved["vehicle_params"]["v_max"] = 1234
    assert scenario == original


def test_null_evaluation_horizons_inherit_training_and_final_overrides_are_explicit():
    from training.evaluation_config import resolve_evaluation_protocol
    scenario = ppo_scenario()
    scenario["evaluation"].update(target_laps=None, max_steps=None)
    scenario["evaluation"]["final_test"].update(target_laps=None, max_steps=None)
    resolved = resolve_environment_config(scenario, mode="eval")
    for protocol in ("selection", "final"):
        values = resolve_evaluation_protocol(scenario, protocol)
        for key in ("target_laps", "max_steps"):
            assert values[key] == resolved[key] == scenario["environment"][key]
    scenario["evaluation"]["final_test"].update(target_laps=3, max_steps=50)
    final = resolve_evaluation_protocol(scenario, "final")
    assert final["target_laps"] == 3 and final["max_steps"] == 50


def test_network_configuration_is_separate_and_legacy_params_remain_defaults():
    from agents.common.networks import build_actor, build_critic, resolve_network_config
    from training.algorithms import resolve_training_params

    scenario = ppo_scenario()
    scenario["network"] = {"architecture": "mlp", "actor_hidden_dims": [8],
                           "critic_hidden_dims": [16], "activation": "relu"}
    resolved = resolve_training_params(scenario["agents"]["car_0"], scenario)
    config = resolve_network_config(resolved, default_hidden_dims=[64, 64])
    assert config == scenario["network"]
    assert build_actor(3, 2, config).net[0].out_features == 8
    assert build_critic(3, config).net[0].out_features == 16
    legacy = resolve_network_config({"hidden_dims": [4], "vf_hidden_dims": [6]}, default_hidden_dims=[64, 64])
    assert legacy["actor_hidden_dims"] == [4] and legacy["critic_hidden_dims"] == [6]
    with pytest.raises(ValueError, match="Unsupported network architecture"):
        resolve_network_config({"network": {"architecture": "cnn"}}, default_hidden_dims=[64, 64])
