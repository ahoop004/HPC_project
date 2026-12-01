"""Focused architecture, historical-weight and native recovery contracts."""
from copy import deepcopy
import math

import numpy as np
import pytest
import torch
from torch import nn

from agents.common.checkpoints import read_checkpoint, restore_rng
from agents.common.encoders import build_encoder
from agents.common.networks import (
    ResidualDenseBlock, build_actor, build_critic, model_spec, resolve_network_config,
)
from agents.common.ppo_policy import PPOPolicy
from application.configuration import validate_experiment_scenario
from core.scenario import load_and_expand_scenario, ScenarioError
from core.task_builder import create_race_task
from training.algorithms import create_learner, learner_params
from training.hooks import CheckpointHook
from training.on_policy import OnPolicyTrainer
from test_native_torchrl_env import team_task
from test_torchrl_ppo import Capture, trainer as ppo_trainer
from utils.torch_io import atomic_save


PRETRAIN = "scenarios/ppo_lap_completion_pretrain.yaml"
BOUNDS = (np.full(2, -1, dtype=np.float32), np.ones(2, dtype=np.float32))
PRESETS = {"mlp": [256, 256], "mlp_small": [128, 128], "mlp_base": [256, 256],
           "mlp_wide": [512, 512], "mlp_deep": [256] * 4, "resmlp_base": None}


def network(actor="mlp", critic="mlp", **extra):
    return dict(architecture="mlp", actor_hidden_dims=[8, 4], critic_hidden_dims=[12],
                activation="leaky_relu", actor={"architecture": actor, **(
                    {"width": 8, "num_blocks": 2} if actor == "resmlp" else {})},
                critic={"architecture": critic, **(
                    {"width": 12, "num_blocks": 2} if critic == "resmlp" else {})}, **extra)


def test_historical_seeded_layers_saved_weights_and_metadata_are_identical(tmp_path):
    # Independent historical construction: actor, log_std=zeros, then critic.
    torch.manual_seed(71)
    actor_net = nn.Sequential(nn.Linear(7, 8), nn.LeakyReLU(.2), nn.Linear(8, 4),
                              nn.LeakyReLU(.2), nn.Linear(4, 2))
    critic_net = nn.Sequential(nn.Linear(7, 12), nn.LeakyReLU(.2), nn.Linear(12, 1))
    legacy_rng = torch.random.get_rng_state().clone()
    config = network()
    torch.manual_seed(71)
    policy = PPOPolicy(7, *BOUNDS, {"network": config, "device": "cpu"})
    assert torch.equal(torch.random.get_rng_state(), legacy_rng)
    assert policy.network_config == dict(architecture="mlp", actor_hidden_dims=[8, 4],
                                         critic_hidden_dims=[12], activation="leaky_relu")
    actor_state = {"log_std": torch.zeros(2), **{f"net.{k}": v for k, v in actor_net.state_dict().items()}}
    critic_state = {f"net.{k}": v for k, v in critic_net.state_dict().items()}
    for model, state in ((policy.actor, actor_state), (policy.critic, critic_state)):
        assert set(model.state_dict()) == set(state)
        for key, value in state.items():
            torch.testing.assert_close(model.state_dict()[key], value, rtol=0, atol=0)
    path = tmp_path / "legacy.pt"
    policy.save_checkpoint(path)
    payload = read_checkpoint(path)
    assert payload["schema_version"] == 1
    assert payload["metadata"]["network"] == policy.network_config
    payload["models"] = {"actor": actor_state, "critic": critic_state}
    atomic_save(payload, path)
    restored = PPOPolicy(7, *BOUNDS, {"network": config, "device": "cpu"})
    restored.load_for_evaluation(path)
    restored.critic.load_state_dict(critic_state, strict=True)
    x = torch.linspace(-2, 2, 35).reshape(5, 7)
    mean, std = restored.actor(x)
    torch.testing.assert_close(mean, actor_net(x), rtol=0, atol=0)
    torch.testing.assert_close(std, torch.ones(2), rtol=0, atol=0)
    torch.testing.assert_close(restored.critic(x), critic_net(x).squeeze(-1), rtol=0, atol=0)
    np.testing.assert_array_equal(restored.predict(x[0].numpy()), actor_net(x[:1]).tanh()[0].detach().numpy())


@pytest.mark.parametrize("override,message", [
    ({"actor": {"encoder": "cnn1d"}}, "Unsupported observation encoder"),
    ({"actor": {"width": 8}}, "require resmlp"),
    ({"actor": {"architecture": "resmlp", "hidden_dims": [8]}}, "uses width"),
    ({"critic": {"architecture": "resmlp", "num_blocks": 0}}, "positive integer"),
    ({"actor": {"activation": "gelu"}}, "Unsupported network activation"),
    ({"actor": {"typo": 1}}, "Unknown network.actor"),
    ({"actor": {"observation_layout": "image"}}, "observation_layout"),
])
def test_invalid_model_specs_fail_clearly(override, message):
    with pytest.raises(ValueError, match=message):
        resolve_network_config({"network": {**network(), **override}}, default_hidden_dims=[])


def test_encoder_residual_shape_validation_and_optional_projection():
    with pytest.raises(ValueError, match="positive integer"):
        build_encoder(0)
    with pytest.raises(ValueError, match="observation width"):
        build_encoder(3)(torch.zeros(2, 4))
    with pytest.raises(ValueError, match="last dimension"):
        ResidualDenseBlock(3)(torch.zeros(2, 4))
    raw = network("resmlp")
    raw["actor"]["input_projection"] = False
    resolved = resolve_network_config({"network": raw}, default_hidden_dims=[])
    with pytest.raises(ValueError, match="input_projection=true"):
        build_actor(7, 2, resolved)
    assert build_actor(8, 2, resolved)(torch.zeros(5, 8))[0].shape == (5, 2)
    assert build_critic(7, resolved)(torch.zeros(5, 7)).shape == (5,)
