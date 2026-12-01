"""CNN layout, fusion, native optimization/recovery and compatibility checks."""
from copy import deepcopy
import math
import multiprocessing

import numpy as np
import pytest
import torch
from torch import nn

from agents.common.checkpoints import read_checkpoint, restore_rng
from agents.common.encoders import build_encoder, resolve_encoder_config, ResidualConv1DBlock
from agents.common.networks import build_actor, build_critic, model_spec, resolve_network_config
from agents.common.observations import observation_segments
from application.configuration import validate_experiment_scenario
from core.scenario import load_and_expand_scenario, ScenarioError
from core.task_builder import create_race_task
from training.algorithms import create_learner, learner_params
from training.hooks import CheckpointHook
from training.on_policy import OnPolicyTrainer
from utils.torch_io import atomic_save
from wrappers.observations.composer import ObservationComposer
from test_torchrl_ppo import Capture


PRESETS = ["cnn1d_base", "rescnn1d_base"]


def scenario(algorithm="ppo", preset="cnn1d_base", *, small=False, overrides=()):
    choices = [f"network={preset}", "environment.max_steps=3", "execution.params.device=cpu"]
    if small:
        choices += ["network.actor.encoder.channels=[4,8]", "network.actor.encoder.lidar_features=8",
                    "network.actor.encoder.vehicle_features=4", "network.actor.encoder.neighbor_features=4",
                    "network.actor.encoder.vehicle_hidden_dims=[4]", "network.actor.encoder.neighbor_hidden_dims=[4]",
                    "network.actor.encoder.pool_bins=4", "network.actor_hidden_dims=[8]", "network.critic_hidden_dims=[12]",
                    f"algorithm.params.n_steps={4 if algorithm == 'ppo' else 8}",
                    "++algorithm.params.frames_per_batch=4", "algorithm.params.n_epochs=1",
                    "algorithm.params.batch_size=4"]
        if preset == "rescnn1d_base":
            choices += ["network.actor.encoder.num_blocks=1"]
    return load_and_expand_scenario(f"scenarios/{algorithm}_serial_profile.yaml", overrides=[*choices, *overrides])


def composer(config):
    agent = next(agent for agent in config["agents"].values() if agent["trainable"])
    return ObservationComposer.from_config(agent["observation"], config["environment"])


@pytest.mark.parametrize("preset,actor_head,critic_encoder", [
    ("cnn1d_base", "mlp", "identity"), ("cnn1d_base", "mlp", "cnn"),
    ("rescnn1d_base", "resmlp", "identity"), ("rescnn1d_base", "mlp", "cnn"),
])
def test_independent_encoder_and_head_choices(preset, actor_head, critic_encoder):
    overrides = [f"network.actor.architecture={actor_head}"]
    if actor_head == "resmlp":
        overrides += ["++network.actor.width=16", "++network.actor.num_blocks=2"]
    if critic_encoder == "cnn":
        overrides += ["network.critic.encoder=${network.actor.encoder}"]
    config = scenario("ppo", preset, small=True, overrides=overrides)
    validate_experiment_scenario(config)
    comp = composer(config)
    resolved = resolve_network_config({"network": config["network"]}, default_hidden_dims=[])
    actor = build_actor(comp.obs_dim, 2, resolved, observation_contract=comp.contract)
    critic = build_critic(comp.obs_dim, resolved, observation_contract=comp.contract)
    x = torch.randn(4, comp.obs_dim)
    loss = actor(x)[0].square().mean() + critic(x).square().mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None for p in actor.encoder.parameters())
    if critic_encoder == "cnn":
        assert all(p.grad is not None for p in critic.encoder.parameters())


@pytest.mark.parametrize("field", ["encoder", "kernel", "segments", "contract", "tensor"])
def test_checkpoint_mismatches_reject_before_mutation(field, tmp_path):
    config = scenario(small=True)
    task = create_race_task(config)
    try:
        params = learner_params(config, task.spec, "ppo")
        source = create_learner("ppo", task.spec, params, training=False)
        path = tmp_path / "cnn.pt"
        source.save_checkpoint(path)
        payload = read_checkpoint(path)
        spec = payload["metadata"]["network"]["actor"]["encoder"]
        if field == "encoder":
            spec["type"] = "rescnn1d_fusion"
        elif field == "kernel":
            spec["kernel_size"] = 3
        elif field == "segments":
            payload["metadata"]["structure"]["observation_segments"]["actor"]["car_0"]["lidar"][1] += 1
        elif field == "contract":
            payload["metadata"]["contracts"]["observations"]["car_0"]["contract"]["observation"]["lidar"]["normalize"] = False
        else:
            payload["models"]["actor"]["encoder.lidar_backbone.0.weight"] = torch.zeros(1)
        atomic_save(payload, path)
        target = create_learner("ppo", task.spec, params, training=False)
        before = deepcopy(target.actor.state_dict())
        with pytest.raises(ValueError, match="Incompatible"):
            target.load_for_evaluation(path)
        for key, value in before.items():
            torch.testing.assert_close(value, target.actor.state_dict()[key], rtol=0, atol=0)
    finally:
        task.close()


@pytest.mark.parametrize("settings", [{"channels": []}, {"kernel_size": 4}, {"stride": True},
    {"lidar_features": 0}, {"num_blocks": 0}, {"normalization": "batchnorm"}])
def test_invalid_encoder_settings_rejected(settings):
    with pytest.raises(ValueError):
        resolve_encoder_config({"type": "rescnn1d_fusion", **settings})


def test_residual_shortcuts_and_shape_validation():
    projected = ResidualConv1DBlock(2, 4, kernel_size=5, stride=2)
    x = torch.randn(3, 2, 17, requires_grad=True)
    with torch.no_grad():
        for parameter in projected.branch.parameters():
            parameter.zero_()
    torch.testing.assert_close(projected(x), projected.shortcut(x), rtol=0, atol=0)
    assert projected(x).shape == (3, 4, 9)
    assert isinstance(ResidualConv1DBlock(2, 2).shortcut, nn.Identity)
    with pytest.raises(ValueError, match="Residual CNN requires"):
        projected(torch.randn(3, 4, 17))
    with pytest.raises(ValueError, match="must be odd"):
        ResidualConv1DBlock(2, 4, kernel_size=4)


def test_representative_process_collector_copies_and_updates_cnn_weights():
    config = scenario(small=True, overrides=["experiment.parallel_envs=2", "experiment.envs_per_worker=1"])
    task = create_race_task(config)
    learner = create_learner("ppo", task.spec, learner_params(config, task.spec, "ppo"))
    before = deepcopy(learner.actor.state_dict())
    capture = Capture(False)
    training = OnPolicyTrainer(task, learner, hooks=[capture], scenario=config, parallel_envs=2,
                               collection_device="cpu")
    existing = {child.pid for child in multiprocessing.active_children()}
    try:
        training.train(total_steps=8)
        assert training.collected_steps == 8
        assert len(capture.updates) >= 2
        assert any(not torch.equal(value, before[key]) for key, value in learner.actor.state_dict().items()
                   if key.startswith("encoder."))
        assert {child.pid for child in multiprocessing.active_children()} <= existing
    finally:
        task.close()
