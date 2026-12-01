"""PPO model construction and inference, independent of checkpoint serialization."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch

from agents.common.outputs import PolicyOutput
from agents.common.optimization import OnPolicyOptimizationSettings
from agents.common.networks import build_actor, build_critic, resolve_network_config, model_spec
from agents.common.checkpoints import (
    save_checkpoint, load_for_evaluation, initialize_from_checkpoint, resume_training,
)
from utils.torch_io import resolve_device


class PPOPolicy(OnPolicyOptimizationSettings):
    """Actor/critic state shared by TorchRL training and checkpoint evaluation."""

    algorithm = "ppo"
    implementation = "torchrl.clip_ppo.v1"

    def __init__(
        self,
        obs_dim: int,
        action_low: np.ndarray,
        action_high: np.ndarray,
        params: Dict,
        *, training: bool = False,
    ) -> None:
        self.hierarchical = params.get("hierarchical")
        self.agent_ids = list(params.get("_agent_ids", ["policy"]))
        from agents.common.lora import resolve_lora_config
        self.lora_config = resolve_lora_config(params.get("lora"))
        if self.lora_config and (self.lora_config["mode"] != "shared" or len(self.agent_ids) != 1):
            raise ValueError("PPO LoRA requires one policy agent and mode=shared")
        self._lora_ready = self.lora_config is None
        self.source_checkpoint = None
        self.obs_dim = obs_dim
        self.action_low = np.asarray(action_low, dtype=np.float32)
        self.action_high = np.asarray(action_high, dtype=np.float32)
        self.action_dim = len(self.action_low)
        self.action_contract = dict(params.get("_action_contract", {"speed_control": "direct"}))
        self.physics_contract = params.get("_physics_contract")
        self.observation_contract = params.get("_observation_contract")

        # Hyperparameters (merged from training_defaults + scenario params)
        self.configure_optimization(params)
        self.gamma = float(params.get("gamma", 0.99))
        self.gae_lambda = float(params.get("gae_lambda", 0.95))
        self.clip_range = float(params.get("clip_range", 0.2))
        self.ent_coef = float(params.get("ent_coef", 0.01))
        self.entropy_objective = None
        self.vf_coef = float(params.get("vf_coef", 0.5))
        self.max_grad_norm = float(params.get("max_grad_norm", 0.5))
        self.n_steps = int(params.get("n_steps", 2048))
        self.n_epochs = int(params.get("n_epochs", 10))
        self.batch_size = int(params.get("batch_size", 64))
        self.min_rollout_steps = int(params.get("min_rollout_steps", 1))
        if self.min_rollout_steps < 1:
            raise ValueError("min_rollout_steps must be positive")
        self.network_config = resolve_network_config(params, default_hidden_dims=[64, 64])
        self.actor_hidden_dims = model_spec(self.network_config, "actor").get("hidden_dims", [])
        self.critic_hidden_dims = model_spec(self.network_config, "critic").get("hidden_dims", [])
        self.activation = model_spec(self.network_config, "actor")["activation"]

        device_str = str(params.get("device", "cpu"))
        self.device = resolve_device([device_str])

        if self.hierarchical:
            if self.hierarchical["gamma"] != self.gamma:
                raise ValueError("HL and macro-task must use the same LL gamma")
            if self.lora_config:
                raise ValueError("HL PPO cannot adapt the frozen driving skills")
            from hierarchical.policy import CategoricalActor
            from hierarchical.composition import CompositionActor, hierarchical_action_spec, inference_settings
            from hierarchical import validate_entropy_settings
            composition = self.hierarchical.get("composition", {})
            n_skills = len(self.hierarchical["bank"]["skills"])
            layers = tuple(entry["layer"] for entry in (self.observation_contract or {}).get("residual_layers", ()))
            distribution = hierarchical_action_spec(self.hierarchical, layers=layers, n_skills=n_skills)
            if entropy := validate_entropy_settings(self.hierarchical):
                routing = float(entropy.get("routing_entropy_coef", self.ent_coef))
                duration_coef = float(entropy.get("duration_entropy_coef", self.ent_coef))
                normalize = entropy.get("normalize_layer_entropy", False)
                if routing != self.ent_coef or duration_coef != self.ent_coef or normalize:
                    self.entropy_objective = {
                        "routing_entropy_coef": routing,
                        **({"duration_entropy_coef": duration_coef} if distribution.durations else {}),
                        "normalize_layer_entropy": normalize,
                        "routing_entropy_divisor": len(distribution.layers) if normalize else 1,
                        "convention": "independent_policy_entropy_v1",
                    }
            if distribution.layerwise and (distribution.action_dim != self.action_dim
                    or distribution.layout != self.observation_contract.get("composition_layout")
                    or distribution.layout != self.action_contract.get("composition_layout")):
                raise ValueError("Layer-wise learner action and observation layouts must match the frozen bank")
            if distribution.durations and (distribution.action_dim != self.action_dim
                    or distribution.duration_layout != self.observation_contract.get("duration")
                    or distribution.duration_layout != self.action_contract.get("duration")):
                raise ValueError("Learner action and observation contracts must match the requested duration layout")
            self.actor = (CategoricalActor(obs_dim, n_skills, self.network_config,
                                           spec=distribution if distribution.durations else None)
                          if distribution.categorical else CompositionActor(
                              obs_dim, n_skills, self.network_config, composition, spec=distribution)).to(self.device)
            # References and hashes only: the task owns the frozen actors.
            from hierarchical.bank import PROJECT_ROOT
            from agents.common.checkpoints import checkpoint_sha256
            from pathlib import Path
            duration = ({"duration": distribution.duration_layout} if distribution.durations
                        else {"interval": self.hierarchical["interval"]})
            self.hierarchy_contract = {**duration, "gamma_ll": self.gamma, "lambda_ll": self.gae_lambda,
                "discount_convention": "gamma_ll**k; trace=(gamma_ll*lambda_ll)**k",
                "skills": [{**entry, "sha256": checkpoint_sha256(
                    Path(entry["checkpoint"]) if Path(entry["checkpoint"]).is_absolute()
                    else PROJECT_ROOT / entry["checkpoint"])} for entry in self.hierarchical["bank"]["skills"]]}
            for entry in self.hierarchy_contract["skills"]:
                expected = self.hierarchical["bank"]["skills"][entry["id"]].get("sha256")
                if expected and expected != entry["sha256"]:
                    raise ValueError(f"Skill {entry['name']}: checkpoint content hash changed")
            if not distribution.categorical or distribution.durations:
                self.composition_inference = inference_settings(composition)
                self._inference_rng = None
            if not distribution.categorical:
                self.hierarchy_contract["composition"] = {
                    **{key: value for key, value in composition.items()
                       if not key.startswith("inference_") and key not in ("influence_every", "granularity")},
                    **distribution.contract,
                }
                self.hierarchy_contract["sampled_action"] = distribution.sampled_action
                self.hierarchy_contract["initialization"] = self.actor.initialization
                self.hierarchy_contract["entropy_convention"] = distribution.entropy_convention
                if distribution.backend == "shared_residual":
                    self.hierarchy_contract["residual_layers"] = self.observation_contract["residual_layers"]
                if distribution.layerwise:
                    self.hierarchy_contract["composition_layout"] = distribution.layout
        else:
            self.actor = build_actor(
                obs_dim, self.action_dim, self.network_config,
                log_std_init=float(params.get("log_std_init", 0.0)),
                observation_contract=self.observation_contract,
            ).to(self.device)
        self.critic = build_critic(obs_dim, self.network_config,
                                   observation_contract=None if self.hierarchical else self.observation_contract).to(self.device)
        # Initialize the critic before adapters to preserve seeded controls.
        self.lora_contract = None
        if self.lora_config is not None:
            from agents.common.networks import route_actor
            self.actor = route_actor(self.actor, self.agent_ids, lora_config=self.lora_config).to(self.device)
            self.lora_contract = {
                "version": 1, **self.lora_config, **self.actor.adaptation_contract(),
                "target_layers": self.actor.target_layers,
                "agent_to_adapter": {aid: 0 for aid in self.agent_ids},
            }
        from agents.common.compilation import configure_compilation
        configure_compilation(self, params.get("compile_networks", False))
        self.build_optimizer((*self.actor.parameters(), *self.critic.parameters()), training=training)

    def _require_lora_source(self):
        if not self._lora_ready:
            raise ValueError("LoRA requires a pretrained PPO source or matching PPO LoRA checkpoint before use")

    @torch.no_grad()
    def value_batch(self, observations: np.ndarray) -> np.ndarray:
        obs = torch.as_tensor(observations, dtype=torch.float32, device=self.device)
        return self.critic(obs).cpu().numpy()

    def value(self, observation: np.ndarray) -> float:
        return float(self.value_batch(np.asarray(observation)[None])[0])

    @torch.no_grad()
    def predict(self, obs: np.ndarray) -> np.ndarray:
        """Return a deterministic evaluation action without evaluating the critic."""
        self._require_lora_source()
        obs_t = torch.as_tensor(np.asarray(obs)[None], dtype=torch.float32, device=self.device)
        actions, _ = self.actor.get_action(obs_t, deterministic=True)
        return actions[0].cpu().numpy()

    @torch.no_grad()
    def act(
        self, obs: np.ndarray, deterministic: bool = False
    ) -> Tuple[np.ndarray, float, float]:
        """Sample action from policy.

        Returns:
            (action_normalized, log_prob, value)
            action_normalized is in [-1, 1] — caller denormalizes for env.step()
        """
        actions, log_probs, values = self.act_batch(np.asarray(obs)[None], deterministic)
        return actions[0], float(log_probs[0]), float(values[0])

    @torch.no_grad()
    def sample_batch(self, observations: np.ndarray, deterministic: bool = False):
        self._require_lora_source()
        obs_t = torch.as_tensor(observations, dtype=torch.float32, device=self.device)
        actions, log_probs, raw_actions = self.actor.get_action(
            obs_t, deterministic=deterministic, return_raw=True
        )
        values = self.critic(obs_t)
        # One device-to-host transfer for all environments and policy outputs.
        outputs = torch.cat((actions, raw_actions, log_probs[:, None], values[:, None]), dim=1).cpu().numpy()
        return self._unpack_sample_batch(outputs)

    def _unpack_sample_batch(self, outputs):
        actions = outputs[:, :self.action_dim]
        raw = outputs[:, self.action_dim:2 * self.action_dim].copy()
        if getattr(self.actor, "categorical", False):
            actions = actions.astype(np.int64)
            if getattr(getattr(self.actor, "spec", None), "durations", ()):
                raw = raw.astype(np.int64)
        return PolicyOutput(actions, outputs[:, -2], raw, outputs[:, -1])

    def act_batch(self, observations, deterministic=False):
        output = self.sample_batch(observations, deterministic)
        return output.actions, output.log_probs, output.values

    def begin_evaluation_episode(self, seed):
        if getattr(self, "composition_inference", {}).get("strategy", "representative") == "representative":
            self._inference_rng = None
            return None
        namespace = np.random.SeedSequence([int(seed), 0x4832494E])
        inference_seed = int(namespace.generate_state(1, dtype=np.uint64)[0])
        self._inference_rng = torch.Generator(device=self.device).manual_seed(inference_seed)
        return inference_seed

    def evaluation_actions(self, agent_ids, observations):
        if len(agent_ids) != 1:
            raise ValueError("PPO inference requires one active policy agent")
        aid = agent_ids[0]
        categorical = getattr(self.actor, "categorical", False)
        if self.hierarchical and (not categorical or getattr(getattr(self.actor, "spec", None), "durations", ())):
            from contextlib import nullcontext
            from hierarchical.composition import CompositionExecution, execution_coefficients
            from training.runtime import use_inference_rng

            if self.composition_inference["strategy"] != "representative" and self._inference_rng is None:
                raise RuntimeError("Stochastic composition inference requires an evaluation episode seed")
            obs = torch.as_tensor(np.asarray(observations[aid])[None], dtype=torch.float32, device=self.device)
            with use_inference_rng(self._inference_rng) if self._inference_rng is not None else nullcontext():
                routing, duration, entropy = self.actor.inference_action(
                    obs, split_entropy=True, **self.composition_inference)
            execution = ({"skill": int(routing[0])} if categorical else
                         {"coefficients": execution_coefficients(routing[0].cpu().numpy(), self.actor.spec)})
            if entropy is not None:
                routing_entropy, duration_entropy = entropy
                entropies = torch.stack((routing_entropy[0], duration_entropy[0],
                                         (routing_entropy + duration_entropy)[0])).cpu().tolist()
                execution.update(duration_index=int(duration[0]), routing_entropy=entropies[0],
                                 duration_policy_entropy=entropies[1], joint_entropy=entropies[2])
            return {aid: CompositionExecution(**execution)}
        return {aid: self.predict(observations[aid])}

    save_checkpoint = save_checkpoint
    load_for_evaluation = load_for_evaluation
    initialize_from_checkpoint = initialize_from_checkpoint
    resume_training = resume_training
