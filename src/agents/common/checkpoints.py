"""Versioned model checkpoints and explicit evaluation and recovery."""
from pathlib import Path
import hashlib
import random

import numpy as np
import torch
import torchrl

from utils.torch_io import atomic_save, safe_load, validate_checkpoint_compatibility

SCHEMA_VERSION = 1
FORMAT = "marl_race"
RESUME_BOUNDARY = "completed_update_fresh_episode"


def _plain(value):
    """Keep the payload within weights_only's tensors and primitive containers."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, np.ndarray):
        return torch.tensor(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_plain(item) for item in value)
    if type(value) in (str, int, float, bool, type(None)):
        return value
    raise TypeError(f"Unsupported checkpoint value: {type(value).__name__}")


def policy_metadata(policy):
    from agents.common.networks import model_spec
    from agents.common.observations import observation_segments

    algorithm = policy.algorithm
    ids = list(policy.agent_ids)
    observations = dict.fromkeys(ids, policy.observation_contract)
    dims = dict.fromkeys(ids, policy.obs_dim)
    encoders = {role: model_spec(policy.network_config, role)["encoder"]["type"]
                for role in ("actor", "critic")}
    convolutional = any(kind != "identity" for kind in encoders.values())
    segments = ({"actor": ({aid: observation_segments(observations[aid], dims[aid]) for aid in ids}
                           if encoders["actor"] != "identity" else None),
                 "critic": (observation_segments(policy.observation_contract, policy.obs_dim)
                            if encoders["critic"] != "identity" else None)} if convolutional else {})
    return {
        "algorithm": algorithm,
        "implementation": policy.implementation,
        "network": dict(policy.network_config),
        "structure": {
            "encoder": encoders if convolutional else "identity",
            **({"observation_segments": segments} if convolutional else {}),
            "distribution": "squashed_gaussian_pre_tanh_v1",
            "actor_mode": "independent",
            "critic_mode": "local_observation",
            "agent_ids": ids, "groups": {"agents": ids},
            "routing": {aid: i for i, aid in enumerate(ids)},
        },
        "contracts": {
            "observations": {aid: {"dim": dims[aid], "contract": observations[aid]} for aid in ids},
            "actions": {"dim": policy.action_dim, "low": policy.action_low, "high": policy.action_high,
                        "contract": policy.action_contract},
            "physics": policy.physics_contract,
            "global_state": None,
        },
        # Keep these schema v1 fields so earlier plain PPO checkpoints load.
        "adaptation": {"method": "scratch", "lora": None, "source_checkpoint": None},
        "versions": {"torch": str(torch.__version__), "torchrl": str(torchrl.__version__)},
    }


def save_checkpoint(policy, path, *, provenance=None, configuration=None, training_state=None,
                    progress=None, selection=None):
    metadata = policy_metadata(policy)
    provenance = dict(provenance or {})
    metadata.update(provenance=provenance, configuration=configuration or {},
                    progress=progress or {}, selection=selection)
    payload = {"format": FORMAT, "schema_version": SCHEMA_VERSION, "metadata": metadata,
               "models": {"actor": policy.actor.state_dict(), "critic": policy.critic.state_dict()},
               "training": training_state}
    atomic_save(_plain(payload), path)


def checkpoint_sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_checkpoint(path):
    with Path(path).open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
        handle.seek(0)
        checkpoint = safe_load(handle, map_location="cpu")
    _validate_schema(checkpoint)
    checkpoint["_identity"] = {"path": str(Path(path).resolve()), "sha256": digest}
    return checkpoint


def _validate_schema(checkpoint):
    if not isinstance(checkpoint, dict) or checkpoint.get("format") != FORMAT:
        raise ValueError("Unsupported checkpoint format; historical checkpoints must be retrained")
    if type(checkpoint.get("schema_version")) is not int or checkpoint["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"Unsupported checkpoint schema version: {checkpoint.get('schema_version')!r}")
    for section in ("metadata", "models"):
        if not isinstance(checkpoint.get(section), dict):
            raise ValueError(f"Checkpoint missing {section} section")
    required = {"algorithm", "implementation", "network", "structure", "contracts", "adaptation",
                "versions", "provenance", "configuration", "progress", "selection"}
    if not required <= checkpoint["metadata"].keys() or not {"actor", "critic"} <= checkpoint["models"].keys():
        raise ValueError("Checkpoint missing required model metadata or state")
    if "training" not in checkpoint:
        raise ValueError("Checkpoint missing training section (use null for model-only checkpoints)")


def _payload(source):
    if isinstance(source, (str, Path)):
        return read_checkpoint(source)
    _validate_schema(source)
    return source


def _validate_models(policy, checkpoint, *, critic=False):
    expected = _plain(policy_metadata(policy))
    stored = checkpoint["metadata"]
    validate_checkpoint_compatibility(stored, {key: expected[key] for key in (
        "algorithm", "implementation", "network", "structure", "contracts")})
    validate_checkpoint_compatibility(stored["adaptation"], {"lora": expected["adaptation"]["lora"]})
    states = [("actor", checkpoint["models"]["actor"], policy.actor.state_dict())]
    if critic:
        states.append(("critic", checkpoint["models"]["critic"], policy.critic.state_dict()))
    validate_checkpoint_compatibility(checkpoint, {}, states=states)


def load_for_evaluation(policy, source):
    checkpoint = _payload(source)
    _validate_models(policy, checkpoint)
    policy.actor.load_state_dict(checkpoint["models"]["actor"], strict=True)
    policy.actor.eval()
    return checkpoint["metadata"]


def capture_rng(cuda_device=None):
    numpy = np.random.get_state()
    return {"python": random.getstate(), "numpy": {"generator": numpy[0],
            "keys": torch.tensor(numpy[1].astype(np.int64)), "position": numpy[2],
            "has_gauss": numpy[3], "cached_gaussian": numpy[4]},
            "torch": torch.random.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if cuda_device is None and torch.cuda.is_initialized() else [],
            **({"cuda_local": {"device": torch.device(cuda_device).index,
                               "state": torch.cuda.get_rng_state(cuda_device)}}
               if cuda_device is not None and torch.device(cuda_device).type == "cuda" else {})}


def restore_rng(state):
    numpy = state["numpy"]
    random.setstate(state["python"])
    np.random.set_state((numpy["generator"], numpy["keys"].numpy().astype(np.uint32),
                         numpy["position"], numpy["has_gauss"], numpy["cached_gaussian"]))
    torch.random.set_rng_state(state["torch"].cpu())
    if "cuda_local" in state:
        local = state["cuda_local"]
        if not torch.cuda.is_available() or torch.cuda.current_device() != local["device"]:
            raise ValueError("Resume requires the checkpoint rank's local CUDA device")
        torch.cuda.set_rng_state(local["state"], local["device"])
    if state["cuda"]:
        if not torch.cuda.is_available() or len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("Resume requires the checkpoint's CUDA RNG device topology")
        torch.cuda.set_rng_state_all(state["cuda"])


def optimization_contract(policy):
    names = ("lr", "lr_end", "lr_schedule", "target_kl", "gamma", "gae_lambda", "clip_range",
             "ent_coef", "vf_coef", "max_grad_norm", "n_steps", "n_epochs", "batch_size",
             "optimizer_name", "optimizer_kwargs", "scheduler_kwargs", "scheduler_clock", "loss", "critic_loss")
    return {**{key: getattr(policy, key) for key in names},
            "min_rollout_steps": getattr(policy, "min_rollout_steps", 1)}


def _resume_optimization_contract(state):
    """Interpret original v1 contracts as hardcoded Adam/L2, constant or linear.

    Partially populated new contracts are rejected, rather than defaulted.
    Transfer/model-only loading does not compare training optimization settings.
    """
    from agents.common.optimization import resolve_optimizer

    stored = state.get("optimization_contract")
    if not isinstance(stored, dict):
        raise ValueError("Checkpoint missing optimization_contract")
    added = {"optimizer_name", "optimizer_kwargs", "scheduler_kwargs", "scheduler_clock", "loss", "critic_loss"}
    present = added & stored.keys()
    legacy = not present
    if present and present != added:
        raise ValueError("Checkpoint has an incomplete optimization_contract")
    if legacy:
        if stored.get("lr_schedule") not in {"constant", "linear"}:
            raise ValueError("Legacy checkpoint schedule cannot be unambiguously interpreted")
        name, kwargs = resolve_optimizer()
        stored = {**stored, "optimizer_name": name, "optimizer_kwargs": kwargs,
                  "scheduler_kwargs": {}, "scheduler_clock": "training_budget_progress",
                  "loss": "clip_ppo", "critic_loss": "l2"}
    return stored, legacy


def resume_training(policy, path):
    checkpoint = _payload(path)
    state = checkpoint["training"]
    if not isinstance(state, dict) or state.get("boundary") != RESUME_BOUNDARY:
        raise ValueError("Checkpoint is model-only or has an unsupported resume boundary; use latest.pt")
    _validate_models(policy, checkpoint, critic=True)
    contract, legacy = _resume_optimization_contract(state)
    validate_checkpoint_compatibility({"optimization_contract": contract}, {
        "optimization_contract": optimization_contract(policy)})
    validate_checkpoint_compatibility(checkpoint["metadata"]["versions"], policy_metadata(policy)["versions"])
    if policy.optimizer is None:
        raise ValueError("Training resume requires a training learner")
    required = {"optimizer", "schedule_progress", "progress", "budget", "rng", "hooks", "recovery_seed"}
    if not required <= state.keys():
        raise ValueError("Checkpoint missing required recovery state")
    if not legacy and "scheduler" not in state:
        raise ValueError("Checkpoint missing required scheduler recovery state")
    scheduler_state = state.get("scheduler")
    if policy.scheduler is not None:
        if not isinstance(scheduler_state, dict) or set(scheduler_state) != set(policy.scheduler.state_dict()):
            raise ValueError("Checkpoint missing or incompatible native scheduler state")
        validate_checkpoint_compatibility(scheduler_state, {
            key: value for key, value in policy.scheduler_kwargs.items()})
        rates = [group["lr"] for group in state["optimizer"]["param_groups"]]
        validate_checkpoint_compatibility(scheduler_state, {"_last_lr": rates, "base_lrs": [policy.lr]})
    elif scheduler_state is not None:
        raise ValueError("Checkpoint has unexpected scheduler state")
    groups = state["optimizer"].get("param_groups", [])
    if len(groups) != len(policy.optimizer.param_groups) or any(
            len(stored.get("params", [])) != len(current["params"])
            for stored, current in zip(groups, policy.optimizer.param_groups)):
        raise ValueError("Checkpoint optimizer parameter ownership differs from the configured trainable parameters")
    policy.actor.load_state_dict(checkpoint["models"]["actor"], strict=True)
    policy.critic.load_state_dict(checkpoint["models"]["critic"], strict=True)
    policy.optimizer.load_state_dict(state["optimizer"])
    if policy.scheduler is not None:
        policy.scheduler.load_state_dict(scheduler_state)
    policy.set_training_progress(state["schedule_progress"])
    # Restore RNG after task/collector construction, which may consume draws.
    return state, checkpoint["metadata"]
