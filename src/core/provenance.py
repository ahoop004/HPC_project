"""Local run provenance shared by checkpoints, metrics, and datasets."""
from __future__ import annotations

import hashlib
import json
import subprocess
import os
import platform
from importlib.metadata import version
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping

import yaml

from core.map_selection import resolve_bundle_yaml
from utils.map_loader import resolve_map_asset_paths
from utils.cpu_affinity import cpu_placement, slurm_allocation


PROVENANCE_VERSION = "1.1"


def learner_parameter_counts(policy):
    """Extend native accounting for reporting across independent actor banks."""
    from agents.common.lora import parameter_accounting
    counts = parameter_accounting(policy)
    actors = getattr(policy.actor, "actors", None)
    if actors is not None:
        neighbors = [getattr(actor.encoder, "neighbors", None) for actor in actors.values()]
        counts["neighbor_encoder_trainable"] = sum(
            p.numel() for branch in neighbors if branch is not None
            for p in branch.parameters() if p.requires_grad)
        counts["exploration_trainable"] = sum(
            p.numel() for actor in actors.values() for name, p in actor.named_parameters()
            if p.requires_grad and name == "log_std")
    counts["learner_trainable"] = counts["actor_trainable"] + counts["critic_trainable"]
    critic = policy.critic
    counts["learner_total"] = counts["actor_total"] + (sum(p.numel() for p in critic.parameters()) if critic is not None else 0)
    counts["learner_frozen"] = counts["learner_total"] - counts["learner_trainable"]
    bank = getattr(policy, "frozen_bank_accounting", None)
    if bank:
        counts["frozen_skill_bank_total"] = bank["parameters"]
        counts["frozen_skill_bank_tensor_bytes"] = bank["tensor_bytes"]
        counts["total_with_frozen_skill_bank"] = counts["actor_total"] + counts["critic_trainable"] + bank["parameters"]
    return counts


def physics_contract(environment: Mapping[str, Any]) -> dict | None:
    """Strict nonlinear physics identity; legacy dynamics have no nonlinear contract."""
    params = environment.get("vehicle_params", environment.get("params", {})) or {}
    if params.get("model", "legacy_st") == "legacy_st":
        return None
    from physics.dynamic_models import validate_vehicle_params
    from env.friction import validate_friction_protocol
    friction = validate_friction_protocol(environment.get("friction"), nonlinear=True)
    return {
        "version": 1,
        "vehicle_params": validate_vehicle_params(params),
        "state_layout": ["x", "y", "psi", "vx", "vy", "r", "delta", "omega"],
        "action_units": ["rad", "rad/s"],
        "timestep": float(environment.get("timestep", .01)),
        "action_repeat": int(environment.get("action_repeat", 1)),
        **({"friction_protocol": friction} if friction is not None else {}),
    }


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _canonical_config_hash(config: Mapping[str, Any]) -> str:
    payload = json.dumps(
        config,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return _sha256_bytes(payload)


def _configured_bundles(environment: Mapping[str, Any]) -> Iterable[str]:
    bundles: set[str] = set()
    for key in ("maps", "map_bundles", "map_bundles_train", "map_bundles_eval"):
        value = environment.get(key)
        if isinstance(value, str):
            bundles.add(value)
        elif isinstance(value, (list, tuple)):
            bundles.update(str(item) for item in value)
    for key in ("map", "map_bundle"):
        value = environment.get(key)
        if isinstance(value, str):
            bundles.add(value)
    if not bundles and environment.get("map_yaml"):
        bundles.add(str(environment["map_yaml"]))
    return sorted(bundle for bundle in bundles if bundle)


def collect_map_protocols(environment: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Hash configured YAML, images, centerlines and walls once at startup."""
    map_root = Path(str(environment.get("map_dir") or environment.get("map_root") or "maps"))
    if not map_root.is_absolute():
        map_root = (Path.cwd() / map_root).resolve()

    protocols: Dict[str, Dict[str, Any]] = {}
    hashes = {}
    def asset_hash(path):
        path = path.resolve()
        if path not in hashes:
            hashes[path] = _sha256_bytes(path.read_bytes()) if path.is_file() else None
        return {"path": str(path), "sha256": hashes[path]}
    for bundle in _configured_bundles(environment):
        try:
            yaml_path = resolve_bundle_yaml(map_root, bundle)
        except FileNotFoundError:
            continue
        yaml_bytes = yaml_path.read_bytes()
        metadata = yaml.safe_load(yaml_bytes) or {}
        finish = (metadata.get("annotations") or {}).get("finish_line", {})
        protocols[bundle] = {
            "yaml_path": str(yaml_path),
            "yaml_sha256": _sha256_bytes(yaml_bytes),
            "finish_line_version": int(finish.get("version", 1)),
            "assets": {name: asset_hash(path) for name, path in
                       resolve_map_asset_paths(map_root, yaml_path, metadata, environment).items()},
        }
    return protocols


EXPERIMENT_SOURCE_PATHS = ("src", "configs", "scenarios", "scripts", "run.py",
                           "Dockerfile", ".dockerignore", "pyproject.toml", "requirements.txt")


def source_revision(repo_root: Path, *, require_clean=False) -> dict:
    """Prefer the checkout; use the immutable image's revision file without Git."""
    if not (repo_root / ".git").exists():
        marker = repo_root / ".marl-revision"
        if marker.is_file():
            revision = marker.read_text().strip()
            if len(revision) in (40, 64) and all(c in "0123456789abcdef" for c in revision):
                return {"commit": revision, "dirty": False}
            raise ValueError("Invalid packaged application revision")
        if require_clean:
            raise ValueError("A clean Git checkout or packaged application revision is required")
        return {"commit": None, "dirty": None}

    def git(*args):
        return subprocess.check_output(
            ["git", *args], cwd=repo_root, text=True, stderr=subprocess.PIPE).strip()

    paths = ("--", *EXPERIMENT_SOURCE_PATHS) if require_clean else ()
    try:
        commit = git("rev-parse", "HEAD")
        dirty = bool(git("status", "--porcelain", "--untracked-files=all", *paths))
    except (OSError, subprocess.CalledProcessError):
        if require_clean:
            raise
        return {"commit": None, "dirty": None}
    if require_clean and dirty:
        raise ValueError("Uncommitted experiment source/configuration; use a reviewed, clean source revision")
    return {"commit": commit, "dirty": dirty}


def build_run_provenance(
    scenario: Mapping[str, Any],
    *,
    scenario_path: str | Path,
    run_id: str,
    algorithm: str,
    trainable_agents: Iterable[str],
    observation_contracts=None,
    devices=None,
) -> Dict[str, Any]:
    """Build one JSON-safe provenance block after CLI overrides are applied."""
    source = Path(scenario_path).expanduser().resolve()
    environment = scenario.get("environment", {}) or {}
    experiment = scenario.get("experiment", {}) or {}
    likelihood, entropy = "stored_pre_tanh_v1", "squashed_gaussian_quadrature32_v1"
    hierarchy = scenario.get("hierarchical", {})
    from hierarchical import high_level_reward_contract

    high_level_reward = high_level_reward_contract(hierarchy)
    if hierarchy.get("enabled", False):
        from hierarchical.composition import hierarchical_action_spec
        distribution = hierarchical_action_spec(hierarchy)
        likelihood, entropy = distribution.likelihood, distribution.entropy
    repo_root = Path(__file__).resolve().parents[2]
    from physics.collision_models import GEOMETRY_COLLISION_VERSION, SWEPT_COLLISION_VERSION
    from physics.laser_models import MAP_LIDAR_VERSION
    import torch
    trainable_agents = list(trainable_agents)
    if devices is None:
        defaults = scenario.get("training_defaults", {})
        devices = [defaults.get("device", "cpu"), defaults.get("collection_device")]
        devices.extend(cfg.get("params", {}).get("device")
                       for cfg in scenario.get("agents", {}).values())
    inspect_cuda = any(str(device).startswith("cuda") or device == "gpu" for device in devices)
    cuda_available = torch.cuda.is_available() if inspect_cuda else None
    resources = {**cpu_placement(), "slurm": slurm_allocation()}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, value = line.split(":", 1)
            if key in {"MemTotal", "MemAvailable"}:
                resources[key + "_bytes"] = int(value.split()[0]) * 1024
        for name in ("cpu.max", "memory.max"):
            resources["cgroup_" + name.replace(".", "_")] = Path("/sys/fs/cgroup", name).read_text().strip()
    except OSError:
        pass
    return {
        "version": PROVENANCE_VERSION,
        **({"high_level_reward": high_level_reward} if high_level_reward else {}),
        "physics_contract": physics_contract(environment),
        "observation_contracts": observation_contracts or {
            aid: scenario.get("agents", {}).get(aid, {}).get("observation", {}) for aid in trainable_agents},
        "runtime": {
            "python": platform.python_version(), "platform": platform.platform(),
            "container_digest": os.getenv("MARL_CONTAINER_DIGEST"), "execution_runtime": os.getenv("MARL_RUNTIME"),
            "machine": platform.machine(), "processor": platform.processor(), "cpu_count": os.cpu_count(),
            "resources": resources,
            "packages": {name: version(name) for name in ("torch", "torchrl", "tensordict", "numba")},
            "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
            "cuda": {"inspected": inspect_cuda, "available": cuda_available, "runtime": torch.version.cuda,
                "cudnn": torch.backends.cudnn.version() if inspect_cuda else None, "devices": [
                    {"index": index, "name": torch.cuda.get_device_name(index),
                     "capability": list(torch.cuda.get_device_capability(index)),
                     "total_memory": torch.cuda.get_device_properties(index).total_memory}
                    for index in range(torch.cuda.device_count() if cuda_available else 0)]},
        },
        "behavior_contracts": {
            "vehicle_geometry_collision": GEOMETRY_COLLISION_VERSION,
            "swept_collision": SWEPT_COLLISION_VERSION,
            "map_lidar": MAP_LIDAR_VERSION,
            "fixed_opponent_episode_reset": "1.0",
            "seeded_map_schedule": "1.0",
            "evaluation_action_repeat_boundary": "1.0",
            "net_finish_line_crossings": "2.0",
            "resolved_simulation_state": "2.0",
            "completion_progress_finish_time_selection": "1.0",
            "policy_likelihood": likelihood,
            "policy_entropy": entropy,
            "ppo_fragment_pooling": "1.0",
        },
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "algorithm": algorithm,
        "scenario_name": experiment.get("name"),
        "scenario_path": str(source),
        "scenario_source_sha256": _sha256_bytes(source.read_bytes()),
        "resolved_config_sha256": _canonical_config_hash(scenario),
        "seed": experiment.get("seed"),
        "trainable_agents": trainable_agents,
        "target_laps": environment.get("target_laps", 1),
        "max_steps": environment.get("max_steps"),
        "training_total_steps": experiment.get("total_steps"),
        "track_limits": environment.get("track_limits"),
        "episode_termination": environment.get("episode_termination"),
        "map_split": {
            "train": list(environment.get("map_bundles_train") or []),
            "eval": list(environment.get("map_bundles_eval") or []),
        },
        "map_protocols": collect_map_protocols(environment),
        "git": source_revision(repo_root),
    }


def provenance_mismatches(
    stored: Mapping[str, Any],
    current: Mapping[str, Any],
) -> list[str]:
    """Describe experiment provenance differences; model contracts validate separately."""
    mismatches: list[str] = []
    for key in ("algorithm", "scenario_source_sha256", "resolved_config_sha256", "behavior_contracts"):
        if stored.get(key) != current.get(key):
            mismatches.append(
                f"{key}: checkpoint={stored.get(key)!r}, current={current.get(key)!r}"
            )

    def map_hashes(value: Any) -> Dict[str, Any]:
        if not isinstance(value, Mapping):
            return {}
        return {
            str(name): {"yaml": details.get("yaml_sha256"),
                        "assets": {key: asset.get("sha256") for key, asset in details.get("assets", {}).items()}}
            for name, details in value.items()
            if isinstance(details, Mapping)
        }

    if map_hashes(stored.get("map_protocols")) != map_hashes(current.get("map_protocols")):
        mismatches.append("map_protocols: configured map names, YAML or geometry hashes differ")
    return mismatches


class PhysicsEpisodeLog:
    """One shared grip record per episode, without changing transition arrays."""

    def __init__(self, output_dir) -> None:
        self.path = Path(output_dir) / 'physics_episodes.jsonl'
        self._seen = {}

    def write(self, episode_id, map_id, physics) -> None:
        if physics is None:
            return
        payload = {'episode_id': episode_id, 'map_id': map_id, 'physics': physics}
        serialized = json.dumps(payload, sort_keys=True, allow_nan=False)
        previous = self._seen.get(episode_id)
        if previous is not None:
            if previous != serialized:
                raise ValueError('Physics changed within an episode or episode identity was reused')
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open('a', encoding='utf-8') as handle:
            handle.write(serialized + '\n')
        self._seen[episode_id] = serialized
