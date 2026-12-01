"""Resolve and check the effective PPO workload before launch."""
import hashlib
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import platform

from application.cli import apply_cli_overrides, parse_args
from application.configuration import validate_experiment_scenario
from core.provenance import collect_map_protocols
from core.scenario import load_and_expand_scenario


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def software():
    import torch

    versions = {"python": platform.python_version()}
    for name in ("torch", "torchrl", "tensordict", "ray", "numba", "numpy"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return {"versions": versions, "cuda_build": torch.version.cuda}


def workload(spec, *, enforce=True):
    """Hash the science and optimization settings, excluding execution layout."""
    args = parse_args(["--scenario", spec["scenario"], "--total-steps", str(spec["steps"]),
                       "--seed", str(spec["seeds"][0]), *spec["overrides"]])
    config = apply_cli_overrides(load_and_expand_scenario(
        args.scenario, overrides=args.overrides), args)
    validate_experiment_scenario(config)
    maps = config["maps"]
    if any(maps[key] != ["circle_map"] for key in ("available", "train", "selection", "final_test")):
        raise ValueError("The benchmark requires the circle-track splits")
    environment = dict(config["environment"])
    assets = collect_map_protocols(environment)
    if set(assets) != {"circle_map"} or len(assets["circle_map"].get("assets", {})) < 3:
        raise ValueError("Circle-track geometry files did not resolve")
    map_identity = {role: value["sha256"] for role, value in assets["circle_map"]["assets"].items()}
    environment.pop("map_dir")
    experiment = config["experiment"]
    params = config["training_defaults"]
    workers, envs = experiment["parallel_envs"], experiment["envs_per_worker"]
    frames, update, batch = (params[key] for key in ("frames_per_batch", "n_steps", "batch_size"))
    if frames < 1 or batch < 1 or update < 1 or params["n_epochs"] < 1:
        raise ValueError("Batch sizes and optimization epochs must be positive")
    if frames % (workers * envs) or update % frames or update % batch or spec["steps"] % update:
        raise ValueError("Budget, rollout, minibatch and collector layout must divide exactly")
    if not all(map_identity.values()):
        raise ValueError("Circle-track geometry has missing assets")
    map_identity["yaml"] = assets["circle_map"]["yaml_sha256"]
    layout = spec.get("layout")
    if layout and layout != {"workers": workers, "envs_per_worker": envs, "frames": frames,
                             "rollout": update, "process": experiment.get("force_process", False)}:
        raise ValueError("Resource layout differs from the effective trainer configuration")
    if params["device"] != ("cuda" if spec["resources"]["gpu"] else "cpu"):
        raise ValueError("Learner device differs from the trial's GPU reservation")
    if params["collection_device"] != "cpu" or experiment["torch_threads"] != 1:
        raise ValueError("Use CPU collection and one learner CPU thread")
    if experiment.get("stop_after_steps") is not None or params["target_kl"] is not None:
        raise ValueError("Early stopping is incompatible with measured fixed-workload trials")
    contract = digest({
        "environment": environment, "map_assets": map_identity, "agents": config["agents"],
        "network": config["network"], "algorithm": config["algorithm"],
        "params": {key: value for key, value in params.items() if key != "device"},
        "budget": spec["steps"], "schedule_steps": experiment.get("schedule_steps"),
        "warmup": experiment.get("profiling_warmup_updates", 1),
        "profiling": {key: experiment.get(key, False) for key in (
            "measure_stages", "measure_services", "measure_cuda_sync", "profiling_detail_samples")},
        "evaluation": config["evaluation"], "checkpoint": config["checkpoint"],
        "logging": config["logging"], "wandb_mode": config["wandb"].get("mode"),
        "wandb_enabled": config["wandb"]["enabled"],
    })
    if enforce and spec.get("contract") and spec["contract"] != contract:
        raise ValueError("Resolved workload differs from preflight")
    return contract


def read_spec(path):
    spec = json.loads(Path(path).read_text())
    if (not spec["seeds"] or len(set(spec["seeds"])) != len(spec["seeds"])
            or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in spec["seeds"])):
        raise ValueError("Use a nonempty list of distinct unsigned 32-bit training seeds")
    if (type(spec["steps"]) is not int or spec["steps"] < 1
            or type(spec["concurrency"]) is not int or not 1 <= spec["concurrency"] <= len(spec["seeds"])):
        raise ValueError("Invalid benchmark budget or concurrency")
    resources = spec["resources"]
    if set(resources) != {"cpu", "gpu"} or type(resources["cpu"]) is not int or resources["cpu"] < 1 or resources["gpu"] not in (0, 1):
        raise ValueError("A trial needs a positive CPU reservation and zero or one GPU")
    return spec
