"""Hydra composition and projection onto the existing task/learner fields."""
from pathlib import Path

import hydra
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_ROOT = PROJECT_ROOT / "configs"


def source_path(value):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def compose_configuration(path, overrides=None):
    """Compose defaults and standard Hydra overrides without changing cwd."""
    path = source_path(path)
    with initialize_config_dir(config_dir=str(path.parent), version_base="1.3"):
        config = compose(config_name=path.name, return_hydra_config=True, overrides=[
            f"hydra.searchpath=[file://{CONFIG_ROOT}]", *(overrides or ()),
        ])
    choices = OmegaConf.to_container(config.hydra.runtime.choices, resolve=True)
    OmegaConf.set_struct(config, False)
    config.pop("hydra")
    if "paths" in config:
        config.paths.project_root = str(PROJECT_ROOT)
    result = OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
    if not isinstance(result, dict):
        raise ValueError("Configuration must be a mapping")
    if "includes" in result:
        raise ValueError("'includes' was removed; use a Hydra defaults list")
    result["_configuration"] = {
        "source": str(path),
        "choices": {k: v for k, v in choices.items() if not k.startswith("hydra/")},
        "overrides": list(overrides or ()),
        "hydra_version": hydra.__version__,
    }
    return materialize_configuration(result)


def materialize_configuration(config):
    """Translate config groups into inputs accepted by the existing consumers."""
    if "environment" in config:
        environment = config["environment"]
        environment["map_dir"] = str(source_path(
            environment.get("map_dir") or environment.get("map_root") or "maps"))
    if "algorithm" not in config:
        return config
    algorithm, execution = config["algorithm"], config["execution"]
    config["experiment"] = OmegaConf.to_container(OmegaConf.merge(
        execution["experiment"], config.get("experiment", {})), resolve=True)
    explicit_params = config.get("training_defaults", {})
    config["training_defaults"] = OmegaConf.to_container(OmegaConf.merge(
        algorithm["params"], execution["params"], explicit_params), resolve=True)
    if config.get("checkpoint", {}).get("resume") is not None:
        config["checkpoint"]["resume"] = str(source_path(config["checkpoint"]["resume"]))
    return config


def validate_configuration(config):
    """Reject choices for which the current learners have no implementation."""
    from core.scenario import ScenarioError

    if "algorithm" not in config:
        return
    algorithm, network = config["algorithm"], config["network"]
    if algorithm["name"] != "ppo" or algorithm["backend"] != "torchrl":
        raise ScenarioError("Only TorchRL PPO is implemented")
    checkpoint = config.get("checkpoint", {})
    if set(checkpoint) - {"resume", "every_steps", "every_updates"}:
        raise ScenarioError("Unknown checkpoint setting")
    for key in ("every_steps", "every_updates"):
        value = checkpoint.get(key)
        if value is not None and (type(value) is not int or value <= 0):
            raise ScenarioError(f"checkpoint.{key} must be a positive integer or null")
    if checkpoint.get("resume") is not None and (not isinstance(checkpoint["resume"], str) or not checkpoint["resume"].strip()):
        raise ScenarioError("checkpoint.resume must be a path or null")
    if algorithm["advantage_estimator"] != "gae":
        raise ScenarioError("Unsupported advantage estimator for the selected algorithm")
    from agents.common.optimization import resolve_optimizer, validate_objective
    try:
        resolve_optimizer(algorithm["optimizer"], algorithm.get("optimizer_kwargs", {}))
        validate_objective(algorithm["name"], algorithm["loss"], algorithm["critic_loss"])
    except ValueError as exc:
        raise ScenarioError(str(exc)) from exc
    from agents.common.networks import resolve_network_config, model_spec
    try:
        resolved_network = resolve_network_config({"network": network}, default_hidden_dims=[256, 256])
        if any(model_spec(resolved_network, role)["encoder"]["type"] != "identity"
               for role in ("actor", "critic")):
            from wrappers.observations.composer import ObservationComposer
            from agents.common.observations import observation_segments

            for agent in config["agents"].values():
                composer = ObservationComposer.from_config(agent["observation"], config["environment"])
                observation_segments(composer.contract, composer.obs_dim)
    except ValueError as exc:
        raise ScenarioError(str(exc)) from exc
    actor = network.get("actor", {})
    critic = network.get("critic", {})
    if actor.get("distribution", "tanh_normal") != "tanh_normal":
        raise ScenarioError("PPO requires distribution=tanh_normal")
    if critic and (critic.get("input_type"), critic.get("parameter_sharing")) != ("local_observation", "independent"):
        raise ScenarioError("PPO requires an independent local-observation critic")
    for key in ("train", "selection", "final_test"):
        value = config["maps"].get(key)
        if not isinstance(value, list) or not value or any(not isinstance(v, str) or not v for v in value):
            raise ScenarioError(f"maps.{key} must be a nonempty list of map bundles")
