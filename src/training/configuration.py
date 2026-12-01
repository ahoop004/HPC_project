"""Algorithm configuration and supported training experiment validation."""
from core.scenario import ScenarioError
from training.evaluation_config import resolve_evaluation_protocol


# Supported optional profiling inputs, including older/frozen configurations
# that predate their Hydra defaults. Keep validation and sweep preflight aligned.
PROFILING_DEFAULTS = dict(
    measure_services=False, measure_stages=False, measure_collector_startup=False,
    measure_cuda_sync=False, force_process=False,
    profiling_detail_samples=0, profiling_warmup_updates=1,
)


def validate_training_scenario(scenario):
    """Validate learner eligibility after the task configuration is validated."""
    experiment = scenario["experiment"]
    agents = scenario["agents"]
    if len(agents) != 1:
        raise ScenarioError("Expected a single PPO vehicle")
    agent_cfg = next(iter(agents.values()))
    if agent_cfg.get("algorithm") != "ppo" or agent_cfg.get("trainable", True) is not True:
        raise ScenarioError("The vehicle must be a trainable PPO agent")
    backend = experiment.get("collection_backend", "process")
    if not isinstance(backend, str) or backend not in {"process", "centralized"}:
        raise ScenarioError("experiment.collection_backend must be process or centralized")
    for name in ("parallel_envs", "envs_per_worker"):
        value = experiment.get(name, 1)
        if type(value) is not int or value < 1:
            raise ScenarioError(f"experiment.{name} must be a positive integer")
    from agents.common.compilation import resolve_compile_config
    from agents.common.optimization import OnPolicyOptimizationSettings
    from training.algorithms import resolve_training_params
    settings = OnPolicyOptimizationSettings()
    settings.algorithm = "ppo"
    try:
        settings.configure_optimization(resolve_training_params(agent_cfg, scenario))
    except (ValueError, TypeError) as exc:
        raise ScenarioError(str(exc)) from exc
    for params in [scenario.get("training_defaults", {}),
                   *(cfg.get("params", {}) for cfg in agents.values())]:
        try:
            resolve_compile_config(params.get("compile_networks", False))
        except ValueError as exc:
            raise ScenarioError(str(exc)) from exc
        value = params.get("collection_device")
        if value is not None and (not isinstance(value, str) or (
                value not in {"cpu", "cuda"} and not (
                    value.startswith("cuda:") and value[5:].isdigit()))):
            raise ScenarioError("collection_device must be cpu, cuda, cuda:<index>, or null")
    for name, default in PROFILING_DEFAULTS.items():
        if type(default) is bool and type(experiment.get(name, default)) is not bool:
            raise ScenarioError(f"experiment.{name} must be boolean")
    samples = experiment.get("profiling_detail_samples", PROFILING_DEFAULTS["profiling_detail_samples"])
    if type(samples) is not int or not 0 <= samples <= 32:
        raise ScenarioError("experiment.profiling_detail_samples must be an integer in [0, 32]")
    warmup = experiment.get("profiling_warmup_updates", PROFILING_DEFAULTS["profiling_warmup_updates"])
    if type(warmup) is not int or warmup < 0:
        raise ScenarioError("experiment.profiling_warmup_updates must be a nonnegative integer")
    logging_config = scenario.get("logging", {}) or {}
    if not isinstance(logging_config, dict) or type(logging_config.get("physics_episodes", True)) is not bool:
        raise ScenarioError("logging.physics_episodes must be boolean")
    # Reject old execution options even when their value requested one worker.
    removed = {"num_envs", "num_workers", "rollout_steps_per_env", "collector",
               "terminal_recent_episodes", "terminal_every_updates",
               "terminal_diagnostic_every_updates", "terminal_episode_detail"}
    wandb_logging = (scenario.get("wandb", {}).get("logging") or {})
    blocks = [("experiment", experiment),
              ("evaluation", scenario.get("evaluation", {})),
              ("training_defaults", scenario.get("training_defaults", {})),
              ("logging", scenario.get("logging", {})),
              ("wandb.logging", wandb_logging),
              ("wandb.logging.groups", wandb_logging.get("groups", {}))]
    blocks.extend((f"agents.{aid}.params", cfg.get("params", {}))
                  for aid, cfg in agents.items() if isinstance(cfg, dict))
    unsupported = [f"{path}.{key}" for path, block in blocks for key in (block or {})
                   if key in removed or key.startswith(("worker_", "collector_"))]
    if unsupported:
        raise ScenarioError("Unsupported parallel setting(s): " + ", ".join(sorted(unsupported))
                            + ". Use experiment.parallel_envs for synchronous training "
                              "and n_steps for the global learner sample target.")
    total_steps = experiment.get("total_steps")
    if total_steps is not None and (isinstance(total_steps, bool)
            or not isinstance(total_steps, int) or total_steps <= 0):
        raise ScenarioError("'experiment.total_steps' must be a positive integer or null.")
    schedule_steps = experiment.get("schedule_steps")
    if schedule_steps is not None and (type(schedule_steps) is not int or schedule_steps <= 0 or total_steps is None):
        raise ScenarioError("experiment.schedule_steps must be positive and requires experiment.total_steps")
    stop_after_steps = experiment.get("stop_after_steps")
    if stop_after_steps is not None:
        if type(stop_after_steps) is not int or stop_after_steps <= 0:
            raise ScenarioError("'experiment.stop_after_steps' must be a positive integer or null.")
        if total_steps is None:
            raise ScenarioError("'experiment.stop_after_steps' requires experiment.total_steps.")
    if experiment.get("ppo_backend", "torchrl") != "torchrl":
        raise ScenarioError("Legacy PPO backends have been removed; experiment.ppo_backend must be torchrl")
    if scenario.get("evaluation"):
        resolve_evaluation_protocol(scenario, "selection")

    evaluation = scenario.get("evaluation", {})
    async_evaluation = experiment.get("async_evaluation", False)
    if type(async_evaluation) is not bool:
        raise ScenarioError("experiment.async_evaluation must be boolean")
    eval_device = experiment.get("async_evaluation_device", "cpu")
    if not isinstance(eval_device, str) or (eval_device not in {"cpu", "cuda"} and not (
            eval_device.startswith("cuda:") and eval_device[5:].isascii() and eval_device[5:].isdigit())):
        raise ScenarioError("experiment.async_evaluation_device must be cpu, cuda or cuda:<index>")
    if async_evaluation and (not evaluation.get("enabled")
                             or evaluation.get("every_steps") is None):
        raise ScenarioError("Asynchronous evaluation requires PPO and enabled step-based checkpoint evaluation")
    evaluation_strategy = evaluation.get("selection_strategy")
    if evaluation_strategy is not None:
        supported = {"completion_progress", "lap_time"}
        if evaluation_strategy not in supported:
            raise ScenarioError(f"Unsupported evaluation selection strategy for PPO: {evaluation_strategy}")
    torch_threads = experiment.get("torch_threads", 1)
    if isinstance(torch_threads, bool) or not isinstance(torch_threads, int) or torch_threads < 1:
        raise ScenarioError("'experiment.torch_threads' must be a positive integer.")
