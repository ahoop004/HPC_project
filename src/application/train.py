"""Assemble one task and learner, then run training with owned resources."""
from contextlib import ExitStack
import os
import time
from pathlib import Path
from typing import Optional

from application.checkpoints import resolve_checkpoint_path, validate_resume_experiment
from agents.common.checkpoints import read_checkpoint
from core.task_builder import create_race_task
from core.run_id import resolve_run_id, set_run_id_env
from core.provenance import build_run_provenance, learner_parameter_counts
from loggers.csv_logger import CSVLogger
from loggers.wandb_logger import WandbLogger
from loggers.metric_policy import MetricPolicy
from training.algorithms import select_algorithm, learner_params, create_learner, create_trainer
from training.selection import create_selection_evaluator
from training.runtime import seed_process
from training.hooks import (CSVHook, CheckpointHook, ConsoleHook,
                            EvaluationCheckpointHook, WandbHook)


def run_training(scenario, args, console, scenario_dir, roles):
    with ExitStack() as resources:
        _run_training(scenario, args, console, scenario_dir, roles, resources)


def _run_training(scenario, args, console, scenario_dir, roles, resources):
    initialization_started = time.perf_counter()
    exp_cfg = scenario["experiment"]
    env_cfg = scenario["environment"]
    trainable_ids = list(roles.policy_agents)
    resume_path = scenario.get("checkpoint", {}).get("resume")
    resume_path = resolve_checkpoint_path(resume_path, operation="resume") if resume_path else None
    resume_payload = read_checkpoint(resume_path) if resume_path else None
    if resume_payload:
        validate_resume_experiment(resume_payload["metadata"], scenario)
        if (resume_payload.get("training") or {}).get("distributed"):
            raise ValueError("The checkpoint requires distributed model training")

    rl_agent_id = trainable_ids[0]
    algorithm = select_algorithm(scenario, trainable_ids)
    run_id = args.run_id or (resume_payload["metadata"]["provenance"].get("run_id") if resume_payload else None) or resolve_run_id(
        scenario_name=exp_cfg.get("name"),
        algorithm=algorithm,
        seed=exp_cfg.get("seed"),
    )
    output_dir = args.output_dir or (str(resume_path.parent) if resume_path else None) or os.path.join(
        scenario.get("paths", {}).get("output_root", "outputs"), exp_cfg.get("name", "unnamed"), run_id
    )
    set_run_id_env(run_id)

    # Loggers
    wandb_cfg = scenario.get("wandb", {})
    wandb_enabled = wandb_cfg.get("enabled", False)
    wandb_logger: Optional[WandbLogger] = None
    if wandb_enabled:
        saved_wandb_id = (resume_payload["metadata"]["provenance"].get("wandb_run_id")
                          if resume_payload else None)
        wandb_identity = {}
        if saved_wandb_id:
            wandb_identity = {"id": saved_wandb_id, "resume": "must"}
        elif wandb_cfg.get("id"):
            wandb_identity = {"id": wandb_cfg["id"], "resume": "allow"}
        wandb_logger = WandbLogger(
            project=wandb_cfg.get("project", "f110"),
            name=wandb_cfg.get("name", exp_cfg.get("name")),
            config=scenario,
            tags=wandb_cfg.get("tags", []),
            group=wandb_cfg.get("group"),
            job_type=wandb_cfg.get("job_type", algorithm),
            entity=wandb_cfg.get("entity"),
            notes=wandb_cfg.get("notes"),
            mode=wandb_cfg.get("mode", "online"),
            logging_config=wandb_cfg.get("logging"),
            **wandb_identity,
            run_id=run_id,
        )
        resources.callback(wandb_logger.finish)

    render = bool(env_cfg.get("render", False))
    seed_process(exp_cfg.get("seed"))
    task = create_race_task(scenario, scenario_dir=scenario_dir, roles=roles,
                            render_mode="human" if render else None)
    resources.callback(task.close)
    spec = task.spec
    params = learner_params(scenario, spec, algorithm)
    # --- Startup banner ---
    maps_raw = env_cfg.get(
        "maps", env_cfg.get("map_bundles", env_cfg.get("map", "?"))
    )
    maps_str = ", ".join(maps_raw) if isinstance(maps_raw, list) else str(maps_raw)
    seed_str = str(exp_cfg.get("seed", "random"))
    from utils.torch_io import resolve_device, resolve_collection_device
    device_str = str(resolve_device([params.get("device", "cpu")]))
    trainable_str = ", ".join(trainable_ids)
    fixed_str = ", ".join(task.fixed_policy_agents) or "none"

    console.print_header(
        f"Training: {exp_cfg.get('name', 'unnamed')}",
        f"algorithm={algorithm}  trainable=({trainable_str})  fixed=({fixed_str})",
    )
    console.print_info(
        f"map={maps_str}  seed={seed_str}  device={device_str}  "
        f"obs_dim={spec.observation_dims[rl_agent_id]}  action_dim={len(spec.action_lows[rl_agent_id])}"
    )

    learner = create_learner(algorithm, spec, params)
    workers = exp_cfg.get("parallel_envs", 1)
    envs_per_worker = exp_cfg.get("envs_per_worker", 1)
    total_envs = workers * envs_per_worker
    collection_backend = exp_cfg.get("collection_backend", "process")
    centralized = collection_backend == "centralized"
    force_process = exp_cfg.get("force_process", False)
    process_collection = total_envs > 1 or centralized or force_process
    collection_device = resolve_collection_device(
        params.get("collection_device"), learner.device, workers, envs_per_worker, collection_backend)
    console.print_info(f"collection_device={collection_device}  learner_device={learner.device}  "
                       f"workers={workers}  envs_per_worker={envs_per_worker}  environment_slots={total_envs}")
    recovery_state = None
    if resume_payload:
        recovery_state, _ = learner.resume_training(resume_payload)
        console.print_info(f"Recovering from {resume_path}; partial episode discarded, environment schedules restart at the training seed.")
    counts = learner_parameter_counts(learner)

    provenance = build_run_provenance(
        scenario,
        scenario_path=args.scenario,
        run_id=run_id,
        algorithm=algorithm,
        trainable_agents=trainable_ids,
        observation_contracts=spec.observation_contracts,
        devices=(learner.device, collection_device),
    )
    if resume_payload:
        provenance["recovery_source"] = resume_payload["_identity"]
    if wandb_logger:
        provenance["wandb_run_id"] = wandb_logger.wandb_run_id
    provenance["network"] = learner.network_config
    provenance["parameter_counts"] = counts
    provenance["execution"] = {
        "requested_device": scenario.get("execution", {}).get("params", {}).get("device", params.get("device", "cpu")),
        "requested_collection_device": params.get("collection_device"),
        "collection_device": str(collection_device),
        "learner_device": str(learner.device),
        "policy_device": str(collection_device),
        "environment_device": "cpu",
        "rollout_storage_device": "cpu",
        "update_device": str(learner.device),
        "torch_threads": exp_cfg.get("torch_threads", 1),
        "parallel_envs": workers,
        "envs_per_worker": envs_per_worker,
        "collection_backend": collection_backend,
        "total_envs": total_envs,
        "measure_services": exp_cfg.get("measure_services", False),
        "measure_stages": exp_cfg.get("measure_stages", False),
        "measure_cuda_sync": exp_cfg.get("measure_cuda_sync", False),
        "profiling_detail_samples": exp_cfg.get("profiling_detail_samples", 0),
        "profiling_warmup_updates": exp_cfg.get("profiling_warmup_updates", 1),
        "compile_networks": dict(learner.compilation_config),
        "compilation_cuda_graphs": False,
    }
    provenance["algorithm_implementation"] = {
        "backend": "torchrl",
        "loss": "torchrl.ClipPPOLoss",
        "advantage_estimator": "torchrl.GAE",
        "update_version": params.get("update_version"),
    }
    provenance["collector"] = {
        "implementation": "torchrl.collectors.Collector",
        "backend": "process" if process_collection and not centralized else "direct",
        "task_adapter": "native_envbase",
        "mode": "synchronous" if process_collection else "serial",
        "num_collectors": 1 if centralized else workers,
        "collector_processes": workers if process_collection else 0,
        "envs_per_worker": envs_per_worker,
        "num_envs": total_envs,
        "environment_batch": ("ParallelEnv(SerialEnv)" if envs_per_worker > 1 else "ParallelEnv")
                             if centralized else ("SerialEnv" if envs_per_worker > 1 else "unbatched"),
        "inference": "centralized" if centralized else ("worker" if process_collection else "local"),
        "frames_per_batch": learner.frames_per_batch,
        "learning_sample_target": learner.n_steps,
        "learning_sample_unit": "active_learner_samples",
        "effective_frames_per_batch": ((learner.frames_per_batch + total_envs - 1)
                                       // total_envs * total_envs),
        "worker_seed_scheme": "(experiment.seed + environment_id) modulo 2**32",
        "environment_id_scheme": "worker_id * envs_per_worker + local_env_id",
        "sync": True,
        "reset_at_each_iter": False,
        "set_truncated": False,
        "use_buffers": not process_collection,
        "environment_use_buffers": centralized,
        "track_policy_version": process_collection,
        "no_cuda_sync": not exp_cfg.get("measure_cuda_sync", False),
        "num_sub_threads": exp_cfg.get("torch_threads", 1),
    }
    # TorchRL reads this at import time; set WEIGHT_SYNC_TIMEOUT in the launch
    # environment, never as a Hydra override after imports have already run.
    from torchrl._utils import WEIGHT_SYNC_TIMEOUT
    provenance["collector"]["initial_weight_sync_timeout_seconds"] = WEIGHT_SYNC_TIMEOUT
    provenance["collector"]["measure_startup"] = exp_cfg.get("measure_collector_startup", False)
    csv_logger = CSVLogger(
        output_dir=output_dir,
        scenario_config=scenario,
        provenance=provenance,
        append=bool(resume_path),
    )

    resources.callback(csv_logger.close)

    # Hooks
    eval_cfg = scenario.get("evaluation", {}) or {}
    if not isinstance(eval_cfg, dict):
        raise ValueError("Scenario 'evaluation' must be a mapping when provided.")
    evaluation_selection_enabled = bool(eval_cfg.get("enabled", False))
    compact_laps = MetricPolicy(scenario.get("wandb", {}).get("logging"), scenario).lap_completion

    recovery_checkpoint = CheckpointHook(learner, output_dir, provenance=provenance, configuration=scenario,
                                         save_every_steps=scenario["checkpoint"]["every_steps"],
                                         save_every_updates=scenario["checkpoint"]["every_updates"])
    hooks = [
        ConsoleHook(
            logger=console,
            summary_every=int(os.environ.get("F110_SUMMARY_EVERY", "25")),
            lap_completion=compact_laps,
        ),
        CSVHook(csv_logger),
        recovery_checkpoint,
    ]
    if wandb_logger:
        hooks.append(WandbHook(wandb_logger))

    if (params.get("_physics_contract") is not None
            and (scenario.get("logging") or {}).get("physics_episodes", True)):
        from training.hooks import PhysicsEpisodeHook
        hooks.append(PhysicsEpisodeHook(output_dir))

    if evaluation_selection_enabled:
        background = None
        if exp_cfg.get("async_evaluation", False):
            from training.evaluation_config import resolve_evaluation_protocol
            from training.selection import BackgroundSelectionEvaluator

            device = exp_cfg.get("async_evaluation_device", "cpu")
            device = str(resolve_device(["cuda:0" if device == "cuda" else device]))
            workspace = Path(output_dir) / ".evaluation_pending"
            background = BackgroundSelectionEvaluator(algorithm, scenario, scenario_dir, spec, params, workspace,
                                                      device=device)
            resources.callback(background.close)
            evaluator = None
            episodes = resolve_evaluation_protocol(scenario, "selection")["episodes"]
            console.print_info(f"Selection evaluation: {episodes} fixed-seed races in a background process "
                               f"with policy inference on {device}")
        else:
            evaluator = create_selection_evaluator(algorithm, scenario, scenario_dir, spec, params)
            resources.callback(evaluator.close)
            evaluator.bind_agent(learner)
            console.print_info(f"Selection evaluation: {evaluator.episodes} fixed-seed races; "
                               f"completion={evaluator.completion}")
        hooks.append(EvaluationCheckpointHook(
            learner, output_dir, evaluator,
            evaluate_every=int(eval_cfg.get("every_episodes", 100)),
            selection_strategy=eval_cfg.get("selection_strategy", "completion_progress"),
            evaluate_every_steps=eval_cfg.get("every_steps"), provenance=provenance,
            console=console, wandb_logger=wandb_logger, configuration=scenario, background=background,
            recovery_checkpoint=recovery_checkpoint,
        ))
    trainer = create_trainer(algorithm, task, learner, hooks=hooks, render=render, run_id=run_id,
                             collection_device=str(collection_device),
                             parallel_envs=workers, envs_per_worker=envs_per_worker,
                             collection_backend=collection_backend, force_process=force_process,
                             scenario=scenario, scenario_dir=scenario_dir,
                             measure_services=exp_cfg.get("measure_services", False),
                             measure_stages=exp_cfg.get("measure_stages", False),
                             measure_cuda_sync=exp_cfg.get("measure_cuda_sync", False),
                             profiling_detail_samples=exp_cfg.get("profiling_detail_samples", 0),
                             profiling_warmup_updates=exp_cfg.get("profiling_warmup_updates", 1))
    trainer.initialization_seconds = time.perf_counter() - initialization_started
    if recovery_state is not None:
        trainer.restore_training_state(recovery_state)
    total_steps = exp_cfg.get("total_steps")
    episodes = 0 if total_steps is not None else int(exp_cfg.get("episodes", 1000))
    budget = f"{total_steps} joint environment decisions" if total_steps is not None else f"{episodes} episodes"
    console.print_info(f"Starting {algorithm.upper()} training for {budget}")
    options = {"total_steps": total_steps} if total_steps is not None else {}
    trainer.train(episodes, **options)
    if trainer.measure_services or trainer.measure_stages or trainer.measure_collector_startup:
        # Include end-of-run service work, especially latest/final checkpoint saves.
        csv_logger.save_summary({**trainer.checkpoint_progress(), **trainer.service_metrics(),
                                 **trainer.performance_metrics()})
