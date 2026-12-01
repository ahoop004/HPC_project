"""Evaluate a PPO checkpoint with the same task and reporting as selection."""
import json
from contextlib import ExitStack
from pathlib import Path

from agents.common.checkpoints import read_checkpoint
from application.checkpoints import resolve_checkpoint_path
from core.provenance import build_run_provenance, provenance_mismatches
from core.run_id import resolve_run_id
from core.task_builder import create_race_task
from training.algorithms import create_learner, learner_params
from training.evaluation_config import resolve_evaluation_protocol
from training.ppo_evaluator import DeterministicPPOEvaluator
from training.runtime import seed_process


def run_evaluation(scenario, args, console, scenario_dir):
    path = resolve_checkpoint_path(args.checkpoint)
    checkpoint = read_checkpoint(path)
    metadata = checkpoint["metadata"]
    experiment = scenario["experiment"]
    protocol = resolve_evaluation_protocol(scenario, args.eval_protocol or "selection")
    seed = protocol["seed"] if args.eval_protocol else experiment.get("seed", 0)
    episodes = protocol["episodes"] if args.eval_protocol else (
        args.eval_episodes if args.eval_episodes is not None else experiment.get("episodes", 1))
    if args.eval_protocol:
        scenario["evaluation"].update(max_steps=protocol["max_steps"], target_laps=protocol["target_laps"])
    seed_process(seed)
    render = scenario["environment"].get("render", False)
    run_id = args.run_id or resolve_run_id(scenario_name=experiment["name"], algorithm="ppo-eval", seed=seed)
    output = Path(args.output_dir) if args.output_dir else (
        Path(scenario["paths"]["output_root"]) / experiment["name"] / "evaluation" / run_id)
    with ExitStack() as resources:
        task = create_race_task(scenario, scenario_dir=scenario_dir, mode="eval",
                                render_mode="human" if render else None)
        resources.callback(task.close)
        parameters = learner_params(scenario, task.spec, "ppo")
        policy = create_learner("ppo", task.spec, parameters, training=False)
        policy.load_for_evaluation(checkpoint)
        evaluator = DeterministicPPOEvaluator(task=task, episodes=episodes, base_seed=seed,
                                              protocol_name=args.eval_protocol or "custom")
        evaluator.render = render
        summary = evaluator.evaluate(policy)
        provenance = build_run_provenance(
            scenario, scenario_path=args.scenario, run_id=run_id, algorithm="ppo",
            trainable_agents=task.possible_agents, observation_contracts=task.spec.observation_contracts,
            devices=(policy.device,))
    output.mkdir(parents=True, exist_ok=True)
    from omegaconf import OmegaConf
    OmegaConf.save(OmegaConf.create(scenario), output / "resolved_config.yaml")
    report = {
        "checkpoint": str(path), "checkpoint_sha256": checkpoint["_identity"]["sha256"],
        "checkpoint_provenance": metadata["provenance"],
        "provenance_mismatches": provenance_mismatches(metadata["provenance"], provenance),
        "evaluation_provenance": provenance, "inference_device": str(policy.device),
        "environment_steps": metadata["progress"].get("environment_steps"),
        "summary": summary,
    }
    from tempfile import NamedTemporaryFile
    with NamedTemporaryFile(mode="w", dir=output, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            temporary.replace(output / "evaluation_report.json")
        finally:
            temporary.unlink(missing_ok=True)
    keys = ("race_count", "mean_episode_reward", "completion_rate", "collision_rate",
            "mean_valid_lap_time_s", "valid_laps")
    console.print_summary({key: summary[key] for key in keys if key in summary}, title="PPO evaluation")
    console.print_info(f"Evaluation report saved to {output / 'evaluation_report.json'}")
