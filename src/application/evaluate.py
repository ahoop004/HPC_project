"""Standalone checkpoint evaluation using the shared task episode runner."""
import argparse
from contextlib import ExitStack
import copy
import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np

from application.checkpoints import resolve_checkpoint_path
from adapters.rewards import RewardMapping
from core.agent_roles import resolve_agent_roles
from training.evaluation_config import resolve_evaluation_protocol
from core.task_builder import create_race_task
from core.run_id import resolve_run_id
from core.provenance import build_run_provenance, provenance_mismatches
from hierarchical.selectors import COMPOSITION_BASELINES
from hierarchical import REGULARIZATION_COSTS
from loggers.console import ConsoleLogger
from loggers.metric_policy import MetricPolicy
from loggers.lap_completion import episode_lap_summary
from metrics.racing_eval import aggregate_eval_episodes, episode_race_record, team_finish_result
from training.contracts import validate_team_reward_composers
from training.algorithms import select_algorithm, learner_params, create_learner
from training.evaluation import run_evaluation_episode
from training.runtime import evaluation_mode, preserve_random_state, seed_process


def solo_scenario(scenario, agent_id):
    """Use the existing solo spawn/termination protocol with the saved actor inputs."""
    from core.scenario import load_and_expand_scenario
    if agent_id not in resolve_agent_roles(scenario["agents"]).policy_agents:
        raise ValueError("--eval-actor must select a policy vehicle in the checkpoint scenario")
    baseline = load_and_expand_scenario("scenarios/ppo_lap_completion_pretrain.yaml")
    result = copy.deepcopy(scenario)
    # A single physical vehicle keeps its original ID, including the neighbor
    # composer's ego one-hot. No invisible car_0 is created for car_1.
    result["agents"] = {agent_id: copy.deepcopy(scenario["agents"][agent_id])}
    cfg = result["agents"][agent_id]
    cfg.pop("target_id", None)
    cfg["reward"] = copy.deepcopy(baseline["agents"]["car_0"]["reward"])
    env = result["environment"]
    for key in ("spawn", "random_spawn", "episode_termination", "terminal_agents", "lap_counting"):
        env[key] = copy.deepcopy(baseline["environment"][key])
    env["spawn"]["target"] = {"enabled": False}
    for key in ("spawn_points", "start_poses", "spawn_policy", "spawn_centerline", "spawn_offsets",
                "spawn_target", "spawn_ego", "controlled_agents", "trainable_agents", "fixed_policy_agents"):
        env.pop(key, None)
    env.update(physical_agent_ids=[agent_id], agent_teams={agent_id: "learners"},
               target_laps=3, max_steps=16000)
    result["evaluation"].update(target_laps=3, max_steps=16000, episode_termination_mode="any_agent",
        lap_completion=True, terminate_on_collision=True,
        final_test={"seed": 30042, "episodes": 100, "target_laps": 3, "max_steps": 16000})
    return result


def run_evaluation(scenario, args, console, scenario_dir):
    with ExitStack() as resources:
        _run_evaluation(scenario, args, console, scenario_dir, resources)


def _run_evaluation(
    scenario: Dict,
    args: argparse.Namespace,
    console: "ConsoleLogger",
    scenario_dir: Path,
    resources,
) -> None:
    """Evaluate a trained checkpoint or a nonlearned hierarchical baseline."""
    checkpoint = args.checkpoint
    solo_actor = getattr(args, "eval_actor", None)
    hierarchy = scenario.get("hierarchical", {})
    composition_baseline = (hierarchy.get("enabled", False)
                            and hierarchy.get("selector", {}).get("type") in COMPOSITION_BASELINES)
    if composition_baseline and (checkpoint or solo_actor):
        raise ValueError("Nonlearned composition uses the pinned bank without --checkpoint or --eval-actor")
    if not checkpoint and not composition_baseline:
        console.print_error("--eval requires --checkpoint or experiment.checkpoint in the scenario")
        sys.exit(1)

    checkpoint_path = resolve_checkpoint_path(checkpoint) if checkpoint else None
    if solo_actor:
        scenario = solo_scenario(scenario, solo_actor)
    compact_laps = MetricPolicy(scenario.get("wandb", {}).get("logging"), scenario).lap_completion

    agent_configs = scenario.get("agents", {})
    trainable_ids = list(resolve_agent_roles(agent_configs).policy_agents)
    if not trainable_ids:
        console.print_error(
            "--eval requires at least one trainable agent in the scenario."
        )
        sys.exit(1)

    algorithm = select_algorithm(scenario, trainable_ids)

    focal_agent_id = trainable_ids[0]
    focal_cfg = agent_configs[focal_agent_id]
    from agents.common.checkpoints import read_checkpoint, evaluation_routing

    checkpoint_hash = checkpoint_steps = stored_provenance = training_seed = None
    trained_reward = None
    if checkpoint_path is not None:
        checkpoint_payload = read_checkpoint(checkpoint_path)
        checkpoint_hash = checkpoint_payload["_identity"]["sha256"]
        metadata = checkpoint_payload["metadata"]
        checkpoint_steps = metadata["progress"].get("environment_steps")
        stored_provenance = metadata["provenance"]
        training_seed = (metadata.get("configuration") or {}).get("experiment", {}).get("seed",
            (stored_provenance or {}).get("seed"))
        trained_reward = (stored_provenance or {}).get("high_level_reward")
        regularization = hierarchy.get("regularization", {})
        if (trained_reward and hierarchy.get("enabled", False)
                and hierarchy.get("selector", {}).get("type", "learned") == "learned"):
            inherited = {key: trained_reward[key] for key in REGULARIZATION_COSTS
                         if key in trained_reward and key not in regularization}
            if inherited:
                scenario = {**scenario, "hierarchical": {**hierarchy, "regularization": {
                    **regularization, **inherited}}}

    provenance_scenario = scenario
    protocol_name = getattr(args, "eval_protocol", None)
    protocol = {}
    if protocol_name:
        protocol = resolve_evaluation_protocol(scenario, protocol_name)
        scenario = copy.deepcopy(scenario)
        scenario["experiment"]["seed"] = protocol["seed"]
        scenario["experiment"]["episodes"] = protocol["episodes"]
        scenario["environment"]["max_steps"] = protocol["max_steps"]
        scenario.setdefault("evaluation", {})["max_steps"] = protocol["max_steps"]
        if "map_bundles" in protocol:
            scenario["environment"]["map_bundles_eval"] = protocol["map_bundles"]
        if "target_laps" in protocol:
            scenario["evaluation"]["target_laps"] = protocol["target_laps"]
        if "episodes_per_map" in protocol:
            scenario["environment"].update(map_cycle="per_episode", map_pick="round_robin", epoch_shuffle=False)
    exp_cfg = scenario.get("experiment", {})
    env_cfg = scenario.get("environment", {})
    eval_episodes = (
        args.eval_episodes
        if args.eval_episodes is not None
        else int(exp_cfg.get("episodes", 1))
    )
    eval_episodes = max(1, int(eval_episodes))
    base_seed = int(exp_cfg.get("seed", 0) or 0)
    render = bool(env_cfg.get("render", False))
    action_repeat = int(env_cfg.get("action_repeat", 1))

    seed_process(base_seed)
    task = create_race_task(scenario, mode="eval", scenario_dir=scenario_dir,
                            render_mode="human" if render else None)
    resources.callback(task.close)
    env = task.env
    spec = task.spec
    params = learner_params(scenario, spec, algorithm)
    if getattr(args, "eval_device", None):
        params["device"] = args.eval_device
    action_dim = len(spec.action_lows[focal_agent_id])
    has_team_rewards = validate_team_reward_composers(
        task.reward_composers, trainable_ids=trainable_ids,
        opponent_ids=list(task.fixed_policy_agents), reward_mode=params.get("reward_mode", "individual"),
        critic_mode=params.get("critic_mode", "agent_conditioned"),
        team_return_mode=params.get("team_return_mode", "per_agent"), action_repeat=action_repeat,
    )
    if checkpoint_path is not None:
        params.update(evaluation_routing(checkpoint_payload))

    hierarchical = getattr(task, "hierarchical", False)
    baseline = hierarchical and task.selector is not None
    agent = None
    if baseline:
        if not composition_baseline and checkpoint_hash != task.bank.manifest[0]["sha256"]:
            raise ValueError("Baseline selectors require the manifest's original PPO base checkpoint")
        checkpoint_steps = stored_provenance = training_seed = None
        selector = task.config["selector"]
        actor_identity = {"selector": selector, "skills": task.bank.manifest, "interval": task.executor.interval}
        if composition_baseline:
            actor_identity.update(task.selector.identity)
            actions_fn = lambda ids, observations: {aid: task.selector.select() for aid in ids}
        else:
            actor_identity["method"] = "categorical_" + selector["type"]
            actions_fn = lambda ids, observations: {aid: np.array([0], dtype=np.int64) for aid in ids}
    elif solo_actor:
        from agents.common.checkpoints import solo_evaluation_actor
        agent = solo_evaluation_actor(checkpoint_payload, spec, params, solo_actor)
    else:
        agent = create_learner(algorithm, spec, params, training=False)
        agent.load_for_evaluation(checkpoint_payload)
    if agent is not None:
        actions_fn = agent.evaluation_actions
        actor_identity = getattr(agent, "identity", None)
        if hierarchical:
            trained_hierarchy = ((checkpoint_payload["metadata"].get("configuration") or {}).get("hierarchical") or {})
            actor_identity = {"method": "learned_categorical" if task.categorical else "learned_composition",
                              "skills": task.bank.manifest,
                              **({"duration": task.duration_layout,
                                  "collection_interval": trained_hierarchy.get("interval", task.executor.interval)} if task.duration_layout
                                 else {"interval": task.executor.interval})}
            if not task.categorical:
                actor_identity.update(distribution=task.distribution,
                                      coefficient_constraint=task.action_contract.coefficient_constraint)
            elif task.duration_layout:
                actor_identity["distribution"] = task.distribution
            if trained_reward:
                actor_identity["training_high_level_reward"] = trained_reward
    if hierarchical:
        actor_identity["backend"] = task.backend
        if task.composition_layout:
            actor_identity["composition_layout"] = task.composition_layout
    mismatches = []
    if isinstance(stored_provenance, dict):
        current_provenance = build_run_provenance(
            provenance_scenario,
            scenario_path=args.scenario,
            run_id="evaluation",
            algorithm=algorithm,
            trainable_agents=trainable_ids,
            observation_contracts=spec.observation_contracts,
        )
        mismatches = provenance_mismatches(stored_provenance, current_provenance)
        if mismatches:
            console.print_info("Evaluation experiment provenance differs; model and physics contracts validated: "
                               + "; ".join(mismatches))
        else:
            console.print_info("Checkpoint experiment provenance matches.")

    trainable_set = set(trainable_ids)
    other_agents = task.fixed_controllers

    device_str = "cpu" if baseline else str(agent.device)
    fixed_str = ", ".join(other_agents) or "none"
    trainable_str = ", ".join(trainable_ids)
    console.print_header(
        f"Evaluation: {exp_cfg.get('name', 'unnamed')}",
        f"algorithm={algorithm}  trainable=({trainable_str})  fixed=({fixed_str})",
    )
    evaluated = f"method={actor_identity['method']}" if baseline else f"checkpoint={checkpoint_path}"
    console.print_info(
        f"{evaluated}  episodes={eval_episodes}  "
        f"seed={base_seed}  device={device_str}  obs_dim={spec.observation_dims[focal_agent_id]}  "
        f"action_dim={action_dim}"
    )

    run_id = args.run_id or resolve_run_id(
        scenario_name=exp_cfg.get("name"), algorithm=f"{algorithm}-eval", seed=base_seed)
    output_dir = Path(args.output_dir) if args.output_dir else Path(scenario.get("paths", {}).get("output_root", "outputs")) / exp_cfg.get("name", "unnamed") / "evaluation" / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    from omegaconf import OmegaConf
    OmegaConf.save(OmegaConf.create(scenario), output_dir / "resolved_config.yaml")
    evaluation_provenance = build_run_provenance(scenario, scenario_path=args.scenario,
        run_id=run_id, algorithm=algorithm, trainable_agents=trainable_ids,
        observation_contracts=spec.observation_contracts)
    if baseline:
        evaluation_provenance.pop("training_total_steps", None)
        for key in ("policy_likelihood", "policy_entropy"):
            evaluation_provenance["behavior_contracts"].pop(key, None)
    all_agent_ids = list(getattr(env, "possible_agents", list(agent_configs)))
    opponent_ids = [aid for aid in all_agent_ids if aid not in trainable_set]
    target_id = str(focal_cfg.get("target_id", "") or "")
    opponent_agent_id = target_id if target_id in opponent_ids else (opponent_ids[0] if opponent_ids else None)
    eval_episodes_facts = []
    eval_physics = {}
    eval_maps = {}
    eval_spawns = {}
    eval_records = {}
    team_results = []

    mapping = RewardMapping(params.get("reward_mode", "individual"),
                            params.get("team_reward_reduction", "mean"))
    with evaluation_mode(agent) if agent is not None else preserve_random_state():
        for episode in range(eval_episodes):
            result = run_evaluation_episode(task, actions_fn,
                episode=episode, seed=base_seed + episode, reward_mapping=mapping, render=render,
                inference_policy=agent)
            episode_facts = result.facts
            info_dict = result.snapshot.infos
            env_steps = result.snapshot.physics_steps
            eval_maps[episode], eval_spawns[episode] = result.map_id, result.spawn_context
            eval_records[episode] = result.record
            if result.physics is not None:
                eval_physics[episode] = result.physics
            if has_team_rewards:
                team_results.append({
                    **team_finish_result(info_dict, trainable_ids, opponent_ids),
                    "team_episode_reward": result.team_return,
                })
            eval_episodes_facts.append(episode_facts)
            episode_summary = aggregate_eval_episodes(
                [episode_facts],
                focal_agent_id=focal_agent_id,
                opponent_agent_id=opponent_agent_id,
            )
            focal_outcome = episode_facts.agents[focal_agent_id].outcome
            reward_total = sum(
                episode_facts.agents[aid].reward_total
                for aid in trainable_ids
                if aid in episode_facts.agents
            )
            if not opponent_ids and len(trainable_ids) > 1:
                win_value = episode_summary.get("team_both_finished_rate", 0.0)
            else:
                win_value = episode_summary.get(
                    "team_win_rate", episode_summary.get("win_rate", 0.0)
                )
            if has_team_rewards:
                objective = task.reward_composers[focal_agent_id].team_contract[0]["objective"]
                win_value = team_results[-1]["both_finished" if objective == "combined" else objective]

            if compact_laps:
                laps, lap_time, outcomes = episode_lap_summary({}, {
                    "race_record": episode_race_record(episode_facts, timestep=float(env.timestep), include_rewards=False),
                    "agent_outcomes": {aid: episode_facts.agents[aid].outcome for aid in trainable_ids}})
                laps_text = "n/a" if laps is None else f"{laps:g}"
                time_text = "n/a" if lap_time is None else f"{lap_time:.2f}s"
                console.print_info(
                    f"eval ep {episode + 1:4d}/{eval_episodes}  reward={reward_total:+.2f}  "
                    f"laps={laps_text}  lap_time={time_text}  outcome={outcomes}")
            else:
                console.print_info(
                    f"eval ep {episode + 1:4d}/{eval_episodes}  "
                    f"reward={reward_total:+.2f}  steps={env_steps:5d}  "
                    f"win={win_value:.0f}  outcome={focal_outcome}"
                )
    summary = aggregate_eval_episodes(
        eval_episodes_facts,
        focal_agent_id=focal_agent_id,
        opponent_agent_id=opponent_agent_id,
        timestep=float(env.timestep),
    )
    from training.evaluation import hierarchical_return_means
    summary.update(hierarchical_return_means(list(eval_records.values())))
    summary["strict_clean_finish_count"] = sum(record["strict_clean_finish"] for record in eval_records.values())
    summary["strict_clean_completion_rate"] = summary["strict_clean_finish_count"] / eval_episodes
    if not opponent_ids and len(trainable_ids) > 1:
        summary["success_rate"] = summary.get("team_both_finished_rate", 0.0)
    elif "team_win_rate" in summary:
        summary["success_rate"] = summary["team_win_rate"]
    elif "win_rate" in summary:
        summary["success_rate"] = summary["win_rate"]
    if has_team_rewards:
        objective = task.reward_composers[focal_agent_id].team_contract[0]["objective"]
        summary["team_objective"] = objective
        summary["team_result_means"] = {
            key: float(np.mean([row[key] for row in team_results])) for key in team_results[0]
        }
        summary["team_results_by_episode"] = team_results
        summary["success_rate"] = summary["team_result_means"][
            "both_finished" if objective == "combined" else objective
        ]

    if compact_laps:
        keys = ("race_count", "mean_episode_reward", "completion_rate",
                "team_both_finished_rate", "learner_failure_rate", "timeout_rate",
                "mean_net_progress", "mean_valid_lap_time_s", "valid_laps",
                "mean_clean_finish_time_s", "clean_finish_count")
        console.print_summary({key: summary[key] for key in keys if key in summary},
                              title="Evaluation Summary")
    elif len(trainable_ids) == 2 and len(opponent_ids) == 2:
        # Historical win/success aliases can mean beating just one opponent.
        # Keep them in the report for compatibility, but use explicit headlines.
        console.print_summary({key + "_rate" if key in {"team_first_place", "team_sweep"} else key: summary[key] for key in (
            "race_count", "team_both_finished_rate", "both_finished_count",
            "at_least_one_finished_count", "team_first_place", "first_place_count",
            "team_sweep", "sweep_count", "team_rank_score", "any_learner_collision_dnf_count",
            "mean_clean_finish_time_s", "finish_time_sample_count", "valid_laps",
            "mean_valid_lap_time_s") if key in summary}, title="Evaluation Summary")
    else:
        console.print_summary(summary, title="Evaluation Summary")
    report = {
        "checkpoint": str(checkpoint_path.resolve()) if checkpoint_path is not None else None,
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint_provenance": stored_provenance,
        "actor_identity": actor_identity,
        "provenance_mismatches": mismatches,
        "evaluation_provenance": evaluation_provenance,
        "protocol": protocol_name or "custom",
        **({"episodes_per_map": protocol["episodes_per_map"]} if "episodes_per_map" in protocol else {}),
        **({"composition_inference": {f"inference_{key}": value
            for key, value in agent.composition_inference.items()}}
           if hasattr(agent, "composition_inference") else {}),
        "training_seed": training_seed,
        "inference_device": device_str,
        "environment_steps": checkpoint_steps,
        "seeds": list(range(base_seed, base_seed + eval_episodes)),
        "max_steps": env.max_steps,
        "target_laps": getattr(env, 'target_laps', None),
        "timestep_s": float(env.timestep),
        "horizon_s": env.max_steps * float(env.timestep) if env.max_steps > 0 else None,
        "action_repeat": action_repeat,
        "summary": summary,
        "per_map": {
            map_name: aggregate_eval_episodes(
                [facts for facts in eval_episodes_facts if eval_maps[facts.episode] == map_name],
                focal_agent_id=focal_agent_id, opponent_agent_id=opponent_agent_id,
                timestep=float(env.timestep),
            ) for map_name in sorted({name for name in eval_maps.values() if name is not None})
        },
        "episode_results": [
            {"seed": base_seed + facts.episode,
             "map_bundle": eval_maps[facts.episode],
             "race_record": {**eval_records[facts.episode],
                             "phase": "evaluation", "run_id": run_id,
                             "environment_id": "evaluation", "environment_episode": facts.episode,
                             "environment_seed": base_seed + facts.episode,
                             "map_id": eval_maps[facts.episode],
                             "spawn_configuration": eval_spawns[facts.episode],
                             "action_repeat": action_repeat,
                             "episode_id": f"{run_id}_standalone_ep{facts.episode:06d}",
                             "checkpoint_sha256": checkpoint_hash},
             **({"physics": eval_physics[facts.episode]} if facts.episode in eval_physics else {}),
             **aggregate_eval_episodes(
                [facts], focal_agent_id=focal_agent_id,
                opponent_agent_id=opponent_agent_id, timestep=float(env.timestep),
            )}
            for facts in eval_episodes_facts
        ],
    }
    for map_name, row in report["per_map"].items():
        row.update(hierarchical_return_means([record for record in eval_records.values()
                                             if record["map_id"] == map_name]))
    report_path = output_dir / "evaluation_report.json"
    # An interrupted write must never masquerade as a completed final evaluation.
    import os
    import tempfile
    with tempfile.NamedTemporaryFile(mode="w", dir=output_dir, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(report, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
            temporary.replace(report_path)
        finally:
            temporary.unlink(missing_ok=True)
    console.print_info(f"Evaluation report: {report_path}")


