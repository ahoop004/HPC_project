from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from core.agent_roles import resolve_agent_roles
from core.environment_config import resolve_environment_config
from core.scenario import load_and_expand_scenario
from core.configuration import source_path
from core.setup import build_obs_composers, build_reward_composers, create_environment_setup
from tasks import RaceTask
from wrappers.actions.composer import ActionComposer


def create_race_task(scenario, *, scenario_dir=None, mode="train", render_mode=None,
                     roles=None) -> RaceTask:
    if isinstance(scenario, (str, Path)):
        path = source_path(scenario)
        scenario = load_and_expand_scenario(str(path))
        if scenario_dir is None:
            scenario_dir = path.parent
    scenario = deepcopy(scenario)
    hierarchy = scenario.get("hierarchical", {})
    evaluation = mode in ("eval", "evaluation", "test")
    if hierarchy.get("enabled", False):
        from hierarchical.selectors import COMPOSITION_BASELINES

        if hierarchy.get("selector", {}).get("type") in COMPOSITION_BASELINES:
            if not evaluation:
                raise ValueError("Composition baselines are evaluation-only")
            if any(not entry.get("sha256") for entry in hierarchy["bank"]["skills"]):
                raise ValueError("Composition baselines require a pinned hash for every skill checkpoint")
    if scenario_dir is None:
        source = scenario.get("_configuration", {}).get("source")
        scenario_dir = Path(source).parent if source else Path.cwd()
    scenario_dir = Path(scenario_dir)
    if render_mode not in (None, "human", "rgb_array"):
        raise ValueError(f"Unsupported render mode: {render_mode!r}")
    scenario["environment"]["render_mode"] = render_mode
    roles = roles or resolve_agent_roles(scenario["agents"])
    ids = list(roles.policy_agents)
    if not ids:
        raise ValueError("A racing task requires at least one policy agent")
    config = resolve_environment_config(scenario, mode=mode, scenario_dir=scenario_dir, roles=roles)
    env, controllers = create_environment_setup(scenario, mode=mode, scenario_dir=scenario_dir,
                                               roles=roles, env_config=config)
    try:
        repeat = config.get("action_repeat", 1)
        obs = build_obs_composers(scenario["agents"], ids, config, scenario_dir)
        rewards = build_reward_composers(scenario["agents"], ids, scenario_dir)
        actions = {
            aid: ActionComposer.from_config(
                env.action_spaces[aid].low, env.action_spaces[aid].high,
                scenario["agents"][aid].get("action_constraints", {}),
                decision_dt=env.timestep * repeat,
            ) for aid in ids
        }
        task = RaceTask(
            env, policy_agents=ids, fixed_controllers=controllers, obs_composers=obs,
            reward_composers=rewards, action_composers=actions, action_repeat=repeat,
        )
        if hierarchy.get("enabled", False):
            from hierarchical.bank import shared_adapter_bank, shared_residual_bank
            from hierarchical.composition import hierarchical_action_spec
            from hierarchical.task import HierarchicalTask
            config = scenario["hierarchical"]
            backend = hierarchical_action_spec(config).backend
            bank_factory = shared_residual_bank if backend == "shared_residual" else shared_adapter_bank
            bank = bank_factory(config["bank"], spec=task.spec, device="cpu")
            from training.algorithms import resolve_training_params
            from utils.torch_io import validate_checkpoint_compatibility
            ll_params = resolve_training_params(scenario["agents"][ids[0]], scenario)
            validate_checkpoint_compatibility(bank.metadata["contracts"], {
                "physics": ll_params["_physics_contract"]})
            validate_checkpoint_compatibility(bank.metadata["contracts"]["actions"], {
                "contract": ll_params["_action_contract"]})
            task = HierarchicalTask(task, bank, config, evaluation=evaluation)
        return task
    except BaseException:
        env.close()
        raise
