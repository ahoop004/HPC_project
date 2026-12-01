"""Learner selection and contracts, independent of environment construction."""
import numpy as np

from core.provenance import physics_contract
from wrappers.actions.composer import ActionComposer


def resolve_training_params(agent_cfg: dict, scenario: dict) -> dict:
    """Merge training params; top-level optimizer/objective choices are authoritative."""
    defaults = scenario.get("training_defaults", {})
    params = agent_cfg.get("params", {})
    environment = scenario.get("environment", {})
    decision_dt = float(environment.get("timestep", 0.01)) * int(environment.get("action_repeat", 1))
    network = scenario.get("network", {})
    # Routing/input choices stay at the application boundary. Model settings
    # follow the same projection for every head and encoder.
    if "_configuration" in scenario and "algorithm" in scenario:
        from agents.common.networks import project_network_config
        network = project_network_config(network)
    optimization = {key: scenario["algorithm"].get(key, default) for key, default in (
        ("optimizer", "adam"), ("optimizer_kwargs", {}),
        ("loss", "clip_ppo"),
        ("critic_loss", "l2"))} if "algorithm" in scenario else {}
    resolved = {"network": network, **defaults, **params, **optimization,
            "_physics_contract": physics_contract(environment),
            "_action_contract": ActionComposer.contract_from_config(
        agent_cfg.get("action_constraints", {}), decision_dt,
    )}
    return resolved


def select_algorithm(scenario, policy_agents):
    if len(policy_agents) != 1 or scenario["agents"][policy_agents[0]]["algorithm"] != "ppo":
        raise ValueError("Training requires one PPO agent")
    return "ppo"


def learner_params(scenario, spec, algorithm):
    focal = spec.agent_ids[0]
    params = resolve_training_params(scenario["agents"][focal], scenario)
    params["_agent_ids"] = list(spec.agent_ids)
    params["_observation_contract"] = spec.observation_contracts[focal]
    return params


def create_learner(algorithm, spec, params, *, training=True):
    """Construct policy state from specifications; never create or reset a task."""
    focal = spec.agent_ids[0]
    low, high = spec.action_lows[focal], spec.action_highs[focal]
    if algorithm != "ppo" or len(spec.agent_ids) != 1:
        raise ValueError("Expected one PPO agent")
    if training:
        from agents.torchrl_ppo import TorchRLPPOAgent as Policy
    else:
        from agents.common.ppo_policy import PPOPolicy as Policy
    return Policy(spec.observation_dims[focal], low, high, params)


def create_trainer(algorithm, task, learner, **options):
    if algorithm != "ppo":
        raise ValueError(f"Unsupported trainer algorithm: {algorithm!r}")
    from training.on_policy import OnPolicyTrainer
    return OnPolicyTrainer(task, learner, algorithm=algorithm, **options)


def check_evaluation_spec(training_spec, evaluation_spec):
    if (training_spec.agent_ids != evaluation_spec.agent_ids
            or training_spec.observation_dims != evaluation_spec.observation_dims
            or training_spec.observation_contracts != evaluation_spec.observation_contracts
            or training_spec.state_dim != evaluation_spec.state_dim
            or training_spec.state_version != evaluation_spec.state_version
            or any(not np.array_equal(training_spec.action_lows[aid], evaluation_spec.action_lows[aid])
                   or not np.array_equal(training_spec.action_highs[aid], evaluation_spec.action_highs[aid])
                   for aid in training_spec.agent_ids)):
        raise ValueError("Training and evaluation task specifications must match")
