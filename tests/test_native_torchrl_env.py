from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tensordict import TensorDict, TensorDictBase
from torchrl.collectors import Collector
from torchrl.envs import step_mdp
from torchrl.envs.utils import check_env_specs
from torchrl.objectives.value import GAE, MultiAgentGAE

from adapters.native_torchrl import NativeRaceTorchRLEnv
from core.scenario import load_and_expand_scenario
from core.task_builder import create_race_task
from tasks import RaceTask
from test_race_task import ScriptedEnv, TickReward, make_task
from wrappers.actions.composer import ActionComposer
from wrappers.observations.composer import ObservationComposer
from wrappers.observations.ego import LidarComponent


ROOT = Path(__file__).resolve().parents[1]
IDS = ("car_0", "car_1")


def team_task(events, repeat=1):
    class Core(ScriptedEnv):
        possible_agents = (*IDS, "car_2", "car_3")
        trainable_agents = IDS
        fixed_policy_agents = ("car_2", "car_3")
        render_mode = None

        def close(self):
            self.closed = True

    core = Core(events)
    controllers = {aid: SimpleNamespace(act=lambda obs: np.zeros(2, dtype=np.float32))
                   for aid in core.fixed_policy_agents}
    return RaceTask(
        core, policy_agents=IDS, fixed_controllers=controllers,
        obs_composers={aid: ObservationComposer([LidarComponent(1, 10, normalize=False)]) for aid in IDS},
        reward_composers={aid: TickReward() for aid in IDS},
        action_composers={aid: ActionComposer([]) for aid in IDS},
        action_repeat=repeat, team_reward_agent_id=IDS[0],
    )


def zero_policy(data: TensorDictBase):
    data["agents", "action"] = torch.zeros_like(data["agents", "observation"][..., :1]).expand(
        *data["agents", "observation"].shape[:-1], 2).clone()
    return data


def single_task(events=None, repeat=3):
    task, controller, _ = make_task(events or {}, repeat=repeat)
    task.env.render_mode = None
    task.env.close = lambda: None
    return task, controller


def test_construction_specs_seed_options_and_snapshot_ownership():
    task, controller = single_task()
    env = NativeRaceTorchRLEnv(task)
    try:
        assert task._snapshot is None and controller.resets == 0
        assert env.batch_size == () and env.group_map == {"agents": ["learner"]}
        assert env.action_spec["agents", "action"].shape == (1, 2)
        assert env.observation_spec["agents", "observation"].shape == (1, 1)
        assert env.observation_spec["agents", "done"].shape == (1, 1)
        assert env.observation_spec["physical", "active"].shape == (2, 1)
        assert set(env.done_keys) == {"done", "terminated", "truncated"}
        rng = torch.random.get_rng_state().clone()
        env.set_seed(17)
        torch.testing.assert_close(torch.random.get_rng_state(), rng)
        assert task._snapshot is None
        current = env.reset(options={"episode_index": 2})
        initial = current.clone()
        assert task.env.reset_args == (17, {"episode_index": 2})
        assert env.observation_spec.is_in(current)
        current["agents", "action"] = torch.tensor([[0.0, 1.0]])
        next_data = env.step(current)["next"]
        final = next_data.clone()
        assert next_data["agents", "reward"].item() == 6
        assert next_data["physics_steps"].item() == 3
        assert next_data["decision_steps"].item() == 1
        assert next_data["agent_steps"].item() == 1
        assert next_data["elapsed_seconds"].item() == pytest.approx(0.15)
        assert all(np.allclose(row["learner"], [0, 0.3]) for row in task.env.calls)
        # Changing a pack member must not overwrite another member or the
        # cached index used by subsequent snapshots.
        next_data["done"].fill_(True)
        assert not next_data["race_episode_done"].item()
        next_data["agents", "index"].fill_(9)
        retained = next_data.clone()
        reset = env.reset(seed=23, options={"episode_index": 4})
        torch.testing.assert_close(reset["agents", "index"], torch.arange(1))
        for key in retained.keys(True, True):
            torch.testing.assert_close(next_data[key], retained[key], rtol=0, atol=0)
        torch.testing.assert_close(initial["agents", "observation"], torch.zeros(1, 1))
        torch.testing.assert_close(final["agents", "observation"], torch.full((1, 1), 3.0))
        torch.testing.assert_close(next_data["state"], final["state"])
        torch.testing.assert_close(next_data["agents", "observation"], final["agents", "observation"])
        assert task.env.reset_args == (23, {"episode_index": 4})
        env.reset()
        assert task.env.reset_args == (None, None)
    finally:
        env.close()
        env.close()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_all_output_fields_own_storage_across_steps_resets_and_sibling_writes(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    env = NativeRaceTorchRLEnv(team_task({}), reward_mode="team_shared",
                              device=device, environment_id=17, batch_reports=True)
    try:
        initial = env.reset(seed=3)
        first = env.step(zero_policy(initial))["next"]
        retained = first.clone()
        env.step(zero_policy(first.clone()))
        env.reset(seed=4)
        env._observations.fill(123)
        env._terminated.fill(True)
        env._truncated.fill(True)
        env.task.env.vector.fill(456)
        keys = list(first.keys(True, True))
        for key in keys:
            torch.testing.assert_close(first[key], retained[key], rtol=0, atol=0)
        # Exercise every pair of slices, including fields sharing a dtype pack.
        for key in keys:
            first[key].fill_(False if first[key].dtype == torch.bool else -7)
            for other in keys:
                if other != key:
                    torch.testing.assert_close(first[other], retained[other], rtol=0, atol=0)
            first[key].copy_(retained[key])
    finally:
        env.close()


@pytest.mark.parametrize("mode,reduction", [("individual", "mean"), ("team_shared", "mean"), ("team_shared", "sum")])
@pytest.mark.parametrize("repeat", [1, 3])
def test_scripted_task_parity_retirement_and_fixed_only_continuation(mode, reduction, repeat):
    events = {1: (("car_0",), False, ("car_0",), ()),
              3: (("car_1",), False, ("car_1",), ()),
              5: ((), True, (), ("car_2", "car_3"))}
    native = NativeRaceTorchRLEnv(team_task(events, repeat), reward_mode=mode,
                                 team_reward_reduction=reduction)
    reference = team_task(events, repeat)
    observed = []
    native.on_physics_step = observed.append
    try:
        current = native.reset(seed=31)
        reference.reset(seed=31)
        saved_terminal = None
        while not native.snapshot.episode_done:
            actors = tuple(native.task.agents)
            action = {aid: np.array([0.1, 0.2], dtype=np.float32) for aid in actors}
            current["agents", "action"] = torch.tensor([[0.1, 0.2], [0.1, 0.2]])
            transition = native.step(current)
            nxt = transition["next"]
            expected = reference.step(action)
            if actors:
                shared_reward = sum(decision.individual_reward for decision in expected.decisions.values())
                if reduction == "mean":
                    shared_reward /= len(IDS)
                shared_reward += expected.team_reward
                for i, aid in enumerate(IDS):
                    if aid in actors:
                        decision = expected.decisions[aid]
                        np.testing.assert_array_equal(nxt["agents", "observation"][i].numpy(), decision.next_observation)
                        reward = decision.individual_reward if mode == "individual" else shared_reward
                        assert nxt["agents", "reward"][i].item() == reward
                        assert nxt["agents", "terminated"][i].item() == decision.terminated
                        assert nxt["agents", "truncated"][i].item() == decision.truncated
                    else:
                        assert nxt["agents", "reward"][i].item() == 0
                        assert nxt["agents", "individual_reward"][i].item() == 0
            else:
                assert not expected.decisions
                assert not nxt["learning", "valid"].item()
                assert nxt["team_reward"].item() == 0
                assert not transition["agents", "active"].any()
            np.testing.assert_array_equal(nxt["state"].numpy(), expected.after.global_state.vector)
            assert nxt["done"].item() == expected.after.episode_done
            assert nxt["physics_steps"].item() == expected.after.physics_steps
            assert nxt["shared_bonus"].item() == expected.team_reward
            assert nxt["learning", "done"].item() == (not native.task.agents)
            assert nxt["agents"].batch_size == (2,)
            if saved_terminal is None:
                saved_terminal = nxt["agents", "observation"][0].clone()
                assert transition["agents", "active"][0].item()
                assert not nxt["agents", "active"][0].item()
                assert not nxt["done"].item() and not nxt["learning", "done"].item()
            torch.testing.assert_close(nxt["agents", "observation"][0], saved_terminal)
            current = step_mdp(transition)
        assert len(observed) == 5
        assert nxt["truncated"].item() and not nxt["terminated"].item()
        assert nxt["learning", "terminated"].item()
        assert not nxt["learning", "truncated"].item()
        assert not nxt["physical", "active"].any()
        for left, right in zip(native.task.env.calls, reference.env.calls, strict=True):
            assert left.keys() == right.keys()
            for aid in left:
                np.testing.assert_array_equal(left[aid], right[aid])
        with pytest.raises(RuntimeError):
            native.step(zero_policy(current))
    finally:
        native.close()
        reference.close()


@pytest.mark.parametrize("termination", [True, False])
def test_physical_boundary_uses_final_active_opponent_not_retired_learner(termination):
    # An earlier learner truncation cannot turn a later natural finish into a
    # root truncation; a final opponent timeout cannot become a termination.
    events = {1: (("learner",), False, (), ("learner",)),
              2: ((), True, ("opponent",) if termination else (),
                  () if termination else ("opponent",))}
    task, controller = single_task(events)
    env = NativeRaceTorchRLEnv(task)
    try:
        current = env.reset(seed=9)
        first, current = env.step_and_maybe_reset(zero_policy(current))
        assert first["next", "agents", "truncated"].item()
        assert first["next", "learning", "done"].item()
        assert not first["next", "done"].item()
        assert controller.resets == 1
        second, current = env.step_and_maybe_reset(zero_policy(current))
        assert second["next", "terminated"].item() == termination
        assert second["next", "truncated"].item() != termination
        assert second["next", "agent_steps"].item() == 0
        assert controller.resets == 2
        assert current["agents", "active"].item()
    finally:
        env.close()


@pytest.mark.parametrize("truncations", [(), ("learner",)])
def test_task_closure_final_observation_and_truncation(truncations):
    task, _ = single_task({1: ((), True, (), truncations)})
    env = NativeRaceTorchRLEnv(task)
    try:
        transition = env.step(zero_policy(env.reset()))
        nxt = transition["next"]
        assert nxt["done"].item() and nxt["truncated"].item()
        assert nxt["agents", "truncated"].item()
        assert nxt["agents", "observation"].item() == 1
        assert nxt["decision_physics_steps"].item() == 1
    finally:
        env.close()


@pytest.mark.parametrize("boundary,expected", [("terminated", 1.0), ("truncated", 3.7), ("cut", 3.7)])
def test_individual_gae_uses_final_observation_and_individual_boundary(boundary, expected):
    events = {} if boundary == "cut" else {
        1: (("learner",), False,
            ("learner",) if boundary == "terminated" else (),
            ("learner",) if boundary == "truncated" else ())}
    task, _ = single_task(events, repeat=1)
    env = NativeRaceTorchRLEnv(task)
    try:
        data = env.step(zero_policy(env.reset())).unsqueeze(0)
        assert not data["next", "done"].item()
        assert data["next", "agents", "observation"].item() == 1
        data["agents", "state_value"] = torch.full((1, 1, 1), 2.0)
        data["next", "agents", "state_value"] = torch.full((1, 1, 1), 3.0)
        gae = GAE(gamma=0.9, lmbda=1, value_network=None, time_dim=0)
        gae.set_keys(value=("agents", "state_value"), reward=("agents", "reward"),
                     done=("agents", "done"), terminated=("agents", "terminated"),
                     advantage=("agents", "advantage"), value_target=("agents", "value_target"))
        gae(data)
        assert data["agents", "value_target"].item() == pytest.approx(expected)
    finally:
        env.close()


def test_invalid_active_actions_do_not_advance_task_and_inactive_slots_are_ignored():
    task, controller = single_task({1: (("learner",), False, ("learner",), ())}, repeat=1)
    env = NativeRaceTorchRLEnv(task)
    try:
        with pytest.raises(RuntimeError):
            env.step(TensorDict({"agents": {"action": torch.zeros(1, 2)}}, []))
        current = env.reset()
        for action in (torch.zeros(1, 3), torch.zeros(1, 2, dtype=torch.float64),
                       torch.tensor([[0.0, float("nan")]]), torch.tensor([[0.0, 2.0]])):
            current["agents", "action"] = action
            with pytest.raises(ValueError):
                env.step(current)
            assert task.env.tick == 0 and controller.calls == 0
        current = step_mdp(env.step(zero_policy(current)))
        current["agents", "action"] = torch.full((1, 2), float("nan"))
        continuation = env.step(current)["next"]
        assert continuation["agent_steps"].item() == 0
        assert task.env.tick == 2 and controller.calls == 2
    finally:
        env.close()


def test_direct_collector_keeps_retired_slots_and_waits_for_physical_completion():
    events = {1: (("car_0",), False, ("car_0",), ()),
              3: (("car_1",), False, ("car_1",), ()),
              5: ((), True, (), ("car_2", "car_3"))}
    env = NativeRaceTorchRLEnv(team_task(events), reward_mode="team_shared")
    collector = Collector(env, zero_policy, backend="direct", frames_per_batch=6,
                          total_frames=6, reset_at_each_iter=False, set_truncated=False)
    try:
        data = next(iter(collector))
        assert data.batch_size == (6,) and data["agents"].batch_size == (6, 2)
        assert data["agents", "active"].sum().item() == 6
        assert data["next", "done"].flatten().tolist() == [False, False, False, False, True, False]
        assert data["next", "learning", "done"].flatten().tolist() == [False, False, True, True, True, False]
        assert data["next", "learning", "valid"].flatten().tolist() == [True, True, True, False, False, True]
        assert data["collector", "traj_ids"][:5].unique().numel() == 1
        assert data["collector", "traj_ids"][5] != data["collector", "traj_ids"][0]
        # Read team learning flags explicitly; physical continuation contributes
        # no rewards after the learner endpoint. Earlier retired actors retain credit.
        data["agents", "state_value"] = torch.zeros(6, 2, 1)
        data["next", "agents", "state_value"] = torch.zeros(6, 2, 1)
        gae = MultiAgentGAE(gamma=0.9, lmbda=1, value_network=None, time_dim=0)
        gae.set_keys(value=("agents", "state_value"), reward="team_reward",
                     done=("learning", "done"), terminated=("learning", "terminated"),
                     advantage=("agents", "advantage"), value_target=("agents", "value_target"))
        gae(data)
        torch.testing.assert_close(data["agents", "value_target"][0, :, 0], torch.full((2,), 30.215))
        assert data["agents", "value_target"][3:5].eq(0).all()
    finally:
        collector.shutdown()
