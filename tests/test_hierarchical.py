"""Focused HRL contract checks, including the available trained checkpoint bank."""
from pathlib import Path
import pytest
import torch
import yaml

from hierarchical.bank import AdapterBank, PROJECT_ROOT
from agents.common.checkpoints import read_checkpoint, solo_evaluation_actor


@pytest.fixture(scope="module")
def bank():
    torch.set_num_threads(1)
    with (PROJECT_ROOT / 'configs/hierarchical/bank.yaml').open() as f:
        return AdapterBank(yaml.safe_load(f))


def test_real_bank_parity_and_routing(bank, monkeypatch):
    obs = torch.randn(6, bank.obs_dim, generator=torch.Generator().manual_seed(13))
    ids = torch.arange(6)
    expected = torch.cat([a.get_action(obs[i:i+1], deterministic=True)[0] for i, a in enumerate(bank.actors)])
    assert torch.equal(bank(obs, ids), expected)
    before = {k: v.clone() for k, v in bank.state_dict().items()}
    monkeypatch.setattr('hierarchical.bank.read_checkpoint', lambda *a: pytest.fail('step-time checkpoint I/O'))
    for _ in range(5):
        bank(obs, ids.roll(1))
    assert all(torch.equal(v, before[k]) for k, v in bank.state_dict().items())
    assert not any(p.requires_grad for p in bank.parameters())
    assert not bank(obs, ids).requires_grad
    print(bank.accounting())


def test_changed_base_rejected(bank, monkeypatch):
    original = read_checkpoint
    def changed(path):
        c = original(path)
        if c['metadata']['adaptation']['lora']:
            c['metadata']['adaptation']['source_checkpoint']['sha256'] = '0' * 64
        return c
    monkeypatch.setattr('hierarchical.bank.read_checkpoint', changed)
    with pytest.raises(ValueError, match='source hash'):
        AdapterBank({'skills': [{k: v for k, v in e.items() if k != 'sha256'} for e in bank.manifest]})


def test_residual_bank_materializes_only_base_and_preserves_one_hot_actions(bank, monkeypatch):
    from hierarchical.bank import ResidualBank

    def load_base_only(checkpoint, *args):
        assert checkpoint['metadata']['adaptation']['lora'] is None
        return solo_evaluation_actor(checkpoint, *args)

    monkeypatch.setattr('hierarchical.bank.solo_evaluation_actor', load_base_only)
    residual = ResidualBank({'skills': bank.manifest})
    obs = torch.randn(6, bank.obs_dim, generator=torch.Generator().manual_seed(13))
    weights = torch.eye(6)[:, 1:]
    actions, influence = residual(obs, weights, collect_influence=True)
    torch.testing.assert_close(actions, bank(obs, torch.arange(6)), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(actions, residual(obs, weights))
    assert influence
    assert residual.accounting()['tensor_bytes'] < bank.accounting()['tensor_bytes']


def test_layerwise_residual_bank_matches_individual_layers(bank):
    from torch.nn import functional as F
    from hierarchical.bank import ResidualBank

    residual = ResidualBank({'skills': bank.manifest})
    names = [entry['layer'] for entry in residual.layer_contract]
    assert names == list(bank.actors[1]._adapter_keys)
    generator = torch.Generator().manual_seed(23)
    obs = torch.randn(len(bank.manifest), bank.obs_dim, generator=generator)
    one_hot = torch.eye(len(obs))[:, 1:]
    broadcast = one_hot[:, None].expand(-1, len(names), -1)
    torch.testing.assert_close(residual(obs, broadcast), bank(obs, torch.arange(len(obs))), atol=1e-6, rtol=1e-6)
    shared = torch.rand(one_hot.shape, generator=generator) * 2 - 1
    torch.testing.assert_close(residual(obs, shared[:, None].expand_as(broadcast)), residual(obs, shared))

    weights = torch.rand(broadcast.shape, generator=generator) * 2 - 1
    references = []
    for observation, coefficients in zip(obs, weights):
        value = residual.base.encoder(observation[None])
        for name, layer in residual.base.net.named_children():
            if name in names:
                updates = [actor.adapters[0][actor._adapter_keys[name]] for actor in bank.actors[1:]]
                delta = sum(weight * update.scale * (update.B @ update.A)
                            for weight, update in zip(coefficients[names.index(name)], updates))
                value = F.linear(value, layer.weight + delta, layer.bias)
            else:
                value = layer(value)
        references.append(torch.tanh(value))
    action, influence = residual(obs, weights, collect_influence=True)
    torch.testing.assert_close(action, torch.cat(references), atol=2e-6, rtol=2e-6)
    assert set(name.split('/')[0] for name in influence) == set(names)
    assert not any(parameter.requires_grad for parameter in residual.parameters())
    with pytest.raises(ValueError, match='per adapted layer'):
        residual(obs, torch.zeros(len(obs), len(names) + 1, len(bank.manifest) - 1))


@pytest.mark.parametrize('kind', ['logistic_normal', 'positive_gaussian', 'signed_gaussian'])
def test_layerwise_gaussian_transforms_and_joint_inference(kind, monkeypatch):
    from torch.distributions import Normal
    from agents.common.networks import resolve_network_config
    from hierarchical.composition import CompositionActor

    network = resolve_network_config({'network': {'actor_hidden_dims': [4]}}, default_hidden_dims=[4])
    actor = CompositionActor(2, 4, network, {'distribution': kind, 'granularity': 'layerwise'},
                             layers=('first', 'second', 'third'))
    assert actor.action_dim == 9
    obs = torch.zeros(2, 2)
    latent = torch.linspace(-2., 2., 18).reshape(2, 9)
    loc, scale = actor(obs)
    joint, elements = actor.distribution(loc, scale), Normal(loc, scale)
    assert joint.event_shape == (9,)
    torch.testing.assert_close(joint.log_prob(latent), elements.log_prob(latent).sum(dim=-1))
    torch.testing.assert_close(actor.entropy_from_parameters(loc, scale), elements.entropy().sum(dim=-1))

    shaped = latent.reshape(2, 3, 3)
    options = {}
    if kind == 'logistic_normal':
        options['temperature'] = .5
        expected = (torch.cat((shaped, torch.zeros_like(shaped[..., :1])), dim=-1) / .5).softmax(dim=-1)
    elif kind == 'positive_gaussian':
        expected = (shaped.tanh() + 1) / 2
    else:
        expected = shaped.tanh()
    monkeypatch.setattr(actor, 'forward', lambda _: (latent, scale))
    torch.testing.assert_close(actor.inference_coefficients(obs, **options), expected)
    for top_k in (1, 2):
        indices = expected.abs().topk(top_k, dim=-1).indices
        sparse = torch.zeros_like(expected).scatter(-1, indices, expected.gather(-1, indices))
        if actor.spec.convex:
            sparse = sparse / sparse.sum(dim=-1, keepdim=True)
        torch.testing.assert_close(actor.inference_coefficients(obs, top_k=top_k, **options), sparse)
    with torch.random.fork_rng(devices=[]):
        for strategy, shape in (('stochastic', ()), ('monte_carlo', (4,))):
            torch.manual_seed(7)
            expected = actor.coefficients(actor.distribution(latent, scale).sample(shape), **options)
            if shape:
                expected = expected.mean(dim=0)
            torch.manual_seed(7)
            torch.testing.assert_close(actor.inference_coefficients(obs, strategy=strategy, samples=4, **options), expected)


@pytest.mark.parametrize('distribution', ['dirichlet', 'logistic_normal'])
def test_layerwise_baselines_and_configuration(bank, distribution):
    import numpy as np
    from hierarchical.composition import composition_spec
    from hierarchical.selectors import make_selector

    layers = ('0', '2')
    config = {'distribution': distribution, 'granularity': 'layerwise'}
    for kind, backend in (('categorical', 'categorical_bank'), (distribution, 'action_mixture')):
        with pytest.raises(ValueError, match='continuous distribution and shared_residual'):
            composition_spec({'distribution': kind, 'backend': backend, 'granularity': 'layerwise'})
    for selector in ('uniform_all', 'uniform_specialists'):
        fixed = make_selector({'type': selector}, bank.manifest, composition=config, layers=layers).select().coefficients
        np.testing.assert_array_equal(fixed[0], fixed[1])
        np.testing.assert_allclose(fixed.sum(axis=1), 1.)

    base = {entry['name']: int(entry['id'] == 0) for entry in bank.manifest}
    straight = {entry['name']: int(entry['id'] == 1) for entry in bank.manifest}
    for coefficients, dominant in ((base, [0, 0]), ({2: straight, 0: base}, [0, 1])):
        fixed = make_selector({'type': 'fixed_composition', 'coefficients': coefficients},
                              bank.manifest, composition=config, layers=layers).select().coefficients
        np.testing.assert_array_equal(fixed.argmax(axis=-1), dominant)
    def draw():
        return make_selector({'type': 'random_composition'}, bank.manifest, seed=42,
                             composition=config, layers=layers).select().coefficients
    random = draw()
    np.testing.assert_array_equal(random, draw())
    assert not np.array_equal(random[0], random[1])
    if distribution == 'dirichlet':
        rng = np.random.default_rng(42)
        reference = [rng.dirichlet(np.full(6, .3)), rng.dirichlet(np.full(6, .3))]
        np.testing.assert_array_equal(random, np.asarray(reference, dtype=np.float32))


def test_layerwise_cpu_ppo_checkpoint_and_trajectory(tmp_path):
    from copy import deepcopy
    import json
    import numpy as np
    from adapters.native_torchrl import NativeRaceTorchRLEnv
    from core.scenario import load_and_expand_scenario
    from core.task_builder import create_race_task
    from hierarchical.composition import CompositionExecution
    from hierarchical.reporting import write_reports
    from training.algorithms import create_learner, learner_params
    from training.evaluation import run_evaluation_episode

    torch.set_num_threads(1)
    source = 'scenarios/ppo_hierarchical_composition.yaml'
    overrides = ['composition_distribution=logistic_normal']
    global_config = load_and_expand_scenario(source, overrides=overrides)
    config = load_and_expand_scenario(source, overrides=[*overrides, '++hierarchical.composition.granularity=layerwise'])
    config['environment']['max_steps'] = config['evaluation']['max_steps'] = 8
    config['hierarchical']['record_trajectory'] = True
    config['hierarchical']['composition']['influence_every'] = 1

    task = create_race_task(config)
    control = create_race_task(global_config)
    env = NativeRaceTorchRLEnv(task)
    try:
        assert task.bank is control.bank
        spec = task.spec
        layout = spec.observation_contracts[task.aid]['composition_layout']
        assert layout['adapted_layers'] == [layer['layer'] for layer in task.bank.layer_contract] == ['0', '2']
        assert layout['latent_shape'] == [2, 5] and layout['execution_shape'] == [2, 6]
        assert (control.dim, control.action_dim) == (207, 5) and (task.dim, task.action_dim) == (213, 10)
        params = {**learner_params(config, spec, 'ppo'), 'device': 'cpu', 'n_epochs': 1,
                  'batch_size': 4, 'n_steps': 4, 'frames_per_batch': 4}
        agent = create_learner('ppo', spec, params)
        with torch.no_grad():
            rollout = env.rollout(4, agent.collection_policy, break_when_any_done=False)
            assert rollout['raw_action'].shape == (4, 10)
            assert rollout['raw_log_prob'].shape == (4,)
            loc, scale = agent.actor(rollout['agents', 'observation'].squeeze(-2))
            torch.testing.assert_close(rollout['raw_log_prob'], agent.actor.distribution(loc, scale).log_prob(rollout['raw_action']))
        metrics = agent.update(rollout)
        assert all(np.isfinite(value) for value in metrics.values())
        assert 'train/composition/layer/0/mean/straight' in metrics
        assert all(parameter.grad is None for parameter in task.bank.parameters())

        destination = tmp_path / 'layerwise.pt'
        agent.save_checkpoint(destination)
        checkpoint = read_checkpoint(destination)
        assert checkpoint['metadata']['structure']['hierarchy']['composition_layout'] == layout
        assert checkpoint['metadata']['contracts']['actions']['contract']['composition_layout'] == layout
        policy = create_learner('ppo', spec, params, training=False)
        policy.load_for_evaluation(checkpoint)
        mismatched = deepcopy(checkpoint)
        mismatched['metadata']['structure']['hierarchy']['composition_layout']['adapted_layers'].reverse()
        with pytest.raises(ValueError, match='composition_layout'):
            policy.load_for_evaluation(mismatched)
        global_policy = create_learner('ppo', control.spec,
            {**learner_params(global_config, control.spec, 'ppo'), 'device': 'cpu'}, training=False)
        global_path = tmp_path / 'global.pt'
        global_policy.save_checkpoint(global_path)
        with pytest.raises(ValueError, match='Incompatible checkpoint field structure.hierarchy'):
            global_policy.load_for_evaluation(checkpoint)
        with pytest.raises(ValueError, match='Incompatible checkpoint field structure.hierarchy'):
            policy.load_for_evaluation(global_path)

        execution = np.eye(6, dtype=np.float32)[[[1, 2], [0, 2]]]
        actions = iter(execution)
        observations = []

        def next_action(ids, obs):
            observations.append(obs[task.aid][task.bank.obs_dim:task.bank.obs_dim + 12].copy())
            return {task.aid: CompositionExecution(next(actions))}

        episode = run_evaluation_episode(task, next_action, episode=0, seed=42).record
        np.testing.assert_array_equal(observations, [np.zeros(12), execution[0].ravel()])
        report = episode['hierarchical']
        assert report['composition_layout'] == layout
        macros = report['composition_trajectory']
        assert [row['duration_ll_decisions'] for row in macros] == [5, 3]
        assert macros[0]['layer_dominant_options'] == [1, 2]
        assert macros[1]['coefficient_l1_change'] == [2., 0.]
        assert report['metrics']['composition/cross_layer_mean_pairwise_l1'] == 2.
        assert report['metrics']['composition/influence_samples'] == 2
        path = tmp_path / 'evaluation_report.json'
        path.write_text(json.dumps({'episode_results': [episode]}))
        output = tmp_path / 'reports'
        tables = write_reports([path], output)
        rows = {(row['layer'], row['adapter']): row['mean'] for row in tables['composition_coefficients']
                if row['scope'] == 'method'}
        assert rows['0', 'straight'] == .5 and rows['2', 'sweeper'] == 1.
        assert tables['evaluation_comparison'][0]['granularity'] == 'layerwise'
        assert len(list(output.glob('composition_progress_*.svg'))) == 2
    finally:
        env.close()
        control.close()


@pytest.mark.parametrize('constraint', ['convex', 'independent_positive', 'signed'])
def test_action_mixture_matches_individual_policies(bank, monkeypatch, constraint):
    obs = torch.randn(8, bank.obs_dim, generator=torch.Generator().manual_seed(42))
    individual = torch.stack([bank(obs, torch.full((len(obs),), skill)) for skill in range(6)], dim=1)
    weights = torch.cat((torch.eye(6), torch.tensor([[.2, .3, 0., .5, 0., 0.],
                                                    [0., 1e-8, 0., 0., 0., 1.]])))
    if constraint == 'convex':
        weights[-1, -1] -= weights[-1, 1]
        raw = (weights[..., None] * individual).sum(dim=1)
        active = weights != 0
    else:
        weights[:, 0] = 0
        weights[-2, 2] = .9
        if constraint == 'signed':
            weights[-2, 3] = -.8
        base = individual[:, 0]
        raw = base + (weights[:, 1:, None] * (individual[:, 1:] - base[:, None])).sum(dim=1)
        active = weights != 0
        active[:, 0] = True
    calls = []

    def track(actor, skill):
        get_action = actor.get_action

        def deterministic(observations, *, deterministic):
            assert deterministic
            calls.append((skill, len(observations)))
            return get_action(observations, deterministic=True)

        return deterministic

    for skill, actor in enumerate(bank.actors):
        monkeypatch.setattr(actor, 'get_action', track(actor, skill))
    actions, passes, clipped, excess = bank.compose_actions(obs, weights, constraint=constraint)
    torch.testing.assert_close(actions, raw.clamp(-1., 1.))
    torch.testing.assert_close(actions[:6], individual[torch.arange(6), torch.arange(6)], atol=1e-6, rtol=1e-6)
    assert calls == [(skill, int(active[:, skill].sum())) for skill in range(6)]
    assert passes == int(active.sum())
    if constraint != 'convex':
        expected_excess = (raw.abs() - 1).clamp_min(0).amax(dim=1)
        assert clipped == int(expected_excess.count_nonzero())
        assert excess == pytest.approx(float(expected_excess.sum()), abs=1e-6)


@pytest.mark.parametrize('constraint,weight', [('independent_positive', 1.), ('signed', -1.)])
def test_action_mixture_clips_both_controls(bank, monkeypatch, constraint, weight):
    for actor, commands in zip(bank.actors, ((0., 0.), (-.75, .75), (-.75, .75))):
        monkeypatch.setattr(actor, 'get_action',
                            lambda obs, *, deterministic, commands=commands: (obs.new_tensor(commands).expand(len(obs), -1),))
    weights = [[0., weight, weight, 0., 0., 0.], [0., weight, 0., 0., 0., 0.]]
    action, passes, clipped, excess = bank.compose_actions(torch.zeros(2, bank.obs_dim), weights, constraint=constraint)
    torch.testing.assert_close(action, torch.tensor([[-weight, weight], [-.75 * weight, .75 * weight]]))
    assert (passes, clipped, excess) == (5, 1, .5)


@pytest.mark.parametrize('kind', ['dirichlet', 'logistic_normal', 'positive_gaussian', 'signed_gaussian'])
def test_action_mixture_cpu_update_and_checkpoint_contract(tmp_path, kind):
    import numpy as np
    from adapters.native_torchrl import NativeRaceTorchRLEnv
    from core.scenario import load_and_expand_scenario
    from core.task_builder import create_race_task
    from training.algorithms import create_learner, learner_params
    from training.evaluation import run_evaluation_episode

    torch.set_num_threads(1)
    source = 'scenarios/ppo_hierarchical_composition.yaml'
    h2 = load_and_expand_scenario(source, overrides=[f'composition_distribution={kind}'])
    h3 = load_and_expand_scenario(source, overrides=[
        f'composition_distribution={kind}', 'hierarchical.composition.backend=action_mixture'])
    checkpoints = {}
    policies = {}
    for scenario, backend in ((h2, 'shared_residual'), (h3, 'action_mixture')):
        scenario['environment']['max_steps'] = scenario['evaluation']['max_steps'] = 8
        task = create_race_task(scenario)
        env = NativeRaceTorchRLEnv(task)
        try:
            spec = task.spec
            params = {**learner_params(scenario, spec, 'ppo'), 'device': 'cpu', 'n_epochs': 1,
                      'batch_size': 4, 'n_steps': 4, 'frames_per_batch': 4}
            agent = create_learner('ppo', spec, params)
            assert task.backend == backend
            if backend == 'action_mixture':
                assert isinstance(task.bank, AdapterBank)
                assert spec.observation_contracts[task.aid]['composition_backend'] == backend
                assert 'residual_layers' not in spec.observation_contracts[task.aid]
                assert params['_action_contract']['backend'] == backend
                with torch.no_grad():
                    rollout = env.rollout(4, agent.collection_policy, break_when_any_done=False)
                metrics = agent.update(rollout)
                assert metrics and all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
                assert all(p.grad is None for p in task.bank.parameters())
            checkpoint_path = tmp_path / f'{backend}.pt'
            agent.save_checkpoint(checkpoint_path)
            checkpoints[backend] = read_checkpoint(checkpoint_path)
            contract = checkpoints[backend]['metadata']['structure']['hierarchy']
            assert contract['composition']['backend'] == backend
            assert ('residual_layers' in contract) == (backend == 'shared_residual')
            policy = policies[backend] = create_learner('ppo', spec, params, training=False)
            policy.load_for_evaluation(checkpoint_path)
            if backend == 'action_mixture':
                scenario['hierarchical']['record_trajectory'] = True
                if kind == 'logistic_normal':
                    policy.composition_inference.update(strategy='monte_carlo', samples=8, top_k=2, temperature=.5)
                evaluation = create_race_task(scenario, mode='eval')
                try:
                    assert evaluation.bank is task.bank
                    episode = run_evaluation_episode(evaluation, policy.evaluation_actions, episode=0, seed=42,
                                                     inference_policy=policy)
                    report = episode.record['hierarchical']
                    assert report['backend'] == backend
                    convex = task.action_contract.convex
                    macros = report['composition_trajectory']
                    assert [macro['duration_ll_decisions'] for macro in macros] == [5, 3]
                    expected_passes = sum(
                        macro['duration_ll_decisions'] * (np.count_nonzero(macro['coefficients']) + int(not convex))
                        for macro in macros)
                    assert report['metrics']['hierarchical/ll_policy_forward_passes_per_decision'] == expected_passes / 8
                    assert report['metrics']['hierarchical/bank_tensor_storage_bytes'] > 0
                    assert report['metrics']['hierarchical/ll_inference_seconds_episode'] > 0
                    assert 'composition/influence_samples' not in report['metrics']
                    assert ('composition/action_clipping_fraction' in report['metrics']) == (not task.action_contract.convex)
                finally:
                    evaluation.close()
        finally:
            env.close()
    for backend, other in (('shared_residual', 'action_mixture'), ('action_mixture', 'shared_residual')):
        with pytest.raises(ValueError, match='Incompatible checkpoint field structure.hierarchy'):
            policies[backend].load_for_evaluation(checkpoints[other])


def test_action_mixture_backend_configuration():
    from hierarchical.composition import composition_spec

    assert composition_spec({}).backend == 'categorical_bank'
    expected = composition_spec({'distribution': 'dirichlet'})
    assert expected.backend == 'shared_residual'
    for kind in ('dirichlet', 'logistic_normal', 'positive_gaussian', 'signed_gaussian'):
        default = composition_spec({'distribution': kind})
        mixture = composition_spec({'distribution': kind, 'backend': 'action_mixture'})
        assert {**default.contract, 'backend': 'action_mixture'} == mixture.contract
        assert mixture.action_dim == default.action_dim
    for kind, backend in (('categorical', 'action_mixture'), ('categorical', 'shared_residual'),
                          ('dirichlet', 'categorical_bank'), ('signed_gaussian', 'unknown')):
        with pytest.raises(ValueError, match='backend contract disagree'):
            composition_spec({'distribution': kind, 'backend': backend})
    with pytest.raises(ValueError, match='Layer influence sampling'):
        composition_spec({'distribution': 'dirichlet', 'backend': 'action_mixture', 'influence_every': 1})


def test_dirichlet_native_spec_and_deterministic_sampling(tmp_path):
    import numpy as np
    from adapters.native_torchrl import NativeRaceTorchRLEnv
    from core.scenario import load_and_expand_scenario
    from core.task_builder import create_race_task
    from torchrl.envs.utils import check_env_specs
    from training.algorithms import create_learner, learner_params
    from training.evaluation import run_evaluation_episode

    scenario = load_and_expand_scenario('scenarios/ppo_hierarchical_composition.yaml')
    scenario['environment']['max_steps'] = 8
    task = create_race_task(scenario)
    env = NativeRaceTorchRLEnv(task)
    try:
        params = learner_params(scenario, task.spec, 'ppo')
        agent = create_learner('ppo', task.spec, {**params, 'device': 'cpu'})
        check_env_specs(env, seed=42)
        observation = task.reset(seed=42).observations['car_0']
        sample = agent.sample_batch(observation[None], deterministic=True)
        executed = agent.evaluation_actions(['car_0'], {'car_0': observation})
        torch.testing.assert_close(torch.from_numpy(sample.actions[0]),
                                   torch.from_numpy(executed['car_0'].coefficients))
        assert torch.from_numpy(sample.log_probs).isfinite().all()
        task.step(executed)
        assert task.metrics()['composition/influence_samples'] == 0
        assert not hasattr(task, 'composition_trace')
        checkpoint = tmp_path / 'composition.pt'
        agent.save_checkpoint(checkpoint)
    finally:
        env.close()

    scenario['hierarchical']['record_trajectory'] = True
    scenario['hierarchical']['composition']['influence_every'] = 1
    scenario['evaluation']['max_steps'] = 8
    task = create_race_task(scenario, mode='eval')
    try:
        params = learner_params(scenario, task.spec, 'ppo')
        policy = create_learner('ppo', task.spec, {**params, 'device': 'cpu'}, training=False)
        policy.load_for_evaluation(checkpoint)
        actions = iter((np.array([.6, .4, 0, 0, 0, 0]), np.array([0, 0, .75, .25, 0, 0])))
        diagnostic = run_evaluation_episode(task, lambda ids, obs: {'car_0': next(actions)},
                                            episode=0, seed=42).record['hierarchical']
        macros, trace = diagnostic['composition_trajectory'], diagnostic['trajectory']
        assert diagnostic['metrics']['composition/influence_samples'] == 2
        assert [row['duration_ll_decisions'] for row in macros] == [5, 3]
        assert macros[1]['duration_seconds'] == pytest.approx(sum(row['decision_dt'] for row in trace[-3:]))
        assert [row['hl_decision_index'] for row in trace] == [0]*5 + [1]*3
        assert all('coefficients' not in row for row in trace)
        assert macros[1]['coefficients'] == pytest.approx([0, 0, .75, .25, 0, 0])
        assert macros[0]['coefficient_l1_change'] is None
        assert macros[1]['coefficient_l1_change'] == pytest.approx(2.)
        assert macros[1]['previous_dominant_option'] == 0
        assert macros[1]['dominant_option'] == 2 and macros[1]['dominant_changed']
        assert 1 < macros[1]['effective_residual_adapters'] < 2
        assert 'geometry' in trace[-1] and 'speed' in trace[-1]
    finally:
        task.close()


def test_layerwise_dirichlet_joint_distribution_and_inference(monkeypatch):
    from torch.distributions import Dirichlet
    from agents.common.networks import resolve_network_config
    from hierarchical.composition import CompositionActor

    network = resolve_network_config({'network': {'actor_hidden_dims': [4]}}, default_hidden_dims=[4])
    actor = CompositionActor(2, 5, network, {'distribution': 'dirichlet', 'granularity': 'layerwise'},
                             layers=('first', 'second', 'third'))
    obs = torch.zeros(2, 3, 2)
    assert actor(obs)[0].shape == (2, 3, 15)
    concentration = torch.linspace(.3, 1.9, 90).reshape(2, 3, 3, 5)
    monkeypatch.setattr(actor, 'forward', lambda _: (concentration.flatten(-2),))
    joint = actor.distribution(*actor(obs))
    reference = Dirichlet(concentration)
    assert joint.batch_shape == (2, 3) and joint.event_shape == (15,)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(29)
        expected = reference.sample((4, 5))
        torch.manual_seed(29)
        sample = joint.sample((4, 5))
        assert sample.shape == (4, 5, 2, 3, 15)
        coefficients = actor.coefficients(sample)
        torch.testing.assert_close(coefficients, expected)
        assert not torch.equal(coefficients[..., 0, :], coefficients[..., 1, :])
        torch.testing.assert_close(joint.log_prob(sample), reference.log_prob(expected).sum(-1))
        torch.testing.assert_close(joint.entropy(), reference.entropy().sum(-1))
        torch.manual_seed(11)
        expected_mc = reference.sample((7,)).mean(0)
        torch.manual_seed(11)
        torch.testing.assert_close(actor.inference_coefficients(obs, strategy='monte_carlo', samples=7), expected_mc)
        torch.manual_seed(17)
        expected_stochastic = reference.sample()
        torch.manual_seed(17)
        torch.testing.assert_close(actor.inference_coefficients(obs, strategy='stochastic'), expected_stochastic)
    assert joint.expand((4, 2, 3)).mean.shape == (4, 2, 3, 15)
    torch.testing.assert_close(joint.deterministic_sample, reference.mean.flatten(-2))
    torch.testing.assert_close(actor.inference_coefficients(obs), reference.mean)
    for k in (1, 2):
        weights, indices = reference.mean.topk(k, dim=-1)
        expected = torch.zeros_like(reference.mean).scatter(-1, indices, weights / weights.sum(-1, keepdim=True))
        torch.testing.assert_close(actor.inference_coefficients(obs, top_k=k), expected)
    with pytest.raises(ValueError, match='Temperature applies only to logistic-normal'):
        actor.inference_coefficients(obs, temperature=.5)


def test_layerwise_dirichlet_native_collector_update_and_checkpoint(tmp_path):
    from copy import deepcopy
    import numpy as np
    from adapters.native_torchrl import NativeRaceTorchRLEnv
    from core.scenario import load_and_expand_scenario
    from core.task_builder import create_race_task
    from torchrl.collectors import Collector
    from torchrl.envs.utils import check_env_specs
    from training.algorithms import create_learner, learner_params

    torch.set_num_threads(1)
    source = 'scenarios/ppo_hierarchical_composition.yaml'
    layerwise = '++hierarchical.composition.granularity=layerwise'
    scenario = load_and_expand_scenario(source, overrides=[layerwise])
    scenario['environment']['max_steps'] = 8
    task = create_race_task(scenario)
    env = NativeRaceTorchRLEnv(task)
    try:
        spec = task.spec
        layout = spec.observation_contracts[task.aid]['composition_layout']
        assert layout['adapted_layers'] == ['0', '2']
        assert layout['sampled_action_shape'] == layout['execution_shape'] == [2, 6]
        assert (task.dim, task.action_dim) == (213, 12)
        check_env_specs(env, seed=42)

        action_spec = env.full_action_spec['agents', 'action']
        for derived in (action_spec.clone(), action_spec.to(torch.float64), action_spec.expand(3, 1, 12)[0],
                        torch.stack([action_spec, action_spec]).unbind()[0],
                        torch.index_select(action_spec.expand(2, 1, 12), 0, torch.tensor([1]))):
            sample = derived.rand((4,))
            assert derived.is_in(sample)
            assert derived.is_in(derived.zero())
            assert derived.is_in(derived.project(torch.zeros_like(sample)))
            assert not derived.is_in(torch.full_like(sample, 1 / 12))

        observation = task.reset(seed=42).observations[task.aid]
        with pytest.raises(ValueError, match='simplex in each coefficient vector'):
            task.step({task.aid: np.full(12, 1 / 12, dtype=np.float32)})
        params = {**learner_params(scenario, spec, 'ppo'), 'device': 'cpu', 'n_epochs': 1,
                  'batch_size': 4, 'n_steps': 4, 'frames_per_batch': 4}
        agent = create_learner('ppo', spec, params)
        sample = agent.sample_batch(observation[None], deterministic=True)
        evaluated = agent.evaluation_actions([task.aid], {task.aid: observation})[task.aid].coefficients
        np.testing.assert_allclose(sample.actions[0], evaluated.reshape(-1))
        evaluation_step = task.step(agent.evaluation_actions([task.aid], {task.aid: observation}))
        np.testing.assert_array_equal(evaluation_step.decisions[task.aid].action_normalized, evaluated.ravel())

        collector = Collector(env, agent.collection_policy, backend='direct', frames_per_batch=4, total_frames=4,
                              use_buffers=True, auto_register_policy_transforms=False)
        try:
            rollout = next(iter(collector))
            assert rollout['raw_action'].shape == (4, 12) and rollout['raw_log_prob'].shape == (4,)
            torch.testing.assert_close(rollout['raw_action'], rollout['action'])
            with torch.no_grad():
                parameters = agent.actor(rollout['agents', 'observation'].squeeze(-2))
                expected = agent.actor.distribution(*parameters).log_prob(rollout['raw_action'])
            torch.testing.assert_close(rollout['raw_log_prob'], expected)
            metrics = agent.update(rollout)
            assert all(np.isfinite(value) for value in metrics.values())
            for layer in layout['adapted_layers']:
                assert f'train/composition/layer/{layer}/concentration/base' in metrics
                assert f'train/composition/layer/{layer}/mean/base' in metrics
        finally:
            collector.shutdown()

        path = tmp_path / 'layerwise-dirichlet.pt'
        agent.save_checkpoint(path)
        checkpoint = read_checkpoint(path)
        hierarchy = checkpoint['metadata']['structure']['hierarchy']
        assert hierarchy['composition_layout'] == layout
        assert hierarchy['composition']['likelihood'] == 'composition_joint_layerwise_dirichlet'
        policy = create_learner('ppo', spec, params, training=False)
        policy.load_for_evaluation(checkpoint)
        mismatched = deepcopy(checkpoint)
        mismatched['metadata']['structure']['hierarchy']['composition_layout']['adapted_layers'].reverse()
        with pytest.raises(ValueError, match='composition_layout'):
            policy.load_for_evaluation(mismatched)
        for overrides in ([], ['composition_distribution=logistic_normal', layerwise]):
            control = load_and_expand_scenario(source, overrides=overrides)
            other_task = create_race_task(control)
            try:
                other_params = {**learner_params(control, other_task.spec, 'ppo'), 'device': 'cpu'}
                other_policy = create_learner('ppo', other_task.spec, other_params, training=False)
                with pytest.raises(ValueError, match='Incompatible checkpoint'):
                    other_policy.load_for_evaluation(checkpoint)
            finally:
                other_task.close()
    finally:
        env.close()


def test_adaptive_duration_joint_distribution_and_inference(monkeypatch):
    from torch.distributions import Categorical, Normal
    from agents.common.networks import resolve_network_config
    from hierarchical.composition import CompositionActor, hierarchical_action_spec

    composition = {'distribution': 'logistic_normal'}
    hierarchy = {'duration_mode': 'learned', 'composition': composition}
    spec = hierarchical_action_spec(hierarchy)
    assert spec.durations == (1, 5, 10, 20, 40)
    for choices in ([], [1, 1], [0, 5], [True, 5], [1, 2.5]):
        with pytest.raises(ValueError, match='unique positive integers'):
            hierarchical_action_spec({**hierarchy, 'duration_choices': choices})
    assert hierarchical_action_spec({**hierarchy, 'duration_choices': [20, 1]}).durations == (20, 1)
    for override, width in (({'distribution': 'categorical'}, 2), ({'distribution': 'dirichlet'}, 7),
                            ({'granularity': 'layerwise'}, 11), ({'backend': 'action_mixture'}, 6)):
        resolved = hierarchical_action_spec({**hierarchy, 'composition': {**composition, **override}},
                                            layers=('0', '2'), n_skills=6)
        assert resolved.action_dim == width
    with pytest.raises(ValueError, match='requires a learned selector'):
        hierarchical_action_spec({**hierarchy, 'selector': {'type': 'uniform_all'}})

    network = resolve_network_config({'network': {'actor_hidden_dims': [4]}}, default_hidden_dims=[4])
    actor = CompositionActor(2, 6, network, composition, spec=spec)
    obs = torch.ones(2, 3, 2)
    loc, scale, logits = actor(obs)
    assert loc.shape == scale.shape == logits.shape == (2, 3, 5)
    torch.testing.assert_close(logits, torch.zeros_like(logits))
    logits = logits.detach().clone()
    logits[..., 3] = 2
    monkeypatch.setattr(actor, 'forward', lambda _: (loc, scale, logits))
    distribution = actor.distribution(loc, scale, logits)
    assert distribution.event_shape == (6,) and distribution.batch_shape == (2, 3)
    sample = distribution.sample((4, 7))
    assert sample.shape == (4, 7, 2, 3, 6)
    assert actor.valid_action(sample)
    normal, categorical = Normal(loc, scale), Categorical(logits=logits)
    torch.testing.assert_close(distribution.log_prob(sample),
        normal.log_prob(sample[..., :-1]).sum(-1) + categorical.log_prob(sample[..., -1].long()))
    torch.testing.assert_close(distribution.entropy(), normal.entropy().sum(-1) + categorical.entropy())
    for index in (-1, .5, 5, float('nan')):
        bad = sample.clone()
        bad[..., -1] = index
        assert not actor.valid_action(bad)
        with pytest.raises(ValueError, match='categorical duration index'):
            distribution.log_prob(bad)
    with pytest.raises(ValueError, match='action shape'):
        distribution.log_prob(sample[..., :-1])
    coefficients, chosen, entropy = actor.inference_action(obs, top_k=2)
    torch.testing.assert_close(coefficients.sum(-1), torch.ones_like(entropy))
    torch.testing.assert_close(chosen, categorical.mode)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(12)
        expected = distribution.sample()
        torch.manual_seed(12)
        coefficients, chosen, _ = actor.inference_action(obs, strategy='stochastic')
        torch.testing.assert_close(coefficients, actor.coefficients(expected))
        torch.testing.assert_close(chosen, expected[..., -1].long())
        torch.manual_seed(13)
        latent = distribution.routing.sample((7,))
        reference = torch.cat((latent, torch.zeros_like(latent[..., :1])), dim=-1).softmax(-1).mean(0)
        torch.manual_seed(13)
        coefficients, chosen, _ = actor.inference_action(obs, strategy='monte_carlo', samples=7)
        torch.testing.assert_close(coefficients, reference)
        torch.testing.assert_close(chosen, categorical.mode)


def test_adaptive_duration_macro_collector_update_and_checkpoint(tmp_path, monkeypatch):
    from copy import deepcopy
    import json
    import numpy as np
    from adapters.native_torchrl import NativeRaceTorchRLEnv
    from agents.common.checkpoints import capture_rng, optimization_contract, RESUME_BOUNDARY
    from application.checkpoints import validate_resume_experiment
    from core.provenance import collect_map_protocols
    from core.scenario import load_and_expand_scenario
    from core.task_builder import create_race_task
    from hierarchical.composition import CompositionExecution
    from hierarchical.reporting import summarize
    from torchrl.collectors import Collector
    from torchrl.envs.utils import check_env_specs
    from training.algorithms import create_learner, learner_params
    from training.evaluation import hierarchical_return_means, run_evaluation_episode

    torch.set_num_threads(1)
    source = 'scenarios/ppo_hierarchical_composition.yaml'
    h2 = ['composition_distribution=logistic_normal', 'composition_schedule=k20']
    cost = .0005
    coefficient_costs = {'temporal_cost': .001, 'sparsity_cost': .002, 'magnitude_cost': .003}
    scenario = load_and_expand_scenario(source, overrides=[*h2, '++hierarchical.duration_mode=learned',
        f'++hierarchical.regularization.decision_cost={cost}'])
    scenario['hierarchical']['regularization'].update(coefficient_costs)
    scenario['environment']['max_steps'] = 8
    scenario['evaluation']['max_steps'] = 8
    scenario['hierarchical']['record_trajectory'] = True
    task = create_race_task(scenario)
    env = NativeRaceTorchRLEnv(task)
    try:
        spec = task.spec
        assert (task.dim, task.action_dim) == (207, 6)
        assert spec.observation_contracts[task.aid]['duration'] == task.duration_layout
        check_env_specs(env, seed=42)
        actions_spec = env.full_action_spec['agents', 'action'].to(torch.float64)
        random = actions_spec.rand((11,))
        assert actions_spec.is_in(random)
        random[..., -1] = 1.5
        assert not actions_spec.is_in(random)
        assert not actions_spec.is_in(random[..., :-1])

        task.reset(seed=42)
        with pytest.raises(ValueError, match='categorical duration index'):
            task.step({task.aid: np.array([0., 0., 0., 0., 0., .5])})
        assert task.metrics()['hierarchical/decision_cost_total'] == 0.
        assert task.metrics()['regularization/macro_cost'] == 0.
        original_step = task.task.step
        rewards = []

        def low_step(*args, **kwargs):
            result = original_step(*args, **kwargs)
            rewards.append(result.decisions[task.aid].individual_reward)
            return result

        monkeypatch.setattr(task.task, 'step', low_step)
        expected_costs = {key: [] for key in coefficient_costs}
        expected_raw_macro = []
        for index, requested, actual, latent, penalties in (
                (1, 5, 5, 0., (0., 5 / 6, 1 / 36)),
                (4, 40, 3, np.log(2.), (5 / 21, 40 / 49, 1 / 49))):
            start = len(rewards)
            action = np.array([latent, 0., 0., 0., 0., index], dtype=np.float32)
            step = task.step({task.aid: action})
            decision = step.decisions[task.aid]
            np.testing.assert_array_equal(decision.action_normalized, action)
            assert len(rewards) - start == step.ll_decisions == actual and step.agent_steps == 1
            assert decision.info['hierarchical']['requested_duration'] == requested
            assert decision.info['hierarchical']['discount'] == pytest.approx(task.gamma ** actual)
            expected_raw_macro.append(sum(task.gamma ** i * r for i, r in enumerate(rewards[start:])))
            for (key, weight), penalty in zip(coefficient_costs.items(), penalties):
                exposure = 1 if key == 'temporal_cost' else sum(task.gamma ** i for i in range(actual))
                expected_costs[key].append(weight * penalty * exposure)
                assert decision.reward_components[f'hl_{key}'] == pytest.approx(-expected_costs[key][-1])
            assert decision.individual_reward == pytest.approx(
                expected_raw_macro[-1] - cost - sum(values[-1] for values in expected_costs.values()))
            assert decision.reward_components['hl_decision_cost'] == -cost
        assert task.episode_ll == 8 and task.episode_hl == 2
        accounting = task.metrics()
        raw_discounted = sum(task.gamma ** i * r for i, r in enumerate(rewards))
        discounted_cost = cost * (1 + task.gamma ** 5)
        assert accounting['hierarchical/return_ll_undiscounted'] == pytest.approx(sum(rewards))
        assert accounting['hierarchical/return_ll_globally_discounted'] == pytest.approx(raw_discounted)
        assert accounting['hierarchical/decision_cost_total'] == 2 * cost
        assert accounting['hierarchical/decision_cost_globally_discounted'] == pytest.approx(discounted_cost)
        macro_cost = 2 * cost + sum(sum(values) for values in expected_costs.values())
        global_cost = discounted_cost + sum(first + task.gamma ** 5 * second
                                            for first, second in expected_costs.values())
        assert accounting['regularization/macro_cost'] == pytest.approx(macro_cost)
        assert accounting['regularization/globally_discounted_cost'] == pytest.approx(global_cost)
        assert accounting['hierarchical/return_macro_unregularized_sum'] == pytest.approx(sum(expected_raw_macro))
        assert accounting['hierarchical/return_macro_regularized_sum'] == pytest.approx(sum(expected_raw_macro) - macro_cost)
        assert accounting['hierarchical/return_regularized_globally_discounted'] == pytest.approx(raw_discounted - global_cost)
        params = {**learner_params(scenario, spec, 'ppo'), 'device': 'cpu', 'n_epochs': 1,
                  'batch_size': 4, 'n_steps': 4, 'frames_per_batch': 4}
        agent = create_learner('ppo', spec, params)
        collector = Collector(env, agent.collection_policy, backend='direct', frames_per_batch=4, total_frames=4,
                              use_buffers=True, auto_register_policy_transforms=False)
        try:
            batch = next(iter(collector))
            assert batch['raw_action'].shape == (4, 6) and batch['raw_log_prob'].shape == (4,)
            torch.testing.assert_close(batch['raw_action'], batch['action'])
            with torch.no_grad():
                distribution = agent.actor.distribution(*agent.actor(batch['agents', 'observation'].squeeze(-2)))
                torch.testing.assert_close(batch['raw_log_prob'], distribution.log_prob(batch['raw_action']))
            actual = int(batch['next', 'steps_to_next_obs'].sum())
            assert actual == int((batch['next', 'decision_steps'] - batch['decision_steps']).sum())
            metrics = agent.update(batch)
            assert metrics['train/rollout_steps'] == actual and metrics['train/rollout_agent_samples'] == 4
            assert all(np.isfinite(value) for value in metrics.values())
        finally:
            collector.shutdown()

        path = tmp_path / 'adaptive.pt'
        state = {'boundary': RESUME_BOUNDARY, 'optimizer': agent.optimizer.state_dict(),
                 'optimization_contract': optimization_contract(agent), 'scheduler': None,
                 'schedule_progress': 0., 'progress': {}, 'budget': {}, 'rng': capture_rng(),
                 'hooks': {}, 'recovery_seed': 42}
        agent.save_checkpoint(path, training_state=state, configuration=scenario,
                              provenance={'map_protocols': collect_map_protocols(scenario['environment'])})
        checkpoint = read_checkpoint(path)
        contract = checkpoint['metadata']['structure']['hierarchy']
        assert contract['duration'] == task.duration_layout and 'interval' not in contract
        assert checkpoint['metadata']['provenance']['high_level_reward'] == task.high_level_reward
        validate_resume_experiment(checkpoint['metadata'], scenario)
        agent.resume_training(checkpoint)
        changed = deepcopy(scenario)
        changed['hierarchical']['regularization']['temporal_cost'] *= 2
        with pytest.raises(ValueError, match='high_level_reward'):
            validate_resume_experiment(checkpoint['metadata'], changed)
        h6a = deepcopy(changed)
        h6a['hierarchical']['regularization'] = {'decision_cost': cost, **dict.fromkeys(coefficient_costs, 0.)}
        legacy = deepcopy(checkpoint)
        legacy['metadata']['provenance']['high_level_reward'] = {
            'decision_cost': cost, 'convention': 'discounted_ll_sum_minus_cost_at_macro_start_v1'}
        validate_resume_experiment(legacy['metadata'], h6a)
        old_policy = create_learner('ppo', spec, {**params, 'hierarchical': h6a['hierarchical']})
        old_policy.resume_training(legacy)
        unregularized = deepcopy(scenario)
        del unregularized['hierarchical']['regularization']
        with pytest.raises(ValueError, match='high_level_reward'):
            validate_resume_experiment(checkpoint['metadata'], unregularized)
        policy = create_learner('ppo', spec, {**params, 'hierarchical': unregularized['hierarchical']}, training=False)
        policy.load_for_evaluation(path)
        with pytest.raises(ValueError, match='high_level_reward'):
            policy.resume_training(checkpoint)
        mismatched = deepcopy(checkpoint)
        mismatched['metadata']['provenance']['high_level_reward']['convention'] = 'different'
        with pytest.raises(ValueError, match='high_level_reward'):
            agent.resume_training(mismatched)
        mismatched = deepcopy(checkpoint)
        mismatched['metadata']['structure']['hierarchy']['duration']['choices_ll_decisions'].reverse()
        with pytest.raises(ValueError, match='duration'):
            policy.load_for_evaluation(mismatched)
        fixed = load_and_expand_scenario(source, overrides=h2)
        fixed_task = create_race_task(fixed)
        try:
            fixed_params = {**learner_params(fixed, fixed_task.spec, 'ppo'), 'device': 'cpu'}
            fixed_policy = create_learner('ppo', fixed_task.spec, fixed_params, training=False)
            with pytest.raises(ValueError, match='Incompatible checkpoint'):
                fixed_policy.load_for_evaluation(path)
        finally:
            fixed_task.close()

        evaluation = create_race_task(scenario, mode='eval')
        try:
            def action_fn(ids, obs):
                index = 1 if evaluation.episode_hl == 0 else 4
                learned = policy.evaluation_actions(ids, obs)[task.aid]
                return {task.aid: CompositionExecution(learned.coefficients, index, learned.joint_entropy)}

            result = run_evaluation_episode(evaluation, action_fn, episode=0, seed=42)
            episode = result.record
            means = hierarchical_return_means([episode])
            assert result.facts.agents[task.aid].reward_total == pytest.approx(means['mean_return_macro_regularized_sum'])
            assert means['mean_return_macro_unregularized_sum'] == means['mean_return_macro_discounted_sum']
            assert means['decision_cost_per_ll_decision'] == 2 * cost / 8
            assert means['regularization/temporal_cost/mean_penalty'] >= 0.
            record = episode['hierarchical']
            assert 'interval' not in record and record['duration'] == task.duration_layout
            trajectory = record['composition_trajectory']
            assert [row['requested_duration_ll_decisions'] for row in trajectory] == [5, 40]
            assert [row['duration_ll_decisions'] for row in trajectory] == [5, 3]
            assert [row['decision_cost'] for row in trajectory] == [cost, cost]
            assert trajectory[0]['regularization']['temporal_cost']['penalty'] == 0.
            report = tmp_path / 'evaluation_report.json'
            report.write_text(json.dumps({'episode_results': [episode]}))
            summary = summarize([report])['evaluation_comparison'][0]
            assert summary['evaluation_decision_cost'] == cost
            assert summary['evaluation_temporal_cost'] == coefficient_costs['temporal_cost']
            assert summary['regularization/macro_cost'] == means['regularization/macro_cost']
            assert summary['duration_mode'] == 'learned' and summary['interval'] is None
            assert summary['duration/early_termination_fraction'] == .5
            assert summary['duration/execution_ll_decisions/40'] == 3
            assert summary['duration/hl_decisions_per_ll_decision'] == .25
            assert np.isfinite(summary['duration/joint_policy_entropy'])
            policy.composition_inference['strategy'] = 'stochastic'
            obs = evaluation.reset(seed=42).observations
            policy.begin_evaluation_episode(42)
            first = policy.evaluation_actions([task.aid], obs)[task.aid]
            policy.begin_evaluation_episode(42)
            second = policy.evaluation_actions([task.aid], obs)[task.aid]
            assert first.duration_index == second.duration_index
            np.testing.assert_array_equal(first.coefficients, second.coefficients)
        finally:
            evaluation.close()
    finally:
        env.close()


@pytest.mark.parametrize('kind,architecture,width', [
    ('categorical', None, 2),
    ('dirichlet', None, 7),
    ('dirichlet', 'layerwise', 13),
    ('signed_gaussian', 'action_mixture', 6),
    ('logistic_normal', 'layerwise', 11),
])
def test_generalized_adaptive_actions_and_cpu_update(kind, architecture, width, monkeypatch, tmp_path):
    from copy import deepcopy
    import numpy as np
    from torch.distributions import Categorical, Dirichlet, Normal
    from torchrl.collectors import Collector
    from torchrl.envs.utils import check_env_specs
    from adapters.native_torchrl import NativeRaceTorchRLEnv
    from agents.common.checkpoints import RESUME_BOUNDARY, capture_rng, optimization_contract
    from agents.torchrl_updates import loss_forward, update_metric_names
    from core.scenario import load_and_expand_scenario
    from core.task_builder import create_race_task
    from training.algorithms import create_learner, learner_params
    from training.evaluation import run_evaluation_episode

    torch.set_num_threads(1)
    categorical = kind == 'categorical'
    source = 'ppo_hierarchical_continual_k20' if categorical else 'ppo_hierarchical_composition'
    overrides = ['++hierarchical.duration_mode=learned']
    if not categorical:
        overrides.append(f'composition_distribution={kind}')
    if architecture == 'layerwise':
        overrides.append('++hierarchical.composition.granularity=layerwise')
    elif architecture == 'action_mixture':
        overrides.append('hierarchical.composition.backend=action_mixture')
    entropy_weights = {}
    if kind == 'dirichlet':
        entropy_weights = ({'routing_entropy_coef': .03, 'duration_entropy_coef': 0., 'normalize_layer_entropy': True}
                           if architecture == 'layerwise' else {'routing_entropy_coef': 0., 'duration_entropy_coef': .02})
        overrides.extend(f'++hierarchical.regularization.{key}={str(value).lower()}'
                         for key, value in entropy_weights.items())
    scenario = load_and_expand_scenario(f'scenarios/{source}.yaml', overrides=overrides)
    scenario['environment']['max_steps'] = scenario['evaluation']['max_steps'] = 8
    scenario['hierarchical']['record_trajectory'] = True
    task = create_race_task(scenario)
    env = NativeRaceTorchRLEnv(task)
    try:
        assert task.action_dim == width
        assert task.dim == (213 if architecture == 'layerwise' else 207)
        check_env_specs(env, seed=42)
        action_spec = env.full_action_spec['agents', 'action']
        derived = torch.stack([action_spec, action_spec]).unbind()[0].clone()
        if not categorical:
            derived = derived.to(torch.float64)
        random = derived.rand((3, 2))
        assert random.shape == (3, 2, 1, width) and derived.is_in(random)
        if kind == 'dirichlet':
            bad = random.clone()
            bad[..., :-1] = 0.
            assert not derived.is_in(bad)
            assert derived.is_in(derived.project(bad))
        elif categorical:
            bad = random.clone()
            bad[..., 0] = task.n_skills
            assert not derived.is_in(bad)
        random[..., -1] = len(task.action_contract.durations)
        assert not derived.is_in(random)

        params = {**learner_params(scenario, task.spec, 'ppo'), 'device': 'cpu', 'n_epochs': 1,
                  'batch_size': 4, 'n_steps': 4, 'frames_per_batch': 4}
        agent = create_learner('ppo', task.spec, params)
        if entropy_weights:
            head = [module for module in agent.actor.modules() if isinstance(module, torch.nn.Linear)][-1]
            n_durations = len(task.action_contract.durations)
            with torch.no_grad():
                head.bias[-n_durations:].copy_(torch.linspace(-.7, .9, n_durations))
        observations = torch.zeros(2, 3, task.dim)
        with torch.no_grad():
            parameters = agent.actor(observations)
            distribution = agent.actor.distribution(*parameters)
            sample = distribution.sample((4, 2))
            assert sample.shape == (4, 2, 2, 3, width)
            assert sample.dtype == (torch.int64 if categorical else torch.float32)
            assert agent.actor.valid_action(sample)
            duration = Categorical(logits=parameters[-1])
            if categorical:
                route = Categorical(logits=parameters[0].squeeze(-2))
                log_prob, entropy = route.log_prob(sample[..., 0]), route.entropy()
            elif kind == 'dirichlet':
                concentration = parameters[0].unflatten(-1, (-1, task.n_skills))
                reference = Dirichlet(concentration)
                routing = sample[..., :-1].unflatten(-1, (-1, task.n_skills))
                log_prob, entropy = reference.log_prob(routing).sum(-1), reference.entropy().sum(-1)
                torch.testing.assert_close(distribution.mode[..., :-1], reference.mean.flatten(-2))
            else:
                route = Normal(*parameters[:2])
                log_prob, entropy = route.log_prob(sample[..., :-1]).sum(-1), route.entropy().sum(-1)
            torch.testing.assert_close(distribution.log_prob(sample), log_prob + duration.log_prob(sample[..., -1].long()))
            torch.testing.assert_close(distribution.entropy(), entropy + duration.entropy())
            torch.testing.assert_close(distribution.mode[..., -1].long(), duration.mode)
            malformed = sample.clone()
            if categorical:
                malformed[..., 0] = task.n_skills
            elif kind == 'dirichlet':
                malformed[..., 0] = 2
            else:
                malformed[..., -1] = 1.5
            with pytest.raises(ValueError):
                distribution.log_prob(malformed)
        if categorical:
            from hierarchical.composition import validate_inference

            for strategy, k, temperature in (('monte_carlo', None, None), ('representative', 1, None),
                                              ('representative', None, .5)):
                with pytest.raises(ValueError, match='only supports representative and stochastic'):
                    validate_inference(kind, strategy, 4, k, temperature)

        observation = task.reset(seed=42).observations[task.aid]
        action = agent.predict(observation)
        if categorical:
            output = agent.sample_batch(observation[None], deterministic=True)
            assert output.actions.dtype == output.raw_actions.dtype == np.int64
            np.testing.assert_array_equal(output.actions[0], action)
        action[-1] = 4
        if architecture == 'action_mixture':
            # Force clipping without depending on a map-specific observation.
            for actor, values in zip(task.bank.actors, [(0., 0.)] + [(.75, -.75)] * (task.n_skills - 1)):
                monkeypatch.setattr(actor, 'get_action',
                                    lambda obs, deterministic, v=values: (obs.new_tensor(v).expand(len(obs), -1),))
            action[:-1] = 3
        macro = task.step({task.aid: action})
        decision = macro.decisions[task.aid]
        assert decision.info['hierarchical']['requested_duration'] == 40
        assert decision.info['hierarchical']['duration'] == macro.ll_decisions == 8
        np.testing.assert_array_equal(decision.action_normalized, action)
        if architecture == 'action_mixture':
            assert task.metrics()['composition/action_clipping_fraction'] == 1.
            assert task.metrics()['hierarchical/ll_policy_forward_passes_per_decision'] == task.n_skills
        if categorical:
            agent.composition_inference['strategy'] = 'stochastic'
            obs = {task.aid: observation}
            agent.begin_evaluation_episode(123)
            first = agent.evaluation_actions([task.aid], obs)[task.aid]
            agent.begin_evaluation_episode(123)
            again = agent.evaluation_actions([task.aid], obs)[task.aid]
            assert (first.skill, first.duration_index) == (again.skill, again.duration_index)
            episode = run_evaluation_episode(task, agent.evaluation_actions, episode=0, seed=42, inference_policy=agent)
            record = episode.record['hierarchical']
            assert record['collection_interval'] == 20 and 'composition_trajectory' not in record
            assert sum(row['duration_ll_decisions'] for row in record['skill_trajectory']) == 8
            metrics = record['metrics']
            assert metrics['duration/joint_policy_entropy'] == pytest.approx(
                metrics['duration/routing_policy_entropy'] + metrics['duration/duration_policy_entropy'])

        collector = Collector(env, agent.collection_policy, backend='direct', frames_per_batch=4, total_frames=4,
                              use_buffers=True, auto_register_policy_transforms=False)
        try:
            batch = next(iter(collector))
            assert batch['raw_action'].shape == (4, width) and batch['raw_log_prob'].shape == (4,)
            assert batch['raw_action'].dtype == sample.dtype
            torch.testing.assert_close(batch['raw_action'], batch['action'])
            with torch.no_grad():
                dist = agent.actor.distribution(*agent.actor(batch['agents', 'observation'].squeeze(-2)))
                torch.testing.assert_close(batch['raw_log_prob'], dist.log_prob(batch['raw_action']))
                route, length = (part.mean().item() for part in dist.entropy_parts())
            if entropy_weights:
                data = agent.select_rollout(batch).clone()
                data['raw_log_prob'] -= torch.tensor([-.25, .1, .25, -.1])
                data['advantage'] = torch.tensor([[1.], [-1.], [1.], [-1.]])
                data['value_target'] = torch.zeros(4, 1)
                dist = agent.actor.distribution(*agent.actor(data['observation']))
                routing, duration = dist.entropy_parts()
                routing_coef = entropy_weights['routing_entropy_coef']
                duration_coef = entropy_weights['duration_entropy_coef']
                divisor = len(task.action_contract.layers) if architecture == 'layerwise' else 1
                ratio = (dist.log_prob(data['raw_action']) - data['raw_log_prob']).exp()
                advantage = data['advantage'].squeeze(-1)
                clipped = ratio.clamp(1. - agent.clip_range, 1. + agent.clip_range)
                base = agent.loss_module(data.clone())
                torch.testing.assert_close(base['loss_objective'], -torch.minimum(ratio * advantage, clipped * advantage).mean())
                base_loss = base['loss_objective'] + base['loss_critic']
                expected_bonus = routing_coef * routing.mean() / divisor + duration_coef * duration.mean()
                with monkeypatch.context() as patch:
                    patch.setattr(agent, 'target_kl', .1)
                    forwards = []
                    with agent.actor.register_forward_hook(lambda *args: forwards.append(True)):
                        loss, row = loss_forward(agent, data.clone())
                    assert forwards == [True]
                    patch.setattr(agent, 'entropy_objective', None)
                    default_loss, _ = loss_forward(agent, data.clone())
                torch.testing.assert_close(default_loss, base_loss - agent.ent_coef * (routing + duration).mean(), rtol=0, atol=0)
                torch.testing.assert_close(loss, base_loss - expected_bonus)
                actual_gradient, = torch.autograd.grad(loss - base_loss, head.bias)
                expected_gradient, = torch.autograd.grad(-expected_bonus, head.bias)
                torch.testing.assert_close(actual_gradient, expected_gradient, atol=1e-6, rtol=1e-5)
                assert bool(expected_gradient[:-n_durations].abs().max() > 1e-6) == bool(routing_coef)
                assert bool(expected_gradient[-n_durations:].abs().max() > 1e-6) == bool(duration_coef)
                from training.distributed import _LossForward

                _, empty = _LossForward(agent)(None)
                assert row.shape == empty.shape == (len(update_metric_names(agent)),)
                assert not empty.any()
            metrics = agent.update(batch)
            assert metrics['train/rollout_steps'] == int(batch['next', 'steps_to_next_obs'].sum())
            assert metrics['train/rollout_agent_samples'] == 4
            assert metrics['train/duration/joint_policy_entropy'] == pytest.approx(
                metrics['train/duration/routing_policy_entropy'] + metrics['train/duration/duration_policy_entropy'])
            assert any(name.startswith('train/composition/') for name in metrics) == (not categorical)
            if entropy_weights:
                opt = {key.removeprefix('train/optimizer_entropy/'): value for key, value in metrics.items()
                       if key.startswith('train/optimizer_entropy/')}
                assert route < 0
                assert opt['routing_policy_entropy'] == pytest.approx(route)
                assert opt['duration_policy_entropy'] == pytest.approx(length)
                assert opt['joint_policy_entropy'] == metrics['train/entropy'] == pytest.approx(route + length)
                assert opt['routing_entropy_coef'] == routing_coef and opt['duration_entropy_coef'] == duration_coef
                assert opt['effective_routing_entropy'] == pytest.approx(route / divisor)
                assert opt['routing_bonus'] == pytest.approx(routing_coef * route / divisor)
                assert opt['duration_bonus'] == pytest.approx(duration_coef * length)
                assert opt['total_bonus'] == pytest.approx(opt['routing_bonus'] + opt['duration_bonus'])
        finally:
            collector.shutdown()
        path = tmp_path / 'adaptive.pt'
        state = None
        if entropy_weights:
            state = {'boundary': RESUME_BOUNDARY, 'optimizer': agent.optimizer.state_dict(),
                     'optimization_contract': optimization_contract(agent), 'scheduler': None,
                     'schedule_progress': 0., 'progress': {}, 'budget': {}, 'rng': capture_rng(),
                     'hooks': {}, 'recovery_seed': 42}
        agent.save_checkpoint(path, training_state=state)
        defaults = deepcopy(params)
        defaults['hierarchical'].pop('regularization', None)
        policy = create_learner('ppo', task.spec, defaults, training=False)
        policy.load_for_evaluation(path)
        checkpoint = deepcopy(read_checkpoint(path))
        if entropy_weights:
            entropy = checkpoint['metadata']['provenance']['entropy_objective']
            assert entropy == state['optimization_contract']['entropy_objective']
            assert entropy['routing_entropy_divisor'] == divisor
            agent.resume_training(checkpoint)
            default_learner = create_learner('ppo', task.spec, defaults)
            with pytest.raises(ValueError, match='optimization_contract'):
                default_learner.resume_training(checkpoint)
            legacy = deepcopy(checkpoint)
            del legacy['training']['optimization_contract']['entropy_objective']
            del legacy['metadata']['provenance']['entropy_objective']
            default_learner.resume_training(legacy)
            mismatch = deepcopy(checkpoint)
            mismatch['training']['optimization_contract']['entropy_objective']['normalize_layer_entropy'] = architecture is None
            with pytest.raises(ValueError, match='normalize_layer_entropy'):
                agent.resume_training(mismatch)
        hierarchy = checkpoint['metadata']['structure']['hierarchy']
        if architecture == 'layerwise':
            hierarchy['composition_layout']['adapted_layers'].reverse()
        elif architecture == 'action_mixture':
            hierarchy['composition']['backend'] = 'shared_residual'
        elif categorical:
            hierarchy['duration']['choices_ll_decisions'].reverse()
        else:
            hierarchy['composition']['distribution'] = 'logistic_normal'
        with pytest.raises(ValueError, match='Incompatible checkpoint'):
            policy.load_for_evaluation(checkpoint)
    finally:
        env.close()


def test_final_protocol_uses_expanded_seed_range_for_categorical_and_composition():
    from core.scenario import ScenarioError, load_and_expand_scenario
    from training.evaluation_config import resolve_evaluation_protocol

    protocols = []
    for scenario_name in ('ppo_hierarchical_continual', 'ppo_hierarchical_composition'):
        scenario = load_and_expand_scenario(f'scenarios/{scenario_name}.yaml')
        scenario['evaluation'].update(seed=110, episodes=1)
        scenario['evaluation']['final_test'].update(seed=106, episodes=1)
        with pytest.raises(ScenarioError, match='seed ranges must be disjoint'):
            resolve_evaluation_protocol(scenario, 'selection')
        scenario['evaluation']['final_test']['seed'] = 111
        protocols.append(resolve_evaluation_protocol(scenario, 'final'))

    assert protocols[0] == protocols[1]
    assert protocols[0]['episodes'] == 7
    assert protocols[0]['episodes_per_map'] == 1
    scenario['evaluation']['final_test'].pop('per_map')
    assert resolve_evaluation_protocol(scenario, 'final') == protocols[1]
    scenario['evaluation']['final_test']['seed'] = 2**32 - 6
    with pytest.raises(ScenarioError, match='exceed the NumPy seed range'):
        resolve_evaluation_protocol(scenario, 'final')


def test_composition_reports_preserve_signed_values_and_use_available_diagnostics(tmp_path):
    import json
    import numpy as np
    from hierarchical.reporting import write_reports

    names = ('base', 'straight', 'hairpin')
    skills = [{'name': name, 'sha256': name} for name in names]
    def recorded_metrics(vectors):
        x = np.asarray(vectors)
        covariance = np.cov(x, rowvar=False, bias=True)
        return {
            'hierarchical/hl_decisions': len(x),
            **{f'composition/mean/{name}': x[:, i].mean() for i, name in enumerate(names)},
            **{f'composition/mean_absolute/{name}': np.abs(x[:, i]).mean() for i, name in enumerate(names)},
            **{f'composition/covariance/{a}/{b}': covariance[i, j]
               for i, a in enumerate(names) for j, b in enumerate(names)},
        }

    vectors = [[0., -.8, .2], [0., .2, .9], [0., 0., .9]]
    trajectory = [
        dict(hl_decision_index=hl, maneuver_id=maneuver, geometry=geometry, collision=i == 3,
             x=float(i), y=0., forward_centerline_progress_m=float(i))
        for i, (hl, maneuver, geometry) in enumerate(((0, 'a', 'straight'), (0, 'b', 'hairpin'),
                                                      (1, 'b', 'hairpin'), (2, 'b', 'hairpin')))
    ]
    macros = [dict(hl_decision_index=i, coefficients=values, start_forward_centerline_progress_m=start,
                   end_forward_centerline_progress_m=end, coefficient_l1_change=change)
              for i, (values, start, end, change) in enumerate(zip(vectors, (0, 2, 3), (2, 3, 4), (None, 1.7, .2)))]
    metrics = recorded_metrics(vectors)
    metrics.update({'composition/influence_samples': 2, 'composition/influence/0/weighted_norm/straight': .4,
                    'composition/negative_fraction': 1/6})
    hierarchy = dict(skills=skills, distribution='signed_gaussian', coefficient_constraint='signed',
                     routing_type='composition', composition_trajectory=macros, trajectory=trajectory,
                     metrics=metrics, transition_counts=[[0, 0, 0], [0, 0, 1], [0, 0, 1]])
    common = dict(seed=42, duration_s=.2, strict_clean_finish=False, mean_net_progress_laps=.1,
                  any_learner_collision_dnf=False)
    legacy = dict(skills=skills, distribution='signed_gaussian',
                  metrics=recorded_metrics([[0., 1., 1.], [0., 1., 1.]]))
    report = {'episode_results': [
        {'race_record': dict(common, map_id='tracks/test_composite_01/research_abcd.yaml', hierarchical=hierarchy)},
        {'race_record': dict(common, map_id='Spielberg_map', hierarchical=legacy)},
    ]}
    path = tmp_path / 'evaluation_report.json'
    path.write_text(json.dumps(report))
    output = tmp_path / 'report'
    result = write_reports([path], output)
    assert not result['transitions']
    assert {row['domain'] for row in result['composition_domains']} == {'generated', 'f110'}
    generated = next(row for row in result['composition_coefficients']
                     if row['scope'] == 'domain' and row['domain'] == 'generated' and row['adapter'] == 'straight')
    assert generated['mean'] == pytest.approx(-.2)
    f110 = next(row for row in result['composition_coefficients']
               if row['scope'] == 'map' and row['map'] == 'Spielberg_map' and row['adapter'] == 'straight')
    assert f110['mean'] == 1 and f110['active_fraction'] is None
    covariance = next(row for row in result['composition_covariance']
                      if row['scope'] == 'method' and (row['source'], row['target']) == ('straight', 'hairpin'))
    assert covariance['covariance'] == pytest.approx(
        np.cov(np.array([*vectors, [0, 1, 1], [0, 1, 1]]), rowvar=False, bias=True)[1, 2])
    pair = next(row for row in result['composition_coactivation']
                if row['scope'] == 'method' and (row['source'], row['target']) == ('straight', 'hairpin'))
    assert pair['coactivation_fraction'] == pytest.approx(2/3)
    assert result['composition_maneuver_transitions'][0]['l1_change_at_next_hl'] == 1.7
    assert result['composition_collisions'][0]['mean_pre_collision_l1_change'] == 1.7
    assert result['composition_pre_collision_utilization'][1]['mean_coefficient'] == pytest.approx(-1.4/3)
    assert {p.name for p in output.glob('*.svg')} == {
        'composition_progress_0_0.svg', 'composition_track_0_0.svg', 'composition_geometry_0.svg',
        'composition_covariance_0.svg', 'composition_layer_influence_0.svg'}


def test_episode_hook_forwards_composition_metrics():
    from types import SimpleNamespace
    from training.hooks import WandbHook

    logged = []
    WandbHook(SimpleNamespace(log_metrics=logged.append)).on_episode_end(
        1, 0., {}, {'composition/routing_entropy': .5, 'train/environment_steps': 15})
    assert logged[0]['episode/composition/routing_entropy'] == .5
    assert logged[0]['episode/environment_steps'] == 15


def test_composition_inference_strategies_and_episode_rng(monkeypatch):
    import numpy as np
    from agents.common.networks import resolve_network_config
    from agents.common.ppo_policy import PPOPolicy
    from hierarchical.composition import CompositionActor

    network = resolve_network_config({'network': {'actor_hidden_dims': [4]}}, default_hidden_dims=[4])
    obs = torch.zeros((1, 2))
    latent = torch.tensor([[-2., .2, 1.5, -.3, .4]])
    concentration = torch.tensor([[.3, .4, .5, .6, .7, .8]])
    actors = {}
    for kind in ('dirichlet', 'logistic_normal', 'positive_gaussian', 'signed_gaussian'):
        actor = actors[kind] = CompositionActor(2, 6, network, {'distribution': kind})
        parameters = (concentration,) if kind == 'dirichlet' else (latent, torch.ones_like(latent))
        monkeypatch.setattr(actor, 'forward', lambda observation, p=parameters: p)
        representative = actor.inference_coefficients(obs)
        expected = concentration / concentration.sum(-1, keepdim=True) if actor.spec.simplex else actor.coefficients(latent)
        torch.testing.assert_close(representative, expected)
        for top_k in (1, 2):
            sparse = actor.inference_coefficients(obs, top_k=top_k)
            indices = representative.abs().topk(top_k).indices
            values = representative.gather(-1, indices)
            if actor.spec.convex:
                values = values / values.sum(-1, keepdim=True)
            torch.testing.assert_close(sparse, torch.zeros_like(representative).scatter(-1, indices, values))
        with torch.random.fork_rng(devices=[]):
            for samples in (8, 32, 128):
                torch.manual_seed(42)
                expected = actor.coefficients(actor.distribution(*parameters).sample((samples,))).mean(0)
                torch.manual_seed(42)
                torch.testing.assert_close(actor.inference_coefficients(obs, strategy='monte_carlo', samples=samples),
                                           expected)

    logistic = actors['logistic_normal']
    low = logistic.inference_coefficients(obs, temperature=.5)
    high = logistic.inference_coefficients(obs, temperature=2.)
    assert low.max() > high.max()
    for options in ({'strategy': 'bad'}, {'samples': 0}, {'top_k': True}, {'temperature': float('nan')}):
        with pytest.raises(ValueError):
            logistic.inference_coefficients(obs, **options)
    with pytest.raises(ValueError, match='logistic-normal'):
        actors['signed_gaussian'].inference_coefficients(obs, temperature=1)

    policy = PPOPolicy.__new__(PPOPolicy)
    policy.actor, policy.device, policy.hierarchical = actors['dirichlet'], torch.device('cpu'), {'enabled': True}
    observation = {'car_0': obs[0].numpy()}
    for strategy in ('stochastic', 'monte_carlo'):
        policy.composition_inference = {'strategy': strategy}
        seed = policy.begin_evaluation_episode(20042)
        state = torch.get_rng_state()
        expected = policy.evaluation_actions(['car_0'], observation)['car_0'].coefficients
        assert torch.equal(torch.get_rng_state(), state)
        policy.begin_evaluation_episode(20041)
        for _ in range(3):
            policy.evaluation_actions(['car_0'], observation)
        assert policy.begin_evaluation_episode(20042) == seed != 20042
        np.testing.assert_array_equal(policy.evaluation_actions(['car_0'], observation)['car_0'].coefficients,
                                      expected)
    policy.composition_inference = {'strategy': 'representative'}
    assert policy.begin_evaluation_episode(20042) is None
    assert policy._inference_rng is None


def test_inference_comparison_separates_checkpoint_seed_interval_and_strategy(tmp_path):
    import json
    from hierarchical.reporting import summarize

    race = dict(map_id='map', seed=20042, strict_clean_finish=True, duration_s=.2,
                mean_net_progress_laps=1., any_learner_collision_dnf=False, collision_observed=False)
    race['hierarchical'] = {'routing_type': 'composition', 'distribution': 'logistic_normal',
                            'metrics': {'hierarchical/hl_decisions': 2, 'hierarchical/hl_inference_seconds_episode': .05}}
    base = dict(method='H2', protocol='final', target_laps=1, training_seed=42, checkpoint_sha256='checkpoint-a',
                actor_identity={'method': 'learned_composition', 'interval': 5},
                composition_inference={'inference_strategy': 'representative'}, episode_results=[
                    {'race_record': race, 'mean_valid_lap_time_s': 10., 'valid_laps': 1},
                    {'race_record': {**race, 'seed': 20043}, 'mean_valid_lap_time_s': 12., 'valid_laps': 3}])
    updates = ({}, {'training_seed': 43}, {'checkpoint_sha256': 'checkpoint-b'},
               {'actor_identity': {**base['actor_identity'], 'backend': 'action_mixture'}},
               {'actor_identity': {**base['actor_identity'], 'composition_layout': {
                   'granularity': 'layerwise', 'adapted_layers': ['0', '2']}}},
               {'actor_identity': {**base['actor_identity'], 'interval': 20}},
               {'composition_inference': {'inference_strategy': 'monte_carlo', 'inference_samples': 8}},
               {'protocol': 'selection'})
    paths = []
    for index, update in enumerate(updates):
        path = tmp_path / f'{index}.json'
        path.write_text(json.dumps({**base, **update}))
        paths.append(path)
    comparison = [row for row in summarize(paths)['evaluation_comparison'] if row['map'] is None]
    assert len(comparison) == len(updates)
    assert {row['backend'] for row in comparison} == {'shared_residual', 'action_mixture'}
    assert sum(row.get('granularity') == 'layerwise' for row in comparison) == 1
    assert all(row['episodes'] == 2 and row['hl_inference_seconds_per_decision'] == .025 for row in comparison)
    assert all(row['mean_valid_lap_time_s'] == 11.5 for row in comparison)


def test_multi_seed_reports_exclude_unsuccessful_trials(tmp_path):
    import json
    from hierarchical.reporting import write_multi_seed_reports

    entries = []
    for seed, final, status, complete in ((42, .2, 'completed', True), (43, .6, 'completed', True),
                                          (44, 1., 'error', True), (45, 1., 'completed', False)):
        folder = tmp_path / 'trial_runs' / str(seed)
        folder.mkdir(parents=True)
        config = {'experiment': {'seed': seed, 'name': 'H2', 'total_steps': 20},
                  'hierarchical': {'enabled': True, 'interval': 5, 'composition': {'distribution': 'dirichlet'}}}
        (folder / 'config_snapshot.json').write_text(json.dumps({'config': config}))
        report = dict(complete=complete, families=['a', 'b'], completed_stages=[{}, {'global_steps': 20}],
                      matrices={'clean_completion_rate': [[0., 0.], [.1, .1], [final, final]]},
                      metrics={'clean_completion_rate': {'fwt': .2, 'bwt': .1, 'forgetting_mean': -.1,
                                                         'historical_forgetting_mean': 0.}},
                      domain_performance={'f110': {'clean_completion_rate': [0., .1, final]}},
                      adaptation=[{'family': 'a', 'first_observed_threshold_steps': {
                          'clean_completion_rate': {'0.5': 10 if seed == 43 else None}}}],
                      efficiency={'training_seconds': 10, 'wall_seconds': 12})
        entries.append(dict(training_output_dir=str(folder), status=status, seed=seed))
        (folder / 'continual_results.json').write_text(json.dumps(report))
    manifest = tmp_path / 'results.json'
    manifest.write_text(json.dumps(entries))
    result = write_multi_seed_reports([manifest], tmp_path / 'aggregate')
    metrics = {row['metric']: row for row in result['multi_seed_summary']}
    row = metrics['final/clean_completion_rate']
    assert row['training_seeds'] == row['observed_seeds'] == 2
    assert row['mean'] == pytest.approx(.4) and row['sample_std'] == pytest.approx(.4 / 2**.5)
    assert metrics['final_domain/f110/clean_completion_rate']['mean'] == pytest.approx(.4)
    assert metrics['average_continual_performance/clean_completion_rate']['mean'] == pytest.approx(.25)
    assert metrics['continual/clean_completion_rate/bwt']['mean'] == .1
    assert metrics['efficiency/ll_environment_steps']['mean'] == 20
    adaptation = metrics['adaptation_ll_steps/a/clean_completion_rate/0.5']
    assert adaptation['observed_seeds'] == 1 and adaptation['mean'] == 10 and adaptation['sample_std'] is None
    assert [row['status'] for row in result['multi_seed_runs']] == [
        'completed', 'completed', 'failed_or_incomplete', 'incomplete']
    assert {row['training_seed'] for row in result['multi_seed_values']} == {42, 43}
    direct = write_multi_seed_reports([tmp_path / 'trial_runs' / '44' / 'continual_results.json'],
                                      tmp_path / 'aggregate')
    assert direct['multi_seed_runs'][0]['status'] == 'failed_or_incomplete'
    assert not direct['multi_seed_summary']
    assert len((tmp_path / 'aggregate' / 'multi_seed_summary.csv').read_text().splitlines()) == 1
    h2_run = tmp_path / 'trial_runs' / '42' / 'continual_results.json'
    h3_folder = tmp_path / 'h3'
    h3_folder.mkdir()
    h3_config = json.loads(h2_run.with_name('config_snapshot.json').read_text())['config']
    h3_config['hierarchical']['composition']['backend'] = 'action_mixture'
    (h3_folder / 'config_snapshot.json').write_text(json.dumps({'config': h3_config}))
    h3_run = h3_folder / h2_run.name
    h3_run.write_text(json.dumps({**json.loads(h2_run.read_text()), 'hierarchical_backend': 'action_mixture'}))
    h4_folder = tmp_path / 'h4'
    h4_folder.mkdir()
    h4_config = json.loads(h2_run.with_name('config_snapshot.json').read_text())['config']
    h4_config['hierarchical']['composition'].update(distribution='logistic_normal', granularity='layerwise')
    (h4_folder / 'config_snapshot.json').write_text(json.dumps({'config': h4_config}))
    h4_run = h4_folder / h2_run.name
    h4_run.write_text(json.dumps({**json.loads(h2_run.read_text()), 'hierarchical_backend': 'shared_residual',
                                  'composition_layout': {'granularity': 'layerwise', 'adapted_layers': ['0', '2']}}))
    combined = write_multi_seed_reports([manifest, h3_run, h4_run], tmp_path / 'aggregate')
    means = {(row['backend'], row['granularity']): row['mean'] for row in combined['multi_seed_summary']
             if row['metric'] == 'final/clean_completion_rate'}
    assert means == pytest.approx({('shared_residual', 'global'): .4, ('action_mixture', 'global'): .2,
                                   ('shared_residual', 'layerwise'): .2})
    cost_folder = tmp_path / 'regularized'
    cost_folder.mkdir()
    cost_config = json.loads(h2_run.with_name('config_snapshot.json').read_text())['config']
    cost_config['hierarchical']['regularization'] = {'decision_cost': .0005}
    (cost_folder / 'config_snapshot.json').write_text(json.dumps({'config': cost_config}))
    cost_run = cost_folder / h2_run.name
    cost_run.write_text(h2_run.read_text())
    coefficient_folder = tmp_path / 'coefficient_cost'
    coefficient_folder.mkdir()
    cost_config['hierarchical']['regularization']['temporal_cost'] = .001
    (coefficient_folder / 'config_snapshot.json').write_text(json.dumps({'config': cost_config}))
    coefficient_run = coefficient_folder / h2_run.name
    coefficient_run.write_text(h2_run.read_text())
    combined = write_multi_seed_reports([manifest, cost_run, coefficient_run], tmp_path / 'aggregate')
    means = {(row['decision_cost'], row['temporal_cost']): row['mean'] for row in combined['multi_seed_summary']
             if row['metric'] == 'final/clean_completion_rate'}
    assert means == pytest.approx({(0., 0.): .4, (.0005, 0.): .2, (.0005, .001): .2})
    entropy_folder = tmp_path / 'entropy_objective'
    entropy_folder.mkdir()
    cost_config['hierarchical']['regularization']['routing_entropy_coef'] = 0.
    (entropy_folder / 'config_snapshot.json').write_text(json.dumps({'config': cost_config}))
    entropy_run = entropy_folder / h2_run.name
    entropy = dict(routing_entropy_coef=0., normalize_layer_entropy=False, routing_entropy_divisor=1,
                   convention='independent_policy_entropy_v1')
    entropy_run.write_text(json.dumps({**json.loads(coefficient_run.read_text()), 'entropy_objective': entropy}))
    combined = write_multi_seed_reports([coefficient_run, entropy_run], tmp_path / 'aggregate')
    assert {row['routing_entropy_coef'] for row in combined['multi_seed_summary']} == {None, 0.}


def test_composition_baseline_coefficients_and_private_rng():
    import numpy as np
    from hierarchical.composition import coefficient_transform, composition_spec
    from hierarchical.selectors import make_selector

    names = ['base', 'straight', 'sweeper', 'hairpin', 'chicane', 's_curve']
    skills = [{'name': name, 'id': i} for i, name in enumerate(names)]
    convex = {'distribution': 'dirichlet'}
    for method, expected in (('uniform_all', [1/6]*6), ('uniform_specialists', [0, *([1/5]*5)])):
        selector = make_selector({'type': method}, skills, composition=convex)
        np.testing.assert_allclose(selector.select().coefficients, expected)
    fixed = dict.fromkeys(reversed(names), 0.)
    for distribution, coefficients in (
        ('dirichlet', {**fixed, 'base': 1.}), ('logistic_normal', {**fixed, 'straight': 1.}),
        ('positive_gaussian', {**fixed, 'straight': .9, 'sweeper': .9}),
        ('signed_gaussian', {**fixed, 'straight': -.5, 'hairpin': 1.}),
    ):
        selector = make_selector({'type': 'fixed_composition', 'coefficients': coefficients}, skills,
                                 composition={'distribution': distribution})
        np.testing.assert_allclose(selector.select().coefficients, [coefficients[name] for name in names])
    for distribution, coefficients, match in (
        ('dirichlet', {'base': 1.}, 'named coefficient'),
        ('dirichlet', {**fixed, 'base': .5}, 'simplex'),
        ('dirichlet', {**fixed, 'base': float('nan')}, 'Invalid evaluation'),
        ('positive_gaussian', {**fixed, 'straight': -.5}, 'independent residual'),
        ('signed_gaussian', {**fixed, 'straight': -1.1}, 'Invalid evaluation'),
        ('signed_gaussian', {**fixed, 'base': 1.}, 'independent residual'),
    ):
        with pytest.raises(ValueError, match=match):
            make_selector({'type': 'fixed_composition', 'coefficients': coefficients}, skills,
                          composition={'distribution': distribution})

    global_state = np.random.get_state()
    defaults = {'dirichlet': (.3,), 'logistic_normal': (0., 1.),
                'positive_gaussian': (-1., .5), 'signed_gaussian': (0., .5)}
    for distribution, parameters in defaults.items():
        config = {'distribution': distribution}
        spec = composition_spec(config)
        selector = make_selector({'type': 'random_composition'}, skills, seed=42, composition=config)
        reference = np.random.default_rng(42)
        for _ in range(2):
            if spec.simplex:
                expected = reference.dirichlet(np.full(6, parameters[0])).astype(np.float32)
            else:
                latent = reference.normal(*parameters, size=5).astype(np.float32)
                expected = coefficient_transform(latent, spec)
                if not spec.convex:
                    expected = np.r_[0., expected]
            np.testing.assert_array_equal(selector.select().coefficients, expected)
    after = np.random.get_state()
    np.testing.assert_array_equal(after[1], global_state[1])
    assert (after[0], *after[2:]) == (global_state[0], *global_state[2:])


@pytest.mark.parametrize('backend', ['shared_residual', 'action_mixture'])
def test_standalone_composition_baseline_matches_categorical_evaluation_protocol(tmp_path, monkeypatch, backend):
    import json
    from types import SimpleNamespace
    from application.evaluate import run_evaluation
    from core.scenario import load_and_expand_scenario
    from core.task_builder import create_race_task
    from loggers.console import ConsoleLogger
    from training.evaluation_config import resolve_evaluation_protocol

    monkeypatch.setattr('application.evaluate.create_learner', lambda *a, **kw: pytest.fail('unexpected HL learner'))
    scenarios = (
        ('ppo_hierarchical_composition', ['composition_schedule=k20', 'hierarchical.selector.type=random_composition',
                                          f'hierarchical.composition.backend={backend}']),
        ('ppo_hierarchical_continual_k20', ['hierarchical.selector.type=fixed']),
    )
    reports, protocols = [], []
    for number, (name, overrides) in enumerate(scenarios):
        source = PROJECT_ROOT / 'scenarios' / f'{name}.yaml'
        config = load_and_expand_scenario(str(source), overrides=overrides)
        config['maps']['selection'] = config['maps']['selection'][:1]
        config['maps']['final_test'] = config['maps']['final_test'][:1]
        config['evaluation'].update(episodes=1, max_steps=2)
        config['evaluation']['final_test'].update(episodes=1, max_steps=2)
        config['hierarchical']['record_trajectory'] = True
        if number == 0 and backend == 'shared_residual':
            config['hierarchical']['composition']['influence_every'] = 1
        protocols.append(resolve_evaluation_protocol(config, 'selection'))
        checkpoint = str(PROJECT_ROOT / config['hierarchical']['bank']['skills'][0]['checkpoint']) if number else None
        if checkpoint is None:
            with pytest.raises(ValueError, match='evaluation-only'):
                create_race_task(config)
        output = tmp_path / name
        args = SimpleNamespace(checkpoint=checkpoint, eval_episodes=None, eval_protocol='final',
                               run_id=name, output_dir=str(output), scenario=str(source))
        run_evaluation(config, args, ConsoleLogger(verbose=False), source.parent)
        reports.append(json.loads((output / 'evaluation_report.json').read_text()))

    composition, categorical = reports
    assert protocols[0] == protocols[1]
    assert composition['seeds'] == categorical['seeds'] and composition['max_steps'] == categorical['max_steps'] == 2
    comp, cat = (report['episode_results'][0]['race_record'] for report in reports)
    assert comp['map_id'] == cat['map_id'] and comp['spawn_configuration'] == cat['spawn_configuration']
    assert composition['checkpoint'] is composition['checkpoint_sha256'] is None
    for report, method in zip(reports, ('random_composition', 'categorical_fixed')):
        assert report['actor_identity']['method'] == method and report['actor_identity']['interval'] == 20
        assert report['environment_steps'] is report['checkpoint_provenance'] is None
        assert 'training_total_steps' not in report['evaluation_provenance']
    assert comp['hierarchical']['skills'] == cat['hierarchical']['skills']
    assert comp['hierarchical']['routing_type'] == 'composition' and cat['hierarchical']['routing_type'] == 'categorical'
    assert composition['actor_identity']['backend'] == comp['hierarchical']['backend'] == backend
    assert cat['hierarchical']['trajectory'][0]['skill'] == 0
    diagnostic = comp['hierarchical']
    from hierarchical.selectors import make_selector
    selector = make_selector({'type': 'random_composition'}, diagnostic['skills'], diagnostic['selector_seed'],
                             composition={'distribution': 'dirichlet'})
    assert diagnostic['composition_trajectory'][0]['coefficients'] == selector.select().coefficients.tolist()
    if backend == 'shared_residual':
        assert diagnostic['metrics']['composition/influence_samples'] == 1
    else:
        assert diagnostic['metrics']['hierarchical/ll_policy_forward_passes_per_decision'] == 6
        assert 'composition/influence_samples' not in diagnostic['metrics']


def test_selectors_and_independent_execution(bank):
    from hierarchical.selectors import SkillExecutor, FixedSelector, RandomSelector, GeometrySelector
    a, b = SkillExecutor(bank), SkillExecutor(bank)
    obs = torch.zeros(bank.obs_dim).numpy()
    assert (a.action(obs, 1) == bank.actors[1].get_action(torch.from_numpy(obs[None]), deterministic=True)[0][0].numpy(force=True)).all()
    b.action(obs, 4)
    assert (a.state.active, b.state.active) == (1, 4)
    a.action(obs, 1)
    assert a.state.switches == 0 and a.state.since_change == 2
    a.action(obs, 2)
    assert a.state.switches == 1 and a.state.since_change == 1
    a.reset()
    assert a.state.active == -1 and b.state.active == 4
    assert FixedSelector(2).select() == 2
    r = RandomSelector(6, seed=4)
    assert set(r.select() for _ in range(100)) == set(range(6))
    g = GeometrySelector(bank.manifest, anticipation=1)
    metadata = {'schema_version': '2.0.0', 'measured': {'length_m': 10}, 'maneuvers': [
        {'type': 'hairpin', 's_start_m': 8, 's_end_m': 2, 'wraps_seam': True,
         'requested': {'composition_role': 'primary'}}]}
    assert g.select(metadata=metadata, s=9.5) == 3
    metadata['maneuvers'][0]['type'] = 'corner'
    assert g.select(metadata=metadata, s=9.5) == 0


@pytest.mark.parametrize('cost', [None, 0., .001])
def test_macro_trajectory_and_specs(bank, cost):
    import numpy as np
    from core.task_builder import create_race_task
    from core.scenario import load_and_expand_scenario
    from hierarchical.task import HierarchicalTask
    from adapters.native_torchrl import NativeRaceTorchRLEnv
    from torchrl.envs.utils import check_env_specs
    scenario = load_and_expand_scenario('scenarios/ppo_circle_pretrain_20k.yaml')
    scenario['environment']['max_steps'] = 7
    task = create_race_task(scenario)
    config = {'interval': 5, 'gamma': .99, 'record_trajectory': True}
    if cost is not None:
        config['regularization'] = {'decision_cost': cost}
    wrapper = HierarchicalTask(task, bank, config)
    plain = create_race_task(scenario)
    try:
        initial = wrapper.reset(seed=42)
        plain.reset(seed=42)
        assert initial.observations['car_0'].shape == (bank.obs_dim + 9,)
        rewards = []
        state = plain.reset(seed=42)
        for _ in range(5):
            action = bank(state.observations['car_0'][None], torch.tensor([1]))[0].numpy()
            step = plain.step({'car_0': action})
            rewards.append(step.decisions['car_0'].individual_reward)
            state = step.after
        macro = wrapper.step({'car_0': np.array([1], dtype=np.int64)})
        assert macro.ll_decisions == 5 and macro.physics_steps == 5
        decision = macro.decisions['car_0']
        assert decision.individual_reward == pytest.approx(sum(.99**i*r for i,r in enumerate(rewards)) - (cost or 0.))
        assert decision.reward_components.get('hl_decision_cost') == (-cost if cost else None)
        assert wrapper.metrics()['hierarchical/return_ll_undiscounted'] == sum(rewards)
        assert np.array_equal(macro.after.observations['car_0'][:bank.obs_dim], state.observations['car_0'])
        macro = wrapper.step({'car_0': np.array([2], dtype=np.int64)})
        assert macro.ll_decisions == 2 and macro.decisions['car_0'].truncated
        assert wrapper.total_ll == 7 and wrapper.total_hl == 2
        metrics = wrapper.metrics()
        assert metrics['hierarchical/hl_decisions_per_ll_decision'] == 2 / 7
        assert metrics['hierarchical/mean_actual_macro_duration'] == 3.5
        if cost:
            assert macro.decisions['car_0'].reward_components['hl_decision_cost'] == -cost
            assert [row['decision_cost'] for row in wrapper.skill_trace] == [cost, cost]
            assert metrics['hierarchical/decision_cost_total'] == 2 * cost
        else:
            assert metrics['hierarchical/decision_cost_total'] == 0.
            assert metrics['hierarchical/return_macro_regularized_sum'] == metrics['hierarchical/return_macro_discounted_sum']
        env = NativeRaceTorchRLEnv(wrapper)
        check_env_specs(env)
    finally:
        task.close()
        plain.close()


@pytest.mark.parametrize('distribution,variant,gamma', [
    ('dirichlet', 'granularity=layerwise', 1.),
    ('logistic_normal', None, 0.9999999999999999),
    ('positive_gaussian', 'backend=action_mixture', .99),
    ('signed_gaussian', None, .99),
])
def test_fixed_composition_coefficient_penalties(distribution, variant, gamma):
    import numpy as np
    from core.scenario import load_and_expand_scenario
    from core.task_builder import create_race_task
    from hierarchical.composition import CompositionExecution
    from hierarchical.task import HierarchicalTask

    overrides = [f'composition_distribution={distribution}']
    if variant:
        overrides.append(f'++hierarchical.composition.{variant}')
    scenario = load_and_expand_scenario('scenarios/ppo_hierarchical_composition.yaml', overrides=overrides)
    scenario['environment']['max_steps'] = 7
    costs = {'temporal_cost': .01, 'sparsity_cost': .02, 'magnitude_cost': .03}
    scenario['hierarchical'].update(gamma=gamma, regularization=costs, record_trajectory=True)
    task = create_race_task(scenario)
    try:
        first, second = np.zeros((2, 6), dtype=np.float32)
        if task.action_contract.convex:
            first[:2] = [.5, .5]
            second[2] = 1.
            first_stats, next_stats = (0., .5, .05), (2., 0., .2)
        else:
            sign = -1. if distribution == 'signed_gaussian' else 1.
            first[1:3] = [.5, sign * .5]
            second[2:4] = [sign * .25, .25]
            first_stats, next_stats = (0., .2, .1), (1., .1, .025)
        n = len(task.action_contract.layers)
        vectors = [first, second]
        if n:
            first_layers = np.tile(first, (n, 1))
            second_layers = first_layers.copy()
            second_layers[0] = second
            vectors = [first_layers, second_layers]
        actions = [{task.aid: CompositionExecution(vector)} for vector in vectors]
        task.reset(seed=42)
        for i, (action, duration) in enumerate(zip(actions, (5, 2))):
            step = task.step(action)
            assert step.ll_decisions == duration
            trace = task.composition_trace[-1]['regularization']
            for (key, weight), first_value, next_value in zip(costs.items(), first_stats, next_stats):
                base = 0. if key == 'temporal_cost' else first_value
                expected = first_value if i == 0 else next_value
                layer_values = [expected] + [base] * (n - 1)
                if n:
                    assert trace[key]['layer_penalties'] == pytest.approx(layer_values)
                penalty = np.mean(layer_values)
                exposure = 1 if key == 'temporal_cost' else sum(gamma ** j for j in range(duration))
                undiscounted = 1 if key == 'temporal_cost' else duration
                assert trace[key]['penalty'] == pytest.approx(penalty)
                assert trace[key]['undiscounted_cost'] == pytest.approx(weight * penalty * undiscounted)
                assert trace[key]['macro_cost'] == pytest.approx(weight * penalty * exposure)
                assert step.decisions[task.aid].reward_components[f'hl_{key}'] == -trace[key]['macro_cost']
        assert step.decisions[task.aid].truncated
        metrics = task.metrics()
        magnitude = sum(row['regularization']['magnitude_cost']['undiscounted_cost'] for row in task.composition_trace)
        assert metrics['regularization/magnitude_cost/cost_per_ll_decision'] == pytest.approx(magnitude / 7)
        if gamma == 1.:
            assert metrics['regularization/macro_cost'] == metrics['regularization/undiscounted_cost']
            assert metrics['regularization/macro_cost'] == metrics['regularization/globally_discounted_cost']
            for layer in task.action_contract.layers:
                assert f'regularization/magnitude_cost/layer/{layer}/mean_penalty' in metrics
            task.reset(seed=42)
            step = task.step(actions[1])
            assert step.decisions[task.aid].reward_components['hl_temporal_cost'] == 0.

        if distribution == 'logistic_normal':
            raw = metrics['hierarchical/return_macro_unregularized_sum']
            for decision_cost in (0., .001):
                control = HierarchicalTask(task.task, task.bank, {**task.config, 'regularization': {
                    **dict.fromkeys(costs, 0.), 'decision_cost': decision_cost}})
                control.reset(seed=42)
                rewards = [control.step(action).decisions[task.aid].individual_reward for action in actions]
                assert control.metrics()['hierarchical/return_macro_unregularized_sum'] == raw
                assert sum(rewards) == pytest.approx(raw - 2 * decision_cost)
                assert 'regularization/macro_cost' not in control.metrics()
    finally:
        task.close()


@pytest.mark.parametrize('value', ['-0.001', 'nan', 'inf', 'true', '"0.001"'])
def test_invalid_decision_cost_in_scenario(value):
    from core.scenario import ScenarioError, load_and_expand_scenario

    with pytest.raises(ScenarioError, match='decision_cost must be finite and nonnegative'):
        load_and_expand_scenario('scenarios/ppo_hierarchical_composition.yaml',
                                 overrides=[f'++hierarchical.regularization.decision_cost={value}'])


def test_coefficient_cost_configuration():
    from core.scenario import ScenarioError, load_and_expand_scenario
    from hierarchical import high_level_reward_contract

    for key, value in (('temporal_cost', True), ('sparsity_cost', -1.), ('magnitude_cost', float('inf'))):
        with pytest.raises(ValueError, match=key):
            high_level_reward_contract({'regularization': {key: value}})
    with pytest.raises(ScenarioError, match='continuous composition'):
        load_and_expand_scenario('scenarios/ppo_hierarchical_continual.yaml',
                                 overrides=['++hierarchical.regularization.temporal_cost=0.1'])
    with pytest.raises(ScenarioError, match='learned selector'):
        load_and_expand_scenario('scenarios/ppo_hierarchical_composition.yaml',
                                 overrides=['++hierarchical.selector.type=fixed_composition',
                                            '++hierarchical.regularization.sparsity_cost=0.1'])


@pytest.mark.parametrize('scenario,overrides,message', [
    ('ppo_hierarchical_composition', ['++hierarchical.regularization.duration_entropy_coef=0'], 'learned duration'),
    ('ppo_hierarchical_composition', ['++hierarchical.regularization.normalize_layer_entropy=true'], 'layer-wise'),
    ('ppo_hierarchical_composition', ['++hierarchical.regularization.normalize_layer_entropy=1'], 'boolean'),
    ('ppo_hierarchical_composition', ['++hierarchical.regularization.routing_entropy_coef=inf'], 'finite and nonnegative'),
    ('ppo_hierarchical_composition', ['++hierarchical.duration_mode=learned',
                                     '++hierarchical.regularization.duration_entropy_coef=-1'], 'finite and nonnegative'),
    ('ppo_hierarchical_composition', ['++hierarchical.selector.type=fixed_composition',
                                     '++hierarchical.regularization.routing_entropy_coef=0'], 'learned selector'),
    ('ppo_lap_completion_pretrain', ['++hierarchical.regularization.routing_entropy_coef=0'], 'enabled hierarchical'),
])
def test_invalid_hierarchical_entropy_settings(scenario, overrides, message):
    from core.scenario import ScenarioError, load_and_expand_scenario

    with pytest.raises(ScenarioError, match=message):
        load_and_expand_scenario(f'scenarios/{scenario}.yaml', overrides=overrides)


@pytest.mark.parametrize('k', [1, 5, 10, 20])
def test_duration_gae(k):
    from hierarchical.policy import DurationGAE
    from tensordict import TensorDict
    class Value(torch.nn.Module):
        def forward(self, x):
            return x[..., 0]
    data = TensorDict({'observation': torch.tensor([[2.], [3.], [5.]]),
        'steps_to_next_obs': torch.full((3, 1), k),
        'next': {'observation': torch.tensor([[3.], [7.], [11.]]),
                 'reward': torch.ones(3, 1), 'done': torch.tensor([[False], [True], [True]]),
                 'terminated': torch.tensor([[False], [False], [True]])}}, [3])
    DurationGAE(Value(), .9, .8)(data)
    second = 1 + .9 ** k * 7 - 3
    assert data['advantage'][:, 0].tolist() == pytest.approx([
        1 + .9 ** k * 3 - 2 + (.9 * .8) ** k * second, second, 1 - 5], abs=1e-6)


def test_categorical_training_checkpoint_resume(bank, tmp_path):
    import numpy as np
    from core.task_builder import create_race_task
    from core.scenario import load_and_expand_scenario
    from hierarchical.task import HierarchicalTask
    from adapters.native_torchrl import NativeRaceTorchRLEnv
    from agents.torchrl_ppo import TorchRLPPOAgent
    from agents.common.checkpoints import capture_rng, RESUME_BOUNDARY, optimization_contract
    from torchrl.envs.utils import set_exploration_type, ExplorationType
    scenario = load_and_expand_scenario('scenarios/ppo_circle_pretrain_20k.yaml')
    scenario['environment']['max_steps'] = 11
    config = {'enabled': True, 'interval': 5, 'gamma': .99, 'regularization': {'routing_entropy_coef': 0.},
              'bank': {'skills': [{k:v for k,v in e.items() if k != 'sha256'} for e in bank.manifest]}}
    task = HierarchicalTask(create_race_task(scenario), bank, config)
    params = {'device': 'cpu', '_agent_ids': ['car_0'], 'hierarchical': config,
        'network': {'actor_hidden_dims': [128, 128], 'critic_hidden_dims': [128, 128]},
        'n_steps': 4, 'n_epochs': 1, 'batch_size': 4, '_observation_contract': task.spec.observation_contracts['car_0']}
    agent = TorchRLPPOAgent(task.dim, np.array([0]), np.array([5]), params)
    env = NativeRaceTorchRLEnv(task)
    before = {k:v.clone() for k,v in bank.state_dict().items()}
    try:
        with torch.no_grad():
            rollout = env.rollout(4, agent.collection_policy, break_when_any_done=False)
        metrics = agent.update(rollout)
        assert metrics['train/optimizer_entropy/routing_bonus'] == metrics['train/optimizer_entropy/total_bonus'] == 0.
        assert metrics['train/optimizer_entropy/routing_policy_entropy'] == metrics['train/entropy']
        assert 'train/optimizer_entropy/duration_entropy_coef' not in metrics
        assert metrics and all(np.isfinite(v) for v in metrics.values())
        assert sum(p.grad.abs().sum() for p in agent.actor.parameters() if p.grad is not None) > 0
        assert sum(p.grad.abs().sum() for p in agent.critic.parameters() if p.grad is not None) > 0
        assert all(p.grad is None for p in bank.parameters())
        assert all(torch.equal(v,before[k]) for k,v in bank.state_dict().items())
        obs = rollout['agents', 'observation'][0, 0].numpy()
        assert agent.predict(obs).dtype == np.int64
        state = {'boundary': RESUME_BOUNDARY, 'optimizer': agent.optimizer.state_dict(),
            'optimization_contract': optimization_contract(agent), 'scheduler': None,
            'schedule_progress': 0., 'progress': {}, 'budget': {}, 'rng': capture_rng(),
            'hooks': {}, 'recovery_seed': 42}
        path = tmp_path / 'latest.pt'
        agent.save_checkpoint(path, training_state=state)
        restored = TorchRLPPOAgent(task.dim, np.array([0]), np.array([5]), params)
        restored.resume_training(path)
        assert np.array_equal(agent.predict(obs), restored.predict(obs))
        assert restored.update(rollout)
        print(metrics)
    finally:
        env.close()


def test_standalone_checkpoint_parity(bank):
    import numpy as np
    from agents.common.ppo_policy import PPOPolicy
    obs = torch.randn(3, bank.obs_dim, generator=torch.Generator().manual_seed(23))
    for skill, entry in enumerate(bank.manifest):
        checkpoint = read_checkpoint(PROJECT_ROOT / entry['checkpoint'])
        metadata = checkpoint['metadata']
        params = {'device': 'cpu', '_agent_ids': [bank.agent_id], 'network': metadata['network'],
            '_observation_contract': metadata['contracts']['observations'][bank.agent_id]['contract'],
            '_physics_contract': metadata['contracts']['physics'],
            '_action_contract': metadata['contracts']['actions']['contract'],
            'lora': metadata['adaptation']['lora'] and {key:metadata['adaptation']['lora'][key]
                for key in ('mode', 'rank', 'alpha', 'train_log_std')}}
        policy = PPOPolicy(bank.obs_dim, metadata['contracts']['actions']['low'], metadata['contracts']['actions']['high'], params)
        policy.load_for_evaluation(checkpoint)
        expected = np.stack([policy.predict(row.numpy()) for row in obs])
        assert np.allclose(bank(obs, torch.full((3,), skill)).numpy(), expected, atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize('selector', ['fixed', 'random', 'geometry'])
def test_real_selector_evaluation(selector):
    import numpy as np
    from core.task_builder import create_race_task
    from core.scenario import load_and_expand_scenario
    from training.evaluation import run_evaluation_episode
    scenario = load_and_expand_scenario('scenarios/ppo_hierarchical.yaml')
    scenario['environment']['max_steps'] = scenario['evaluation']['max_steps'] = 7
    scenario['hierarchical']['record_trajectory'] = True
    scenario['hierarchical']['selector']['type'] = selector
    task = create_race_task(scenario, mode='eval')
    try:
        result = run_evaluation_episode(task, lambda ids, obs: {'car_0': np.array([0], dtype=np.int64)}, episode=0, seed=42)
        diagnostic = result.record['hierarchical']
        assert len(diagnostic['trajectory']) == 7
        assert diagnostic['metrics']['hierarchical/ll_decisions'] == 7
        assert diagnostic['metrics']['hierarchical/hl_decisions'] == 2
        assert task.annotations and task.annotations['schema_version'] == '2.0.0'
    finally:
        task.close()


def test_offline_reporting(tmp_path):
    import json
    from hierarchical.reporting import write_reports
    path = tmp_path / 'evaluation_report.json'
    trace = [{'timestamp': i*.05, 'x': float(i), 'y': 0., 'skill': i,
              'switched': bool(i), 'speed': 1., 'lateral_error': .1, 'command_jump': .2}
             for i in range(2)]
    record = {'map_id': 'validation_composite_01', 'seed': 42, 'duration_s': .1,
        'strict_clean_finish': False, 'mean_net_progress_laps': .1, 'any_learner_collision_dnf': False,
        'hierarchical': {'skills': [{'sha256': 'a'*64}], 'trajectory': trace, 'transition_counts': [[1]]}}
    path.write_text(json.dumps({'episode_results': [{'race_record': record}]}))
    result = write_reports([path], tmp_path / 'reports')
    assert result['matrix'] and result['segments'] and result['switches']
    assert (tmp_path / 'reports/trajectory_0_0.svg').exists()
    record['hierarchical']['skills'][0]['sha256'] = 'b'*64
    other = tmp_path / 'other.json'
    other.write_text(json.dumps({'episode_results': [{'race_record': record}]}))
    with pytest.raises(ValueError, match='different adapter banks'):
        write_reports([path, other], tmp_path / 'mixed')


def test_categorical_likelihood_and_entropy():
    from hierarchical.policy import SkillDistribution
    logits = torch.tensor([[[0., 1., -1.]], [[2., 0., 0.]]])
    dist = SkillDistribution(logits)
    sampled = dist.sample()
    assert sampled.shape == (2, 1) and sampled.dtype == torch.long
    reference = torch.distributions.Categorical(logits=logits.squeeze(-2))
    assert torch.equal(dist.mode.squeeze(-1), logits.squeeze(-2).argmax(-1))
    assert torch.allclose(dist.log_prob(sampled), reference.log_prob(sampled.squeeze(-1)))
    assert torch.allclose(dist.entropy(), reference.entropy())


def test_early_terminal_and_reset_ownership(bank, monkeypatch):
    import numpy as np
    from dataclasses import replace
    from core.task_builder import create_race_task
    from core.scenario import load_and_expand_scenario
    from hierarchical.task import HierarchicalTask
    scenario = load_and_expand_scenario('scenarios/ppo_circle_pretrain_20k.yaml')
    task = create_race_task(scenario)
    wrapper = HierarchicalTask(task, bank, {'interval': 20, 'gamma': .99})
    original = task.step
    def terminate(actions, **kwargs):
        step = original(actions, **kwargs)
        return replace(step, decisions={'car_0': replace(step.decisions['car_0'], terminated=True)},
            after=replace(step.after, episode_done=True, agents=(), observations={}))
    monkeypatch.setattr(task, 'step', terminate)
    try:
        wrapper.reset(seed=42)
        step = wrapper.step({'car_0': np.array([3], dtype=np.int64)})
        assert step.ll_decisions == 1 and step.decisions['car_0'].terminated
        assert len(step.decisions['car_0'].next_observation) == wrapper.dim
        wrapper.reset(seed=43)
        assert wrapper.executor.state.active == -1
        assert wrapper.executor.state.switches == 0
        assert wrapper.executor.last_action.tolist() == [0., 0.]
    finally:
        wrapper.close()


def test_dwell_returns_and_selector_reset_stream(bank):
    import numpy as np
    from core.task_builder import create_race_task
    from core.scenario import load_and_expand_scenario
    from hierarchical.task import HierarchicalTask
    scenario = load_and_expand_scenario('scenarios/ppo_circle_pretrain_20k.yaml')
    scenario['environment']['max_steps'] = 12
    scenario['environment']['action_repeat'] = 2
    task = HierarchicalTask(create_race_task(scenario), bank,
        {'interval': 2, 'gamma': .9, 'selector': {'type': 'random'}, 'dwell_time_scale_seconds': 1.0})
    try:
        start = task.reset(seed=42)
        dwell_index = bank.obs_dim + len(bank.actors)
        assert start.observations['car_0'][dwell_index] == 0
        first = task.selector.rng.integers(2**32, size=8)
        task.reset(seed=42)
        assert np.array_equal(first, task.selector.rng.integers(2**32, size=8))
        task.reset()
        assert not np.array_equal(first, task.selector.rng.integers(2**32, size=8))
        task.config['selector'] = {'type': 'learned'}
        task.reset(seed=43)
        for skill in (0, 0, 1):
            previous_elapsed = task.elapsed
            task.step({'car_0': np.array([skill], dtype=np.int64)})
            if skill == 1:
                assert task.dwell_seconds == pytest.approx(task.elapsed - previous_elapsed)
            else:
                assert task.dwell_seconds == pytest.approx(task.elapsed)
        # Identical fixed-skill trajectory under different macro partitions.
        outputs = []
        for interval in (1, 2, 5):
            task.config['selector'] = {'type': 'fixed', 'skill': 0}
            task.executor.interval = interval
            task.reset(seed=43)
            while not task.episode_done:
                result = task.step({'car_0': np.array([0], dtype=np.int64)})
                assert task.dwell_seconds == pytest.approx(task.elapsed)
                if result.after.observations:
                    assert result.after.observations['car_0'][dwell_index] == pytest.approx(np.tanh(task.elapsed))
            outputs.append(task.metrics())
        for name in ('return_ll_undiscounted', 'return_ll_globally_discounted'):
            assert [row['hierarchical/' + name] for row in outputs] == pytest.approx([outputs[0]['hierarchical/' + name]] * 3)
    finally:
        task.close()


def test_extended_preview_contract_and_invalid_scales(bank):
    import numpy as np
    from core.task_builder import create_race_task
    from core.scenario import load_and_expand_scenario
    from hierarchical.task import HierarchicalTask
    scenario = load_and_expand_scenario('scenarios/ppo_circle_pretrain_20k.yaml')
    task = create_race_task(scenario)
    try:
        with pytest.raises(ValueError, match='dwell_time_scale_seconds'):
            HierarchicalTask(task, bank, {'dwell_time_scale_seconds': 0})
        extended = HierarchicalTask(task, bank, {'preview': {'enabled': True, 'samples': 20, 'spacing_m': .6}})
        initial = extended.reset(seed=42)
        assert initial.observations['car_0'].shape == (bank.obs_dim + 9 + 40,)
        assert extended.spec.observation_contracts['car_0']['version'] == 2
        assert np.isfinite(initial.observations['car_0']).all()
    finally:
        task.close()
