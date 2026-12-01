"""Small compilation correctness checks; throughput experiments belong on HPC."""
from copy import deepcopy
import pickle

import pytest
import torch

from agents.common.compilation import resolve_compile_config, _CompiledCall
from agents.common.ppo_policy import PPOPolicy
from test_torchrl_ppo import agent, rollout

OPTIONS = dict(actor=True, critic=True, backend="aot_eager")


def test_compile_options_are_strict_and_default_is_eager():
    assert not any(resolve_compile_config()[key] for key in ("actor", "critic"))
    for value in (None, 1, {"actors": True}, {"actor": 1}, {"backend": []},
                  {"mode": "reduce-overhead"}, {"backend": "aot_eager", "mode": "max-autotune-no-cudagraphs"}):
        with pytest.raises(ValueError, match="compil|Compil"):
            resolve_compile_config(value)


def test_compiled_copies_own_parameters_and_reset_caches():
    policy = agent(hidden_dims=[4], compile_networks=OPTIONS)
    source = policy.actor.net
    expected = source(torch.ones(2, 1)).detach().clone()
    assert source.forward.compiled is not None
    for copied in (deepcopy(source), pickle.loads(pickle.dumps(source))):
        assert copied.forward.module is copied and copied.forward.compiled is None
        assert copied.forward.calls == 0
        torch.testing.assert_close(copied(torch.ones(2, 1)), expected)
        assert copied[0].weight is not source[0].weight
        copied.load_state_dict({key: torch.zeros_like(value) for key, value in source.state_dict().items()})
        torch.testing.assert_close(copied(torch.ones(3, 1)), torch.zeros(3, 2))
        torch.testing.assert_close(source(torch.ones(2, 1)), expected)


def test_inductor_options_disable_cuda_graphs(monkeypatch):
    calls = []
    def compile_fn(function, **kwargs):
        calls.append(kwargs)
        return function
    monkeypatch.setattr(torch, "compile", compile_fn)
    policy = agent(hidden_dims=[4], compile_networks={"actor": True, "mode": "max-autotune-no-cudagraphs"})
    policy.actor(torch.ones(2, 1))
    assert calls[0]["options"] == {"triton.cudagraphs": False, "max_autotune": True,
                                  "coordinate_descent_tuning": True}
    assert calls[0]["fullgraph"] and calls[0]["dynamic"]
    assert isinstance(policy.actor.net.forward, _CompiledCall)
    assert not isinstance(policy.critic.net.forward, _CompiledCall)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_inductor_forward_backward_and_output_lifetime(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA hardware unavailable")
    compiled = agent(hidden_dims=[4], device=device, compile_networks=True)
    eager = agent(hidden_dims=[4], device=device)
    for role in ("actor", "critic"):
        actual, reference = getattr(compiled, role).net, getattr(eager, role).net
        reference.load_state_dict(actual.state_dict())
        inputs = torch.ones(2, 1, device=device)
        output = actual(inputs)
        snapshot = output.detach().clone()
        torch.testing.assert_close(output, reference(inputs), rtol=1e-4, atol=1e-6)
        output.sum().backward()
        reference(inputs).sum().backward()
        for left, right in zip(actual.parameters(), reference.parameters()):
            torch.testing.assert_close(left.grad, right.grad, rtol=1e-4, atol=1e-6)
        actual(torch.zeros(3, 1, device=device))
        torch.testing.assert_close(output.detach(), snapshot, rtol=0, atol=0)
