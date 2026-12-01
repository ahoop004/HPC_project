"""Categorical PPO pieces compatible with the existing optimizer and collectors."""
import torch
from torch import nn
from torch.distributions import Categorical, Independent
from agents.common.networks import build_head, model_spec
from hierarchical.composition import RoutingWithDuration, valid_duration_index, validate_inference


class SkillDistribution(Independent):
    def __init__(self, logits, validate_args=None):
        super().__init__(Categorical(logits=logits, validate_args=validate_args), 1, validate_args=validate_args)


class CategoricalActor(nn.Module):
    categorical = True
    routing_class = SkillDistribution
    routing_kwargs = {}

    def __init__(self, obs_dim, n_skills, network, *, spec=None):
        super().__init__()
        self.spec, self.n_skills = spec, n_skills
        n_durations = len(spec.durations) if spec is not None else 0
        self.net = build_head(obs_dim, n_skills + n_durations, model_spec(network, 'actor'))
        if n_durations:
            output = [module for module in self.net.modules() if isinstance(module, nn.Linear)][-1]
            nn.init.zeros_(output.weight[n_skills:])
            nn.init.zeros_(output.bias[n_skills:])

    def forward(self, observation):
        values = self.net(observation)
        if self.spec is not None and self.spec.durations:
            return values[..., :self.n_skills].unsqueeze(-2), values[..., self.n_skills:]
        return (values.unsqueeze(-2),)

    def get_action(self, observation, deterministic=False, *, return_raw=False):
        dist = self.distribution(*self(observation))
        action = dist.mode if deterministic else dist.sample()
        output = (action, dist.log_prob(action))
        return (*output, action.clone()) if return_raw else output

    def distribution(self, logits, duration_logits=None):
        if duration_logits is not None:
            return RoutingWithDuration(duration_logits, routing_class=self.routing_class, logits=logits)
        return SkillDistribution(logits)

    def entropy_from_parameters(self, *parameters):
        return self.distribution(*parameters).entropy()

    def valid_action(self, action):
        if action.ndim == 0 or action.shape[-1] != self.spec.action_dim or action.dtype != torch.int64:
            raise ValueError('Invalid categorical action shape or dtype')
        return (valid_duration_index(action[..., 0], self.n_skills)
                & valid_duration_index(action[..., 1], len(self.spec.durations))).all()

    @torch.no_grad()
    def inference_action(self, observation, *, strategy='representative', samples=32,
                         temperature=None, top_k=None, split_entropy=False):
        validate_inference('categorical', strategy, samples, top_k, temperature)
        dist = self.distribution(*self(observation))
        action = dist.mode if strategy == 'representative' else dist.sample()
        entropy = dist.entropy_parts() if split_entropy else dist.entropy()
        return action[..., 0], action[..., 1], entropy


class DurationGAE(nn.Module):
    """Gamma and lambda are in LL decision units; stop traces at every reset."""
    def __init__(self, critic, gamma=.99, lmbda=.95):
        super().__init__()
        self.critic, self.gamma, self.lmbda = critic, gamma, lmbda

    @torch.no_grad()
    def forward(self, data, time_dim=None):
        # Inputs are [time, features] or [trajectory, time, features].
        axis = data.ndim - 1 if time_dim is None else time_dim
        value = self.critic(data['observation']).unsqueeze(-1)
        next_value = self.critic(data['next', 'observation']).unsqueeze(-1)
        reward = data['next', 'reward']
        duration = data['steps_to_next_obs']
        if torch.any(duration < 1):
            raise ValueError('Macro duration must be positive')
        terminated = data['next', 'terminated']
        done = data['next', 'done']
        delta = reward + self.gamma ** duration * (~terminated) * next_value - value
        trace = (self.gamma * self.lmbda) ** duration * (~done)
        advantage = torch.zeros_like(delta)
        carry = torch.zeros_like(delta.select(axis, 0))
        for i in range(data.batch_size[axis] - 1, -1, -1):
            carry = delta.select(axis, i) + trace.select(axis, i) * carry
            advantage.select(axis, i).copy_(carry)
        data['state_value'] = value
        data['advantage'] = advantage
        data['value_target'] = advantage + value
        return data
