from __future__ import annotations

import math
from contextlib import nullcontext

import torch
from torchrl.data import LazyTensorStorage, SamplerWithoutReplacement, TensorDictReplayBuffer
from torchrl.objectives.utils import distance_loss

from training.runtime import profiling_sample_indices


# ClipPPOLoss/MAPPOLoss consume precomputed advantages and targets here: their
# fallback value estimator (and its next-state in_keys) is never invoked.
# Keep state_value for the critic contract, and bounded/latent actions for
# entropy, likelihood/KL, and saturation diagnostics. loc/scale are recomputed.
PPO_OPTIMIZATION_KEYS = ("observation", "action", "raw_action", "raw_log_prob",
                         "advantage", "value_target", "state_value")
# TorchRL's loss reduction also reads these when supplied by direct PPO callers.
# The synchronous, unpadded collector does not normally produce either key.
PPO_OPTIONAL_OPTIMIZATION_KEYS = (("collector", "mask"), "shifted_valid")
MAPPO_OPTIMIZATION_KEYS = tuple(("agents", key) for key in PPO_OPTIMIZATION_KEYS) + (
    ("agents", "index"), "state")


_UPDATE_METRICS = ("train/policy_loss", "train/value_loss", "train/entropy", "train/approx_kl", "train/clip_fraction")
_ENTROPY_METRIC = "train/optimizer_entropy/"
_ROUTING_METRICS = tuple(_ENTROPY_METRIC + key for key in (
    "routing_policy_entropy", "joint_policy_entropy", "effective_routing_entropy", "routing_bonus", "total_bonus"))
_DURATION_METRICS = tuple(_ENTROPY_METRIC + key for key in ("duration_policy_entropy", "duration_bonus"))


def update_metric_names(agent):
    if not getattr(agent, "hierarchical", None):
        return _UPDATE_METRICS
    adaptive = getattr(getattr(agent.actor, "spec", None), "durations", ())
    return _UPDATE_METRICS + _ROUTING_METRICS + (_DURATION_METRICS if adaptive else ())


def mean_update_metrics(rows, *, names=_UPDATE_METRICS, profile=None):
    """Transfer averaged optimizer metrics to the CPU once."""
    if rows:
        means = torch.stack(rows).mean(dim=0)
        cpu = (profile("metrics_device_to_cpu", means.cpu, device=means.device)
               if profile and means.device.type != "cpu" else means.cpu())
        means = profile("tensor_to_python", cpu.tolist) if profile else cpu.tolist()
    else:
        means = [0.0] * len(names)
    return dict(zip(names, means))


@torch.no_grad()
def _approx_kl(agent, batch, key, parameters=None):
    current = batch.clone(False)
    if parameters is None or getattr(agent, "hierarchical", None):
        dist = agent.probabilistic_actor.get_dist(current)
    else:
        # Match the PPO/MAPPO parameter modules' expansion and agent shape,
        # using the actor outputs already evaluated by the TorchRL objective.
        mean, std = parameters
        shape = batch[key("raw_action")].shape
        current[key("loc")] = mean.reshape(shape)
        current[key("scale")] = std.expand_as(mean).reshape(shape)
        dist = agent.probabilistic_actor.build_dist_from_params(current)
    log_ratio = dist.log_prob(batch[key("raw_action")]) - batch[key("raw_log_prob")]
    return (torch.expm1(log_ratio) - log_ratio).mean()


def loss_forward(agent, batch, *, group=None, detail=None):
    """The complete differentiable objective, used directly or through DDP."""
    def key(name):
        return (group, name) if group else name
    parameters = None
    def capture(module, inputs, output):
        nonlocal parameters
        parameters = output
    with agent.actor.register_forward_hook(capture):
        with detail("sampled_loss_forward") if detail else nullcontext():
            losses = agent.loss_module(batch)
    if parameters is None:
        raise RuntimeError("The PPO objective did not evaluate the current actor")
    hierarchical = getattr(agent, "hierarchical", None)
    adaptive = hierarchical and getattr(getattr(agent.actor, "spec", None), "durations", ())
    entropy_metrics = ()
    with detail("sampled_entropy") if detail else nullcontext():
        if adaptive:
            routing, duration = agent.actor.distribution(*parameters).entropy_parts()
            # Preserve the legacy joint reduction before weighting the default objective.
            entropy = (routing + duration).mean()
            routing_entropy, duration_entropy = routing.mean(), duration.mean()
        else:
            entropy = routing_entropy = agent.actor.entropy_from_parameters(*parameters).mean()
        objective = getattr(agent, "entropy_objective", None)
        if hierarchical:
            settings = objective or {}
            effective_routing = routing_entropy / settings.get("routing_entropy_divisor", 1)
            routing_bonus = settings.get("routing_entropy_coef", agent.ent_coef) * effective_routing
            split_bonus = routing_bonus
            if adaptive:
                duration_bonus = settings.get("duration_entropy_coef", agent.ent_coef) * duration_entropy
                split_bonus = routing_bonus + duration_bonus
            entropy_bonus = split_bonus if objective else agent.ent_coef * entropy
            entropy_metrics = (routing_entropy, entropy, effective_routing, routing_bonus, entropy_bonus)
            if adaptive:
                entropy_metrics += (duration_entropy, duration_bonus)
        else:
            entropy_bonus = agent.ent_coef * entropy
    critic_loss = losses.get("loss_critic", torch.zeros((), device=agent.device))
    loss = losses["loss_objective"] + critic_loss - entropy_bonus
    with torch.no_grad():
        if agent.target_kl is None:
            with detail("sampled_kl") if detail else nullcontext():
                kl = _approx_kl(agent, batch, key, parameters)
        else:
            kl = torch.zeros((), device=agent.device)
        if agent.vf_coef:
            value_loss = critic_loss / agent.vf_coef
        else:
            values = agent.value_module(batch.clone(False))[key("state_value")]
            value_loss = distance_loss(values, batch[key("value_target")], agent.critic_loss).mean()
    clip_fraction = losses.get('clip_fraction', None)
    if clip_fraction is None:
        with torch.no_grad():
            distribution = agent.probabilistic_actor.get_dist(batch.clone(False))
            ratio = (distribution.log_prob(batch[key('raw_action')]) - batch[key('raw_log_prob')]).exp()
            clip_fraction = ((ratio - 1).abs() > agent.clip_range).float().mean()
    clip_fraction = clip_fraction.detach().mean()
    row = torch.stack((losses["loss_objective"].detach(), value_loss.detach(), entropy.detach(), kl, clip_fraction,
                       *(metric.detach() for metric in entropy_metrics)))
    return loss, row


def optimize_ppo(agent, data, *, group=None):
    def key(name):
        return (group, name) if group else name

    execution = getattr(agent, "distributed", None)
    local_samples = data.numel() if data is not None else 0
    total_samples = int(execution.sum(local_samples)) if execution else local_samples
    if not total_samples:
        return {}
    composition_stats = {}
    distribution = getattr(agent.actor, 'spec', None)
    if local_samples and distribution is not None:
        from hierarchical.composition import coefficient_transform
        with torch.no_grad():
            actions = data[key('raw_action')]
            old_log_prob = data[key('raw_log_prob')]
            parameters = agent.actor(data[key('observation')][:min(local_samples, 1024)])
            valid = agent.actor.valid_action(actions) & old_log_prob.isfinite().all()
            likelihood = 'duration/joint' if distribution.categorical else 'composition'
            metric_keys = [f'{likelihood}/log_probability_mean', f'{likelihood}/log_probability_std']
            overall = [old_log_prob.mean(), old_log_prob.std(correction=0)]
            if distribution.durations:
                routing_entropy, duration_entropy = agent.actor.distribution(*parameters).entropy_parts()
                joint = (routing_entropy + duration_entropy).mean()
                metric_keys += ['duration/routing_policy_entropy', 'duration/duration_policy_entropy',
                                'duration/joint_policy_entropy', 'distribution_entropy']
                overall += [routing_entropy.mean(), duration_entropy.mean(), joint, joint]
            else:
                metric_keys.append('distribution_entropy')
                overall.append(agent.actor.entropy_from_parameters(*parameters).mean())
            values = []
            if not distribution.categorical:
                coefficient = coefficient_transform(actions, distribution, agent.actor.temperature)
                names = [entry['name'] for entry in agent.hierarchical['bank']['skills']]
                if not distribution.convex:
                    names = names[1:]
                if not distribution.layerwise:
                    metric_keys += ['composition/coefficient_mean', 'composition/coefficient_std']
                    overall += [coefficient.mean(), coefficient.std(correction=0)]
                values = [coefficient.mean(dim=0).flatten(), coefficient.std(dim=0, correction=0).flatten()]
                prefixes = [f'composition/layer/{layer}' for layer in distribution.layers] or ['composition']
                metric_keys += [f'{prefix}/{stat}/{name}' for stat in ('mean', 'std') for prefix in prefixes for name in names]
                if distribution.simplex:
                    concentration = coefficient_transform(parameters[0], distribution)
                    metric_keys += [f'{prefix}/concentration_mean' for prefix in prefixes]
                    metric_keys += [f'{prefix}/concentration/{name}' for prefix in prefixes for name in names]
                    values += [concentration.mean(dim=(0, -1)).flatten(), concentration.mean(dim=0).flatten()]
                else:
                    for stat, parameter in zip(('latent_mean', 'latent_std'), parameters[:2]):
                        metric_keys += [f'composition/{stat}']
                        metric_keys += [f'composition/{stat}/{i}' for i in range(distribution.composition_dim)]
                        values += [parameter.mean().reshape(1), parameter.mean(dim=0)]
            packed = torch.cat([valid.reshape(1), torch.stack(overall), *values]).cpu().tolist()
            if not packed[0]:
                raise ValueError('Invalid composition action or nonfinite rollout likelihood')
            composition_stats = {f'train/{name}': value for name, value in zip(metric_keys, packed[1:])}
    region = getattr(agent, "profile_region", None)
    count = getattr(agent, "profile_count", None)
    with region("advantage_normalization") if region else nullcontext():
        advantage = data[key("advantage")] if local_samples else None
        normalized = (execution.normalize_advantage(advantage, total_samples) if execution else
                      (advantage - advantage.mean()) / (advantage.std(correction=0) + 1e-8))
        if local_samples:
            data[key("advantage")] = normalized
    with region("replay_construction") if region else nullcontext():
        replay = (TensorDictReplayBuffer(
            storage=LazyTensorStorage(local_samples, device=agent.device),
            sampler=SamplerWithoutReplacement(drop_last=False),
            batch_size=None if execution else agent.batch_size,
        ) if local_samples else None)
    with region("replay_population") if region else nullcontext():
        if replay is not None:
            replay.extend(data)
    rows, early_stop = [], False
    last_kl = torch.zeros((), device=agent.device)
    target_kl = getattr(agent, "target_kl", None)
    samples = (profiling_sample_indices(agent.n_epochs * math.ceil(total_samples / agent.batch_size),
                                        getattr(agent, "profiling_detail_samples", 0) or 0)
               if region else ())
    minibatches = replay_samples = actor_forwards = 0
    with region("optimizer_loop") if region else nullcontext():
        for _ in range(agent.n_epochs):
            quotas = (execution.minibatches(local_samples, agent.batch_size) if execution else
                      ((None, None) for _ in range(math.ceil(local_samples / agent.batch_size))))
            for quota, global_size in quotas:
                detail = region if minibatches in samples else None
                def sample():
                    return replay.sample(batch_size=quota) if execution else replay.sample()
                if execution and not quota:
                    batch = None
                elif detail:
                    with detail("sampled_minibatch_sampling"):
                        batch = sample()
                else:
                    batch = sample()
                minibatches += 1
                size = batch.numel() if batch is not None else 0
                replay_samples += size
                if target_kl is not None:
                    actor_forwards += bool(size)
                    with detail("sampled_kl") if detail else nullcontext():
                        kl = (_approx_kl(agent, batch, key) if size else torch.zeros((), device=agent.device))
                        if execution:
                            kl = execution.sum(kl * size) / global_size
                        last_kl = kl
                        measured_kl = float(kl)
                        if not math.isfinite(measured_kl) or measured_kl > target_kl:
                            early_stop = True
                            break
                if execution:
                    execution.begin_backward(bool(size))
                loss, row = (agent.distributed_loss(batch, group, detail) if execution else
                             loss_forward(agent, batch, group=group, detail=detail))
                actor_forwards += bool(size)
                if target_kl is not None:
                    row[3] = last_kl
                if execution:
                    row = execution.sum(row * size) / global_size
                    # DDP averages rank gradients: undo that averaging before
                    # applying the exact sample-weighted global mean.
                    loss = loss * (execution.world_size * size / global_size)
                last_kl = row[3]
                agent.optimizer.zero_grad()
                with detail("sampled_backward") if detail else nullcontext():
                    loss.backward()
                    if execution:
                        execution.finish_backward()
                with detail("sampled_gradient_clipping") if detail else nullcontext():
                    torch.nn.utils.clip_grad_norm_(agent._optim_parameters, agent.max_grad_norm)
                with detail("sampled_optimizer_step") if detail else nullcontext():
                    agent.optimizer.step()
                rows.append(row)
            if early_stop:
                break
    if count:
        count("ppo_minibatches", minibatches)
        count("replay_samples", replay_samples)
        count("optimization_actor_forwards", actor_forwards)
    with region("final_metric_aggregation") if region else nullcontext():
        profile = getattr(agent, "profile_call", None)
        names = update_metric_names(agent)
        metrics = (profile("metric_reduction", mean_update_metrics, rows, names=names, profile=profile, device=agent.device)
                   if profile else mean_update_metrics(rows, names=names))
        log_stds = [p.detach().reshape(-1) for name, p in agent.actor.named_parameters()
                    if name == "log_std" or name.endswith(".log_std") or name.startswith("log_stds.")]
        saturation = ((data[key("action")].abs() >= 1 - 1e-6).float() if local_samples else None)
        if execution:
            saturated, actions = execution.sum([
                float(saturation.sum()) if saturation is not None else 0.,
                saturation.numel() if saturation is not None else 0.]).tolist()
            saturation_mean = saturated / max(actions, 1)
        else:
            saturation_mean = float(saturation.mean())
        metrics.update({
            "train/learning_rate": agent.optimizer.param_groups[0]["lr"],
            "train/rollout_steps": local_samples, "train/optimizer_steps": len(rows),
            "train/kl_early_stop": float(early_stop), "train/last_checked_kl": float(last_kl),
            "train/action_saturation": saturation_mean,
            "train/action_std": float(torch.cat(log_stds).clamp(agent.actor.LOG_STD_MIN, agent.actor.LOG_STD_MAX).exp().mean()) if log_stds else 0.0,
        })
    agent.step_update_scheduler(len(rows))
    metrics.update(composition_stats)
    if getattr(agent, "hierarchical", None):
        objective = getattr(agent, "entropy_objective", None) or {}
        metrics[_ENTROPY_METRIC + "routing_entropy_coef"] = objective.get("routing_entropy_coef", agent.ent_coef)
        if getattr(distribution, "durations", ()):
            metrics[_ENTROPY_METRIC + "duration_entropy_coef"] = objective.get("duration_entropy_coef", agent.ent_coef)
        metrics.pop("train/action_std", None)
        metrics.pop("train/action_saturation", None)
        metrics.update({"hierarchical/" + key.removeprefix("train/"): value
                        for key, value in list(metrics.items())
                        if key in {"train/policy_loss", "train/value_loss", "train/entropy", "train/approx_kl"}})
    return metrics
