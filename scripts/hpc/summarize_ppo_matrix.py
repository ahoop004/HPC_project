#!/usr/bin/env python3
"""Aggregate independent Slurm allocations, native trial counters, and Ray validation."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import statistics as stats
import subprocess

REPO = Path(__file__).resolve().parents[2]
WORK = ("environment_steps", "physics_steps", "agent_steps", "optimizer_steps")


def csv_rows(path, delimiter=","):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def save_csv(path, rows):
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        if keys:
            writer.writeheader()
            writer.writerows(rows)


def read_json(path):
    return json.loads(path.read_text())


def finite(value):
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (ValueError, TypeError):
        return None


def average(data):
    values = [value for item in data if (value := finite(item)) is not None]
    return stats.mean(values) if values else None


def slurm_accounting(job):
    result = dict(slurm_state=None, slurm_exit_code=None, slurm_reason=None, allocation_seconds=None,
                  queue_seconds=None, accounting_error=None)
    if not job.isdigit():
        return result
    try:
        response = subprocess.check_output(
            ["sacct", "-X", "-n", "-P", "-j", job, "--format=JobIDRaw,ElapsedRaw,State%40,ExitCode,Reason,Submit,Start"],
            text=True, stderr=subprocess.STDOUT, timeout=10)
        for line in response.splitlines():
            identity, elapsed, state, exitcode, reason, submit, start = map(str.strip, line.split("|"))
            if identity == job:
                seconds = None
                if submit and start and start != "Unknown":
                    seconds = (datetime.fromisoformat(start) - datetime.fromisoformat(submit)).total_seconds()
                result.update(slurm_state=state, slurm_exit_code=exitcode, slurm_reason=reason,
                              allocation_seconds=int(elapsed), queue_seconds=seconds)
                return result
        result["accounting_error"] = "allocation missing from sacct"
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        result["accounting_error"] = str(exc)
    return result


def allocation_attempt(root, job):
    attempts = root / "attempts"
    if job.isdigit():
        candidates = [p for p in attempts.glob(f"{job}*") if p.name == job or p.name.startswith(job + "_r")]
    else:
        candidates = list(attempts.glob("local_*"))
    return max(candidates, key=lambda p: p.stat().st_mtime) if candidates else None


def summarize_usage(attempt, execution):
    samples = []
    for path in attempt.glob("usage_*.csv"):
        raw = csv_rows(path)
        # Keep samples associated with trial execution, excluding Ray startup
        # and any configured validation or hold time.
        samples.extend({**row, "file": path.name} for row in raw if
                       execution.get("ensemble_started_unix", 0) <= float(row["unix"]) <=
                       execution.get("ensemble_finished_unix", math.inf))
    cpu = list({(row["file"], row["unix"]): row for row in samples}.values())
    fields = ("affinity_cpu_percent", "job_memory_bytes", "host_available_bytes", "shm_used_bytes",
              "ray_object_store_bytes", "gpu_util_percent", "gpu_memory_used_mib", "gpu_memory_util_percent")
    values = {key: average(row.get(key) for row in (samples if key.startswith("gpu_") else cpu)) for key in fields}
    for key in ("ray_spilled_bytes_total", "ray_restored_bytes_total"):
        per_node = defaultdict(list)
        for row in cpu:
            if (value := finite(row.get(key))) is not None:
                per_node[row["file"]].append(value)
        values[key] = sum(max(group) - min(group) for group in per_node.values()) if per_node else None
    return values


def native_trial(result, record, root):
    path = Path(result["training_output_dir"])
    if not path.is_dir():
        path = root / "trial_runs" / path.name
    summary = read_json(path / "run_summary.json")
    if any(finite(summary.get(key)) is None or summary[key] < 0 for key in WORK):
        raise ValueError(f"Invalid native workload counters in {path}")
    if record.get("modes"):
        if summary["environment_steps"] != int(record["steps_per_trial"]) or result["environment_steps"] != summary["environment_steps"]:
            raise ValueError(f"Actual decisions differ from budget in {path}")
        if result.get("benchmark_contract") != record.get("contract"):
            raise ValueError(f"Effective workload differs from preflight in {path}")
        if str(summary.get("perf/learner_device", "")).split(":")[0] != record["learner"]:
            raise ValueError(f"Learner device differs from the manifest in {path}")
        if summary.get("perf/collection_device") != "cpu":
            raise ValueError(f"Collection device differs from the manifest in {path}")
    trial = {key: summary[key] for key in WORK}
    trial.update({key: value for key, value in summary.items()
                  if key.startswith("perf/") and (isinstance(value, str) or finite(value) is not None)})
    trial.update(seed=result.get("seed"), hostname=result.get("hostname"), trainer_wall_seconds=result.get("trainer_wall_seconds"),
                 recovered_or_retried=result.get("recovered_or_retried"), experiment_id=record["experiment_id"],
                 profile=record["profile"], repetition=record.get("repetition") or "1")
    config_path = path / "config_snapshot.json"
    if config_path.is_file():
        counts = read_json(config_path)["provenance"].get("parameter_counts", {})
        trial.update({key: counts[key] for key in ("learner_total", "learner_trainable", "learner_frozen") if key in counts})
    final_evaluation = path / "final_evaluation" / "evaluation_report.json"
    if final_evaluation.is_file():
        summary = read_json(final_evaluation)["summary"]
        trial.update({f"eval/{key}": summary[key] for key in (
            "mean_episode_reward", "completion_rate", "collision_rate", "mean_valid_lap_time_s", "valid_laps")
            if key in summary})
    trial["training_output_dir"] = str(path)
    for name in ("collection_seconds", "update_seconds"):
        values = [value for line in csv_rows(path / "update_metrics.csv")
                  if (value := finite(line.get(f"perf/{name}"))) is not None] if (path / "update_metrics.csv").is_file() else []
        if values:
            trial[f"perf/updates_total/{name}"] = sum(values)
    return trial


def allocation(record):
    root = Path(record.get("root") or REPO / "outputs" / f"ray_tune_{record['experiment_id']}")
    row = {**record, **slurm_accounting(record["job_id"]), "completed_trials": 0}
    row["gpus_total"] = int(row["nodes"]) * int(row["gpus_per_node"])
    row["cpus_total"] = int(row["nodes"]) * int(row["cpus_per_node"])
    attempt = allocation_attempt(root, record["job_id"])
    execution, timings, hardware, transfers = {}, {}, [], []
    if attempt:
        if (attempt / "execution.json").is_file():
            execution = read_json(attempt / "execution.json")
        if (attempt / "allocation_timing.tsv").is_file():
            timings = dict(line.split("\t", 1) for line in (attempt / "allocation_timing.tsv").read_text().splitlines())
        hardware = [read_json(path) for path in sorted(attempt.glob("hardware_*.json"))]
        if (attempt / "ray_transfers.json").is_file():
            transfers = read_json(attempt / "ray_transfers.json")["samples"]
        row.update(summarize_usage(attempt, execution))
    row["hardware"] = "; ".join(sorted({node["cpu"]["model"] or "unknown" for node in hardware}))
    models = {device["model"] for node in hardware for device in node["gpus"]}
    row["hardware_signature"] = sorted({
        json.dumps([node["cpu"].get(key) for key in ("model", "architecture", "physical_cores", "logical_cpus")]
                   + [sorted({(gpu["model"], gpu.get("memory_bytes"), gpu.get("driver") or "")
                              for gpu in node["gpus"]})], sort_keys=True)
        for node in hardware
    })
    row["gpu_models"] = "; ".join(sorted(models))
    row["allocation_seconds"] = row["allocation_seconds"] or finite(timings.get("allocation_wall_seconds") or timings.get("batch_wall_seconds"))
    if row["queue_seconds"] is None and timings.get("slurm_submit_time") and timings.get("slurm_start_time"):
        try:
            row["queue_seconds"] = (datetime.fromisoformat(timings["slurm_start_time"]) -
                                    datetime.fromisoformat(timings["slurm_submit_time"])).total_seconds()
        except ValueError:
            pass
    for key in ("ray_launch_to_driver_seconds", "runtime_entry_seconds"):
        row[key] = finite(timings.get(key))
    row["driver_connect_seconds"] = finite(execution.get("driver_connect_seconds"))
    row["ensemble_makespan_seconds"] = finite(execution.get("ensemble_makespan_seconds"))
    reasons = [record["failure_reason"]] if record.get("failure_reason") else []
    if row["slurm_state"] not in {None, "COMPLETED"} or row["slurm_exit_code"] not in {None, "0:0"}:
        reasons.append(f"Slurm {row['slurm_state']} exit={row['slurm_exit_code']} {row['slurm_reason'] or ''}".strip())
    if timings.get("exit_code") not in {None, "0"}:
        reasons.append(f"Launcher exit {timings['exit_code']}")
    if record.get("modes") == "transfers":
        row.update(status="valid" if transfers and not reasons else "incomplete",
                   failure_reason="; ".join(reasons or ([] if transfers else ["missing Ray transfer samples"])))
        return row, [], [{**data, "profile": record["profile"], "repetition": record["repetition"]} for data in transfers]

    trials = []
    try:
        results = read_json(root / "results.json")
        if not isinstance(results, list) or any(not isinstance(result, dict) for result in results):
            raise ValueError("results.json must contain an array of trial records")
        for result in results:
            if result.get("status") != "completed" or result.get("error"):
                reasons.append(str(result.get("error") or result.get("status") or "trial incomplete"))
                continue
            row["completed_trials"] += 1
            trials.append(native_trial(result, record, root))
        if row["completed_trials"] != int(record["trials"]) or len(results) != int(record["trials"]):
            reasons.append("completed trial count differs from the manifest")
        if record.get("seeds") and sorted(t["seed"] for t in trials) != sorted(map(int, record["seeds"].split(","))):
            reasons.append("training seeds differ from the manifest")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        reasons.append(str(exc))
    if any(t.get("recovered_or_retried") for t in trials) or execution.get("restored") or int(execution.get("slurm_restart_count") or 0):
        reasons.append("workload used recovery or retries")
    if not row["ensemble_makespan_seconds"] or execution.get("status") != "completed":
        reasons.append("missing completed ensemble timing")
    if record.get("modes") and (len(hardware) != int(row["nodes"]) or len(row["hardware_signature"]) > 1 or len(models) > 1 or row["gpus_total"] and not models):
        reasons.append("missing allocation hardware or heterogeneous GPUs")
    complete = not reasons and bool(trials)
    row["status"] = "valid" if complete else "incomplete" if row["completed_trials"] < int(record["trials"]) else "invalid"
    row["failure_reason"] = "; ".join(dict.fromkeys(reasons))
    for metric in ("environment_steps_per_second", "steady_environment_steps_per_second", "physics_steps_per_second",
                   "learner_samples_per_second", "optimizer_steps_per_second", "elapsed_seconds", "steady_elapsed_seconds",
                   "training_wall_seconds", "cuda_parent_peak_allocated_bytes", "optimizer_state_tensor_bytes", "startup/collector_seconds"):
        row[metric] = average(t.get(f"perf/{metric}") for t in trials)
    for metric in ("learner_total", "learner_trainable", "learner_frozen"):
        row[metric] = average(t.get(metric) for t in trials)
    if trials:
        row.update({key: sum(t[key] for t in trials) for key in WORK})
        row["collector_processes_per_trial"] = average(t.get("perf/collector_processes") for t in trials)
    if complete:
        row["aggregate_decisions_per_second"] = row["environment_steps"] / row["ensemble_makespan_seconds"]
        if row["allocation_seconds"]:
            for resource in ("cpu", "gpu"):
                hours = row[f"{resource}s_total"] * row["allocation_seconds"] / 3600
                row[f"allocated_{resource}_hours"] = hours
                row[f"decisions_per_allocated_{resource}_hour"] = row["environment_steps"] / hours if hours else None
    return row, trials, []


def normalized_work(row):
    return tuple(row[key] / row["environment_steps"] for key in WORK[1:])


def scaling(rows):
    valid = [row for row in rows if row["status"] == "valid"]
    common = ("algorithm", "learner", "contract", "software", "hardware", "hardware_signature", "gpu_models",
              "cpus_per_node", "workers", "envs_per_worker", "cpus_per_trial", "steps_per_trial",
              "repetition", "runtime")
    for row in valid:
        modes = row.get("modes", "").split(",")
        if "combined" in modes:
            modes = ["combined_strong"] if row["profile"].startswith("combined_strong") else ["combined_weak"]
        for mode in ("strong", "weak", "combined_strong", "combined_weak", "multigpu"):
            if mode not in modes:
                continue
            gpu_scale = mode == "multigpu"
            weak = mode.endswith("weak")
            field = "gpus_per_node" if gpu_scale else "nodes"
            fields = common + (() if gpu_scale else ("gpus_per_node",))
            p = int(row[field])
            candidates = [base for base in valid if str(base[field]) == "1"
                          and (mode in base.get("modes", "").split(",") or base["profile"].startswith(mode + "_"))
                          and all(base.get(key) == row.get(key) for key in fields)]
            baseline = next(iter(candidates), None)
            if baseline is None:
                row[f"{mode}_comparison_issue"] = "No matching valid baseline allocation"
                continue
            expected = int(baseline["trials"]) * (p if weak else 1)
            base_seeds = baseline["seeds"].split(",")
            if (int(row["trials"]) != expected or row["seeds"].split(",")[:len(base_seeds)] != base_seeds
                    or normalized_work(row) != normalized_work(baseline)):
                row[f"{mode}_comparison_issue"] = "Actual physics, learner or optimizer workload differs"
                continue
            ratio = baseline["ensemble_makespan_seconds"] / row["ensemble_makespan_seconds"]
            row[f"{mode}_efficiency"] = ratio if weak else ratio / p
            if weak:
                row[f"{mode}_normalized_time"] = 1 / ratio
            else:
                row[f"{mode}_speedup"] = ratio
                row[f"{mode}_time_seconds"] = row["ensemble_makespan_seconds"]


def comparable_throughput(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["status"] != "valid":
            continue
        for mode in row.get("modes", "").split(","):
            if mode in {"serial", "multicore", "hybrid", "density", "layout", "multigpu"}:
                groups[(mode, row.get("repetition"))].append(row)
    for (mode, _), group in groups.items():
        reference = min(group, key=lambda row: (int(row["workers"]), int(row["envs_per_worker"]),
                                                int(row["gpus_per_node"]), row["learner"]))
        for row in group:
            fields = ("hardware", "hardware_signature", "gpu_models", "contract", "software", "seeds", "runtime")
            if all(row.get(key) == reference.get(key) for key in fields) and normalized_work(row) == normalized_work(reference):
                rate = ("aggregate_decisions_per_second" if mode == "multigpu" else
                        "steady_environment_steps_per_second")
                row[f"{mode}_matched_throughput"] = row.get(rate)
                if mode in {"serial", "multicore", "hybrid"} and row.get(rate) and reference.get(rate):
                    speedup = row[rate] / reference[rate]
                    row[f"{mode}_training_speedup"] = speedup
                    if mode != "serial":
                        row[f"{mode}_collector_efficiency"] = speedup * int(reference["workers"]) / int(row["workers"])
            else:
                row[f"{mode}_comparison_issue"] = "Allocated hardware or actual workload differs"


METRICS = (*(f"{mode}_matched_throughput" for mode in ("serial", "multicore", "hybrid", "density", "layout", "multigpu")),
           *(f"{mode}_training_speedup" for mode in ("serial", "multicore", "hybrid")),
           "multicore_collector_efficiency", "hybrid_collector_efficiency",
           "multigpu_speedup", "multigpu_efficiency", "combined_strong_speedup", "combined_strong_efficiency",
           "combined_weak_efficiency", "ensemble_makespan_seconds", "allocation_seconds", "queue_seconds", "runtime_entry_seconds",
           "ray_launch_to_driver_seconds", "driver_connect_seconds", "aggregate_decisions_per_second",
           "environment_steps_per_second", "steady_environment_steps_per_second", "physics_steps_per_second",
           "learner_samples_per_second", "optimizer_steps_per_second", "strong_time_seconds", "strong_speedup", "strong_efficiency",
           "weak_normalized_time", "weak_efficiency", "training_wall_seconds", "affinity_cpu_percent", "gpu_util_percent", "job_memory_bytes",
           "gpu_memory_used_mib", "gpu_memory_util_percent", "ray_object_store_bytes", "ray_spilled_bytes_total",
           "ray_restored_bytes_total", "elapsed_seconds", "steady_elapsed_seconds", "decisions_per_allocated_cpu_hour",
           "decisions_per_allocated_gpu_hour", "learner_total", "learner_trainable", "learner_frozen",
           "optimizer_state_tensor_bytes", "cuda_parent_peak_allocated_bytes")


def statistics_by_profile(rows):
    try:
        from scipy.stats import t
    except ImportError:
        t = None
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["profile"]].append(row)
    summaries = []
    for profile, group in grouped.items():
        valid = [row for row in group if row["status"] == "valid"]
        for key in METRICS:
            data = [row[key] for row in valid if row.get(key) is not None]
            if not data:
                continue
            mean, sd = stats.mean(data), stats.stdev(data) if len(data) > 1 else None
            ci = t.ppf(.975, len(data) - 1) * sd / math.sqrt(len(data)) if t is not None and len(data) >= 3 else None
            summaries.append(dict(profile=profile, modes=group[0].get("modes"), nodes=int(group[0]["nodes"]),
                                  workers=int(group[0]["workers"]), envs_per_worker=int(group[0]["envs_per_worker"]),
                                  gpus_per_node=int(group[0]["gpus_per_node"]),
                                  learner=group[0].get("learner"), metric=key, allocations=len(data),
                                  valid_allocations=len(valid), total_allocations=len(group), mean=mean, median=stats.median(data),
                                  stdev=sd, minimum=min(data), maximum=max(data),
                                  ci95_low=mean - ci if ci is not None else None, ci95_high=mean + ci if ci is not None else None))
    return summaries


def figures(out, stats_rows, trials, transfers):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = out / "figures"
    folder.mkdir(exist_ok=True)

    def plot(name, title, units, metric, *, mode=None, x=None, ideal=False):
        data = [r for r in stats_rows if r["metric"] == metric and
                (mode is None or mode in (r["modes"] or "").split(","))]
        if not data:
            return
        fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
        if x is None:
            ax.bar(range(len(data)), [row["mean"] for row in data], yerr=[row["stdev"] or 0 for row in data], capsize=3)
            ax.set_xticks(range(len(data)), [row["profile"].replace("_", " ") for row in data], rotation=30, ha="right")
        else:
            for learner in sorted({row["learner"] or "" for row in data}):
                series = sorted((row for row in data if (row["learner"] or "") == learner), key=lambda row: row[x])
                positions = [row[x] for row in series]
                ax.errorbar(positions, [row["mean"] for row in series], yerr=[row["stdev"] or 0 for row in series],
                            label=learner.upper(), marker="o", capsize=3)
            if ideal:
                positions = sorted({row[x] for row in data})
                ax.plot(positions, positions, "--", label="Ideal")
            ax.set_xticks(sorted({row[x] for row in data}))
            ax.set_xlabel(x.replace("_", " ").capitalize())
            ax.legend()
        ax.set(title=title, ylabel=units)
        ax.grid(axis="y", alpha=.25)
        fig.savefig(folder / f"{name}.png", dpi=180)
        plt.close(fig)

    for name, title, units, metric, mode, x in (
        ("serial", "Serial CPU and CUDA learner throughput", "Decisions/s", "serial_matched_throughput", "serial", None),
        ("multicore", "CPU collector scaling", "Decisions/s", "multicore_matched_throughput", "multicore", "workers"),
        ("hybrid", "CPU collectors with a CUDA learner", "Decisions/s", "hybrid_matched_throughput", "hybrid", "workers"),
        ("layout", "Collector layouts with 128 environments", "Decisions/s", "layout_matched_throughput", "layout", "workers"),
        ("density", "Environment density scaling", "Decisions/s", "density_matched_throughput", "density", "envs_per_worker"),
        ("strong_time", "Fixed ensemble execution time", "Seconds", "strong_time_seconds", "strong", "nodes"),
        ("strong_speedup", "Ensemble strong scaling speedup", "T₁ / Tₚ", "strong_speedup", "strong", "nodes"),
        ("strong_efficiency", "Ensemble strong scaling efficiency", "T₁ / (p × Tₚ)", "strong_efficiency", "strong", "nodes"),
        ("weak_time", "Weak scaling normalized execution time", "Tₚ / T₁", "weak_normalized_time", "weak", "nodes"),
        ("weak_efficiency", "Weak scaling efficiency", "T₁ / Tₚ", "weak_efficiency", "weak", "nodes"),
        ("multigpu", "Single-node independent GPU trials", "Decisions/s", "multigpu_matched_throughput", "multigpu", "gpus_per_node"),
        ("combined_strong", "Multi-node and multi-GPU ensemble speedup", "T₁ / Tₚ", "combined_strong_speedup", "combined", "nodes"),
        ("combined_weak", "Multi-node and multi-GPU weak scaling", "T₁ / Tₚ", "combined_weak_efficiency", "combined", "nodes"),
        ("aggregate_throughput", "Allocation ensemble throughput", "Decisions/s", "aggregate_decisions_per_second", None, None),
        ("trial_throughput", "Per-trial training throughput", "Decisions/s", "steady_environment_steps_per_second", None, None),
        ("gpu_utilization", "Allocated GPU utilization", "Percent", "gpu_util_percent", None, None),
        ("cpu_utilization", "CPU utilization within Slurm affinity", "Percent", "affinity_cpu_percent", None, None),
        ("cpu_efficiency", "CPU allocation efficiency", "Decisions/CPU-hour", "decisions_per_allocated_cpu_hour", None, None),
        ("gpu_efficiency", "GPU allocation efficiency", "Decisions/GPU-hour", "decisions_per_allocated_gpu_hour", None, None),
    ):
        plot(name, title, units, metric, mode=mode, x=x, ideal=name in {"strong_speedup", "combined_strong"})

    groups = defaultdict(list)
    valid_profiles = {r["profile"] for r in stats_rows}
    for trial in trials:
        if trial["profile"] not in valid_profiles:
            continue
        for key, value in trial.items():
            if key.startswith("perf/stages/steady/") and key.endswith("_seconds"):
                groups[(trial["profile"], key.rsplit("/", 1)[-1].removesuffix("_seconds"))].append(value)
    if groups:
        profiles = sorted({profile for profile, _ in groups})
        stages = sorted({stage for _, stage in groups})
        fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
        width = .8 / len(stages)
        for i, stage in enumerate(stages):
            ax.bar([j + i * width for j in range(len(profiles))],
                   [average(groups[(profile, stage)]) or 0 for profile in profiles], width, label=stage.replace("_", " "))
        ax.set_xticks([i + .4 for i in range(len(profiles))], profiles, rotation=30, ha="right")
        ax.set(title="Exclusive steady-state trainer timings", ylabel="Seconds per trial")
        ax.legend(fontsize="small", ncols=3)
        fig.savefig(folder / "stages.png", dpi=180)
        plt.close(fig)
    for clock, label in (("environment_steps", "Environment decisions"), ("wall_seconds", "Training wall time (s)")):
        fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
        for trial in trials:
            if trial["profile"] != "backbone":
                continue
            points = backbone_rewards(Path(trial["training_output_dir"]))
            points = sorted((row[clock], row["reward"]) for row in points if row.get(clock) is not None)
            if points:
                ax.plot(*zip(*points), alpha=.6, label=f"seed {trial['seed']}, run {trial['repetition']}")
        if ax.lines:
            ax.set(xlabel=label, ylabel="Mean reward per completed race", title="PPO backbone training")
            ax.legend()
            ax.grid(alpha=.25)
            fig.savefig(folder / f"backbone_reward_{clock}.png", dpi=180)
        plt.close(fig)
    if transfers:
        sizes = sorted({r["size_bytes"] for r in transfers})
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
        for ax, key, units in zip(axes, ("seconds", "mib_per_second"), ("Latency (seconds)", "Effective MiB/s")):
            data = [[r[key] for r in transfers if r["size_bytes"] == size] for size in sizes]
            ax.errorbar(sizes, [stats.mean(values) for values in data],
                        yerr=[stats.stdev(values) if len(values) > 1 else 0 for values in data], marker="o", capsize=3)
            ax.set(xscale="log", xlabel="Object size (bytes)", ylabel=units)
        fig.suptitle("Ray inter-node object transfer")
        fig.savefig(folder / "ray_transfers.png", dpi=180)
        plt.close(fig)


def backbone_rewards(path):
    """Aggregate chronological episode rewards in blocks of at most 50."""
    episodes = path / "episode_metrics.csv"
    if episodes.is_file():
        records = csv_rows(episodes)
    elif (path / "race_metrics.jsonl").is_file():
        records = [{"environment_steps": row["reported_at_environment_steps"],
                    "reward": row["training_return"], "wall_seconds": row.get("wall_seconds")}
                   for line in (path / "race_metrics.jsonl").read_text().splitlines()
                   if (row := json.loads(line)).get("phase", "training") == "training"]
    else:
        return []
    records = [row for row in records if finite(row["environment_steps"]) is not None and finite(row["reward"]) is not None]
    records.sort(key=lambda row: (float(row["environment_steps"]), finite(row.get("wall_seconds")) or 0))
    return [{"environment_steps": max(int(float(row["environment_steps"])) for row in block),
             "wall_seconds": max((value for row in block if (value := finite(row.get("wall_seconds"))) is not None), default=None),
             "reward": average(row["reward"] for row in block), "races": len(block)}
            for i in range(0, len(records), 50) if (block := records[i:i + 50])]


def run(manifest, *, output=None, make_figures=False):
    out = output or manifest.parent
    out.mkdir(parents=True, exist_ok=True)
    rows, trials, transfers = [], [], []
    for record in csv_rows(manifest, "\t"):
        try:
            row, native, samples = allocation(record)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            row, native, samples = {**record, "status": "invalid", "failure_reason": str(exc)}, [], []
        rows.append(row)
        trials.extend({**trial, "allocation_status": row["status"]} for trial in native)
        transfers.extend(samples)
    scaling(rows)
    comparable_throughput(rows)
    repetitions = statistics_by_profile(rows)
    save_csv(out / "summary.csv", rows)
    save_csv(out / "trials.csv", trials)
    save_csv(out / "repetitions.csv", repetitions)
    save_csv(out / "ray_transfers.csv", transfers)
    reward = [{**row, "seed": trial["seed"], "repetition": trial["repetition"]}
              for trial in trials if trial["profile"] == "backbone" and trial["allocation_status"] == "valid"
              for row in backbone_rewards(Path(trial["training_output_dir"]))]
    save_csv(out / "backbone_rewards.csv", reward)
    (out / "summary.json").write_text(json.dumps(
        {"allocations": rows, "trials": trials, "repetitions": repetitions, "ray_transfers": transfers, "backbone_rewards": reward},
        indent=2, allow_nan=False) + "\n")
    if make_figures:
        figures(out, repetitions, [t for t in trials if t["allocation_status"] == "valid"], transfers)
    print(f"{sum(r['status'] == 'valid' for r in rows)}/{len(rows)} valid allocations. Reports in {out}")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--figures", action="store_true")
    args = parser.parse_args()
    run(args.manifest.resolve(), output=args.output, make_figures=args.figures)
