#!/usr/bin/env python3
"""Generate, preflight, and optionally submit fixed-workload MARL benchmarks."""
import argparse
import csv
import hashlib
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess

REPO = Path(__file__).resolve().parents[2]
RUNTIME = ["bash", str(REPO / "scripts/hpc/runtime.sh")]
SUITE_MODES = {
    "smoke": ("serial", "strong", "mappo", "adaptation"),
    "core": ("serial", "collector", "strong", "weak", "mappo", "adaptation"),
    "full": ("serial", "collector", "density", "strong", "weak", "gpu", "mappo", "adaptation",
             "container", "transfers"),
    "nodes": ("strong", "weak"),
    "workers": ("collector",),
}
LEGACY_PROFILES = {"w04_n1g1": "collector_cuda_4", "w08_n1g1": "collector_cuda_8", "w16_n1g1": "strong_n1",
                   "n02_g1": "strong_n2", "n03_g1": "strong_n3"}


def integers(value):
    result = [int(part) for part in value.split(",")]
    if len(set(result)) != len(result) or any(n < 0 for n in result):
        raise argparse.ArgumentTypeError("expected distinct comma-separated nonnegative integers")
    return result


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--submit", action="store_true")
    action.add_argument("--dry-run", action="store_true", help="Preflight every configuration and print Slurm commands")
    action.add_argument("--plan-only", action="store_true", help="Generate configurations without training dependency imports")
    parser.add_argument("--config", type=Path, default=REPO / "configs/hpc_matrix.json")
    parser.add_argument("--suite", choices=SUITE_MODES, default="core")
    parser.add_argument("--mode", action="append", choices=SUITE_MODES["full"])
    parser.add_argument("--profile")
    parser.add_argument("--tag", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    parser.add_argument("--output-root", type=Path, default=Path(os.getenv("PROFILE_MATRIX_ROOT", REPO / "outputs/hpc_profile_matrix")))
    for flag in ("nodes", "collectors", "densities", "gpu-counts", "seeds"):
        parser.add_argument(f"--{flag}", type=integers)
    for flag in ("cpus-per-node", "gpus-per-node", "workers", "envs-per-worker", "reserved-cpus", "cpus-per-trial",
                 "trials", "weak-trials-per-node", "steps", "repetitions", "frames-per-batch", "n-steps", "batch-size",
                 "epochs", "checkpoint-steps"):
        parser.add_argument(f"--{flag}", type=int)
    parser.add_argument("--algorithm", choices=("ppo", "mappo"), help="Override the primary workload's algorithm")
    parser.add_argument("--scenario", help="Override the primary workload's scenario")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--learner", choices=("cpu", "cuda", "both"))
    parser.add_argument("--runtime", choices=("auto", "native", "crun", "apptainer"), default=os.getenv("MARL_RUNTIME", "auto"))
    parser.add_argument("--overhead-runtimes", default="native,crun,apptainer")
    parser.add_argument("--wandb-mode", choices=("disabled", "offline", "online"), default="disabled")
    parser.add_argument("--profiling", choices=("light", "stages", "cuda-sync"), default="light")
    parser.add_argument("--evaluation", action="store_true", help="Run fixed periodic and final selection evaluation")
    for flag in ("partition", "cpu-partition", "gpu-partition", "single-partition", "account", "qos", "cpu-qos", "gpu-qos",
                 "single-qos", "mem", "gpu-type"):
        parser.add_argument(f"--{flag}")
    parser.add_argument("--walltime", default="02:00:00")
    parser.add_argument("--independent-jobs", action="store_true", help="Submit without inter-profile Slurm dependencies")
    parser.add_argument("--transfer-repeats", type=int, default=5)
    return parser.parse_args()


def selected_runtime(name):
    if name != "auto":
        return name
    if os.getenv("MARL_SIF"):
        return "apptainer"
    if (os.getenv("CRUN") or shutil.which("crun.python3") or
            Path("/cm/shared/containers/python3/2025.1-py312/crun.python3").is_file()):
        return "crun"
    return "native"


def profiles(args, config):
    config = dict(config)
    for key in config:
        if key != "repetitions" and getattr(args, key, None) is not None:
            config[key] = getattr(args, key)
    modes = args.mode or SUITE_MODES[args.suite]
    smoke = args.suite == "smoke"
    workers, envs = config["workers"], config["envs_per_worker"]
    cpus, gpus = config["cpus_per_node"], config["gpus_per_node"]
    nodes = sorted(config["nodes"]) if not smoke or args.nodes is not None else [2]
    total = config["trials"] if not smoke or args.trials is not None else 2
    seeds = config["seeds"]
    runtime = selected_runtime(args.runtime)
    repetitions = args.repetitions if args.repetitions is not None else config["repetitions"].get(args.suite, 1)
    reserved = config["reserved_cpus"]
    if min(*nodes, *config["collectors"], *config["densities"], *config["gpu_counts"], workers, envs,
           cpus, total, repetitions, config["weak_trials_per_node"]) < 1 or min(gpus, reserved) < 0:
        raise ValueError("matrix allocation, workload and repetition counts must be positive")
    if len(seeds) != len(set(seeds)) or any(seed not in range(2**32) for seed in seeds):
        raise ValueError("training seeds must be distinct unsigned 32-bit integers")
    algorithm = args.algorithm or "ppo"
    source = str((REPO / (args.source or config["source"])).resolve())
    primary_scenario = args.scenario or config[f"{algorithm}_scenario"]
    primary_source = source if algorithm == "mappo" else None
    learner = args.learner or "both"
    devices = ("cpu", "cuda") if learner == "both" else (learner,)
    distributed_device = "cpu" if learner == "cpu" or gpus == 0 else "cuda"
    rows = []

    def profile(key, mode, device, n, c, g, w, e, trials, *, kind=algorithm, scenario=primary_scenario,
                pretrained=primary_source, environment=runtime, validation=False):
        if not validation and trials > len(seeds):
            raise ValueError(f"{key} needs {trials} distinct --seeds")
        minimum = 1 if w * e == 1 else w + reserved
        requested = args.cpus_per_trial if args.cpus_per_trial is not None else minimum
        if requested < minimum:
            raise ValueError(f"{key} needs {minimum} CPUs/trial")
        if args.cpus_per_node is None and mode in {"collector", "density", "gpu", "container", "legacy"}:
            c = max(c, requested * max(1, g))
        if requested > c and not validation:
            raise ValueError(f"{key} needs at least {requested} --cpus-per-node")
        per_node = c // requested
        if device == "cuda":
            per_node = min(per_node, g)
        if not per_node and not validation:
            raise ValueError(f"{key} has no trial capacity")
        row = dict(profile=key, modes=[mode], algorithm=kind, scenario=scenario, learner=device, runtime=environment,
                   nodes=n, cpus_per_node=c, gpus_per_node=g, workers=w, envs_per_worker=e, cpus_per_trial=requested,
                   reserved_cpus=reserved, trials=trials, seeds=seeds[:trials], concurrency=min(trials, per_node * n),
                   source=pretrained, validation=validation)
        if mode in {"strong", "weak"}:
            existing = next((item for item in rows if item["modes"][0] in {"strong", "weak"} and
                             all(item[k] == v for k, v in row.items() if k not in {"profile", "modes"})), None)
            if existing is not None:
                existing["modes"].append(mode)
                return
        rows.append(row)

    # A paired device comparison requests the same kind of host for both arms.
    # The CPU learner still receives no GPU resource from Ray.
    def comparison_gpus(device):
        return int(device == "cuda" or learner == "both" and not smoke)

    if "serial" in modes:
        for device in devices:
            profile(f"serial_{device}", "serial", device, 1, args.cpus_per_node or 1, comparison_gpus(device), 1, 1, 1)
    if "collector" in modes:
        for device in devices:
            for count in config["collectors"]:
                profile(f"collector_{device}_{count}", "collector", device, 1, cpus, comparison_gpus(device), count,
                        args.envs_per_worker or 1, 1)
    if "density" in modes:
        for device in devices:
            for density in config["densities"]:
                profile(f"density_{device}_{density}", "density", device, 1, cpus, comparison_gpus(device), workers, density, 1)
    if "strong" in modes:
        for n in nodes:
            profile(f"strong_n{n}", "strong", distributed_device, n, (args.cpus_per_node or 6) if smoke else cpus,
                    gpus if distributed_device == "cuda" else 0, (args.workers or 2) if smoke else workers,
                    (args.envs_per_worker or 1) if smoke else envs, total)
    if "weak" in modes:
        for n in nodes:
            trials = n * config["weak_trials_per_node"]
            profile(f"weak_n{n}", "weak", distributed_device, n, cpus, gpus if distributed_device == "cuda" else 0,
                    workers, envs, trials)
            row = next(item for item in rows if item["nodes"] == n and "weak" in item["modes"])
            if row["concurrency"] < trials:
                raise ValueError(f"Weak workload at {n} nodes cannot run all trials concurrently")
    if "gpu" in modes and learner != "cpu":
        concurrency_trials = args.trials or max(config["gpu_counts"])
        for g in config["gpu_counts"]:
            profile(f"gpu_g{g}", "gpu", "cuda", 1, args.cpus_per_node or cpus * g, g, workers, envs, concurrency_trials)
    representative_device = "cpu" if smoke and learner != "cuda" else distributed_device
    representative_cpus = args.cpus_per_node or (6 if smoke else cpus)
    representative_workers = (args.workers or 2) if smoke else workers
    representative_envs = (args.envs_per_worker or 1) if smoke else envs
    if "mappo" in modes:
        profile("mappo_pretrained", "mappo", representative_device, 1, representative_cpus,
                int(representative_device == "cuda"), representative_workers, representative_envs, 1,
                kind="mappo", scenario=config["mappo_scenario"], pretrained=source)
    if "adaptation" in modes:
        for arm, scenario in (("lora", config["lora_scenario"]), ("finetune", config["finetune_scenario"])):
            profile(f"ppo_{arm}", "adaptation", representative_device, 1, representative_cpus,
                    int(representative_device == "cuda"), representative_workers, representative_envs, 1,
                    kind="ppo", scenario=scenario, pretrained=source)
    if "container" in modes:
        runtimes = list(dict.fromkeys(args.overhead_runtimes.split(",")))
        if any(r not in {"native", "crun", "apptainer"} for r in runtimes):
            raise ValueError("--overhead-runtimes must contain native, crun or apptainer")
        for run in runtimes:
            profile(f"container_{run}", "container", representative_device, 1, representative_cpus,
                    int(representative_device == "cuda"), representative_workers, representative_envs, 1, environment=run)
    if "transfers" in modes:
        profile("ray_transfers", "transfers", "cpu", max(2, min(n for n in nodes if n > 1) if max(nodes) > 1 else 2),
                cpus, 0, 1, 1, 0, validation=True)

    if args.profile in {"n02_g2", "n03_g2"}:
        n = int(args.profile[1:3])
        profile(args.profile, "legacy", "cuda", n, cpus, 2, 8, 8, config["trials"])
    key = LEGACY_PROFILES.get(args.profile, args.profile)
    if args.suite == "workers" and args.profile == "w16_n1g1":
        key = "collector_cuda_16"
    rows = [row for row in rows if key is None or row["profile"] == key or
            key == f"weak_n{row['nodes']}" and "weak" in row["modes"]]
    if not rows:
        raise ValueError("No configurations match the chosen suite, mode and profile")
    settings = {key: args_value if (args_value := getattr(args, key)) is not None else
                config[f"smoke_{'frames' if key == 'frames_per_batch' else key}"] if smoke else config[key]
                for key in ("steps", "frames_per_batch", "n_steps", "batch_size", "epochs")}
    if min(settings.values()) <= 0:
        raise ValueError("Training budget and optimizer settings must be positive")
    for row in rows:
        for repetition in range(1, repetitions + 1):
            yield {**row, **settings, "repetition": repetition}


def sweep(args, row, experiment_id):
    w, e = row["workers"], row["envs_per_worker"]
    n, frames, batch = (row[k] for k in ("n_steps", "frames_per_batch", "batch_size"))
    if frames % (w * e) or n % frames or n % batch or row["steps"] % n:
        raise ValueError(f"{row['profile']}: incompatible budget, batch or collector slots")
    bench = {k: row[k] for k in ("profile", "modes", "repetition", "runtime", "nodes", "cpus_per_node", "gpus_per_node",
                                 "workers", "envs_per_worker", "reserved_cpus")}
    bench["suite"] = args.suite
    overrides = [f"experiment.parallel_envs={w}", f"experiment.envs_per_worker={e}",
                 "experiment.async_evaluation=false", "experiment.measure_services=true",
                 "++experiment.profiling_warmup_updates=1", "experiment.measure_collector_startup=true",
                 f"experiment.measure_stages={str(args.profiling != 'light').lower()}",
                 f"experiment.measure_cuda_sync={str(args.profiling == 'cuda-sync').lower()}",
                 f"algorithm.params.n_steps={n}", f"++algorithm.params.frames_per_batch={frames}",
                 f"algorithm.params.batch_size={batch}", f"algorithm.params.n_epochs={row['epochs']}",
                 "algorithm.params.lr_schedule=constant", "algorithm.params.target_kl=null",
                 "++logging.physics_episodes=false"]
    if row["source"]:
        bench["source_checkpoint"] = row["source"]
    if row["profile"] in {"ppo_lora", "ppo_finetune"}:
        overrides.append("maps=generated_straight")
    rate = .001 if row["algorithm"] == "ppo" and not row["source"] else .0001
    tags = ["hpc", args.suite, row["algorithm"], *row["modes"], row["runtime"], row["learner"],
            f"nodes-{row['nodes']}", f"cpus-{row['cpus_per_node']}", f"gpus-{row['gpus_per_node']}",
            f"worker-layout-{w}x{e}", f"repetition-{row['repetition']}"]
    return dict(name=f"MARL HPC {row['profile']}", experiment_id=experiment_id, benchmark=bench,
                algorithm=row["algorithm"], scenario=row["scenario"], total_steps=row["steps"], seeds=row["seeds"],
                sweep_seed=2026, search={"method": "grid", "parameters": {
                    "algorithm.params.learning_rate": {"type": "choice", "values": [rate]}}},
                resources_per_trial={"cpu": row["cpus_per_trial"], "gpu": int(row["learner"] == "cuda")},
                max_concurrent_trials=row["concurrency"], fixed_overrides=overrides,
                evaluation={"enabled": args.evaluation, "seed": 10042, "episodes": 1,
                            "every_steps": row["steps"], "max_steps": 256},
                wandb={"mode": args.wandb_mode, "group": f"hpc-{args.tag}-{row['algorithm']}", "tags": tags})


def sbatch_command(args, row, spec_path, environment, dependency, checkpoint):
    program = ["sbatch", "--parsable", "--export=ALL", f"--nodes={row['nodes']}", f"--ntasks={row['nodes']}", "--ntasks-per-node=1",
               f"--cpus-per-task={row['cpus_per_node']}", f"--time={args.walltime}"]
    if not row["gpus_per_node"]:
        partition, qos = args.cpu_partition, args.cpu_qos
    elif row["nodes"] == 1 and row["modes"][0] in {"collector", "density", "gpu"}:
        partition, qos = args.single_partition or args.gpu_partition, args.single_qos or args.gpu_qos
    else:
        partition, qos = args.gpu_partition, args.gpu_qos
    for option, value in (("partition", args.partition or partition), ("account", args.account),
                          ("qos", args.qos or qos), ("mem", args.mem)):
        if value:
            program.append(f"--{option}={value}")
    if row["gpus_per_node"]:
        gpu_type = f"{args.gpu_type}:" if args.gpu_type else ""
        program.append(f"--gres=gpu:{gpu_type}{row['gpus_per_node']}")
    if dependency:
        program.extend([f"--dependency=afterany:{dependency}", "--kill-on-invalid-dep=no"])
    overrides = {**environment, "RESTORE": "0", "RAY_TUNE_REPO": str(REPO), "RAY_TUNE_JOB_ROOT": row["root"],
                 "RAY_TUNE_FIXED_NODES": str(row["nodes"]), "RAY_TUNE_FIXED_CPUS_PER_NODE": str(row["cpus_per_node"]),
                 "RAY_TUNE_FIXED_GPUS_PER_NODE": str(row["gpus_per_node"]), "MARL_VALIDATE_CLUSTER": "1",
                 "MARL_HOMOGENEOUS_GPUS": "1"}
    if row["validation"]:
        overrides.update(MARL_VALIDATE_ONLY="1", MARL_VALIDATION_ROOT=row["root"], MARL_RAY_TRANSFERS=str(args.transfer_repeats))
    else:
        overrides.update(MARL_VALIDATE_ONLY="0", MARL_RAY_TRANSFERS="0")
        if row["source"]:
            overrides["MARL_VALIDATION_INPUTS"] = ":".join(filter(None, (os.getenv("MARL_VALIDATION_INPUTS"), row["source"])))
    if row.get("contract"):
        overrides.update(MARL_EXPECTED_BENCHMARK_CONTRACT=row["contract"],
                         MARL_EXPECTED_BENCHMARK_SOFTWARE=row["software"])
    program.append("scripts/hpc/ray_tune.sbatch")
    if spec_path:
        overrides["MARL_EXPECTED_BENCHMARK_SPEC_SHA"] = hashlib.sha256(spec_path.read_bytes()).hexdigest()
        program.extend(["--sweep-spec", str(spec_path), "--root", row["root"],
                        "--checkpoint-every-steps", str(checkpoint), "--trial-timeout", "0"])
    return program, overrides


def main():
    args = arguments()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.tag):
        raise ValueError("--tag may contain letters, numbers, hyphens and underscores")
    if args.submit:
        if shutil.which("sbatch") is None:
            raise ValueError("sbatch unavailable")
        tracked = ["src", "configs", "scenarios", "scripts", "run.py", "Dockerfile", ".dockerignore", "pyproject.toml", "requirements.txt"]
        if subprocess.check_output(["git", "status", "--porcelain", "--", *tracked], text=True).strip():
            raise ValueError("Submit from a reviewed, clean checkout")
    if args.transfer_repeats < 1 or args.checkpoint_steps is not None and args.checkpoint_steps < 1:
        raise ValueError("Transfer repeats and checkpoint interval must be positive")
    rows = list(profiles(args, json.loads(args.config.read_text())))
    out = args.output_root.resolve() / args.tag
    out.mkdir(parents=True, exist_ok=False)
    specs, validation = out / "specs", out / "validation"
    specs.mkdir()
    validation.mkdir()
    (out / "runs").mkdir()
    bind_roots = ":".join(filter(None, (os.getenv("MARL_SHARED_ROOTS"), str(out))))
    selection = []
    failures = []
    for row in rows:
        name = f"{row['profile']}_r{row['repetition']}"
        experiment_id = f"profile_{args.tag}_{name}"
        row.update(experiment_id=experiment_id, root=str(out / "runs" / name), job_id="", dependency="",
                   preflight_status="planned", failure_reason="")
        checkpoint = args.checkpoint_steps or int(os.getenv("RAY_TUNE_CHECKPOINT_STEPS", min(65536, row["steps"] // 2 or 1)))
        env = {"MARL_RUNTIME": row["runtime"], "MARL_SHARED_ROOTS": bind_roots}
        spec_path = None if row["validation"] else specs / f"{name}.yaml"
        selection.append((row, spec_path, env, checkpoint))
        if spec_path:
            spec_path.write_text(json.dumps(sweep(args, row, experiment_id), indent=2) + "\n")
        if args.plan_only:
            continue
        report = validation / f"{name}.json"
        cmd = [*RUNTIME, "python", "scripts/ray_tune_trials.py", "--preflight-only", "--sweep-spec", str(spec_path),
               "--checkpoint-every-steps", str(checkpoint), "--cluster-nodes", str(row["nodes"]),
               "--cpus-per-node", str(row["cpus_per_node"]), "--gpus-per-node", str(row["gpus_per_node"]),
               "--preflight-report", str(report)] if spec_path else [*RUNTIME, "python", "-c", "import ray; from ray import tune"]
        with (validation / f"{name}.log").open("w") as log:
            result = subprocess.run(cmd, env={**os.environ, **env, "RESTORE": "0"}, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            row["failure_reason"] = f"See validation/{name}.log"
            if row["modes"] == ["container"]:
                row["preflight_status"] = "unavailable"
            else:
                row["preflight_status"] = "failed"
                failures.append(name)
        else:
            row["preflight_status"] = "passed"
            if spec_path:
                identity = json.loads(report.read_text())
                if args.submit and row["learner"] == "cuda" and identity["cuda_build"] is None:
                    row["failure_reason"] = "CUDA workloads require a CUDA-enabled PyTorch build"
                    if row["modes"] == ["container"]:
                        row["preflight_status"] = "unavailable"
                    else:
                        row["preflight_status"] = "failed"
                        failures.append(name)
                    continue
                row["contract"] = ",".join(identity["contracts"])
                row["comparison_contract"] = ",".join(identity["comparison_contracts"])
                row["software"] = json.dumps({"versions": identity["versions"], "cuda_build": identity["cuda_build"]}, sort_keys=True)
            print(f"Preflight passed {name}", flush=True)

    native_baseline = next((row for row in rows if row["modes"] == ["container"] and row["runtime"] == "native"
                            and row["preflight_status"] == "passed"), None)
    matched = {"container": (native_baseline["contract"], native_baseline["software"])} if native_baseline else {}
    for row in rows:
        if row["preflight_status"] != "passed" or row["validation"]:
            continue
        for mode in row["modes"]:
            group = "primary" if mode in {"serial", "collector", "density", "strong", "weak", "gpu"} else mode
            signature = (row["comparison_contract"], row["software"])
            previous = matched.setdefault(group, signature)
            if previous != signature:
                row["failure_reason"] = "Effective workload or software differs from its comparison group"
                if mode == "container":
                    row["preflight_status"] = "unavailable"
                else:
                    row["preflight_status"] = "failed"
                    failures.append(row["profile"])
    jobs = out / "jobs.tsv"
    fields = ["profile", "experiment_id", "job_id", "nodes", "gpus_per_node", "cpus_per_node", "workers", "envs_per_worker",
              "trials", "steps_per_trial", "dependency", "suite", "modes", "learner", "algorithm", "scenario", "runtime",
              "repetition", "seeds", "cpus_per_trial", "concurrency", "root", "contract", "comparison_contract", "software", "preflight_status",
              "failure_reason", "spec", "checkpoint_steps", "command"]
    previous = None
    with jobs.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for row, spec_path, env, checkpoint in selection:
            row.update(steps_per_trial=row["steps"], suite=args.suite, spec=spec_path or "", checkpoint_steps=checkpoint)
            row["dependency"] = previous or ""
            cmd, overrides = sbatch_command(args, row, spec_path, env, previous, checkpoint)
            row["command"] = shlex.join(["env", *(f"{k}={v}" for k, v in overrides.items()), *cmd])
            if row["preflight_status"] == "passed" and not failures:
                if args.submit:
                    result = subprocess.run(cmd, env={**os.environ, **overrides, "SLURM_EXPORT_ENV": "ALL"},
                                            capture_output=True, text=True)
                    job = result.stdout.strip().split(";", 1)[0]
                    if result.returncode or not job.isdigit():
                        row["failure_reason"] = result.stderr.strip() or f"Unexpected sbatch response: {result.stdout}"
                        failures.append(row["profile"])
                    else:
                        row["job_id"] = job
                        previous = None if args.independent_jobs else job
                else:
                    row["job_id"] = "DRY_RUN"
                    print(row["command"])
            writer.writerow({**row, "modes": ",".join(row["modes"]), "seeds": ",".join(map(str, row["seeds"]))})
            stream.flush()
    print(f"Manifest {jobs}")
    if failures:
        raise SystemExit(f"Failed configurations: {', '.join(failures)}")


if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        raise SystemExit(str(error))
