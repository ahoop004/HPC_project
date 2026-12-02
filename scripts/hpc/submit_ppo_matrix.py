#!/usr/bin/env python3
"""Plan, preflight, and optionally submit circle-track PPO benchmarks."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor

REPO = Path(__file__).resolve().parents[2]
RUNTIME = ["bash", str(REPO / "scripts/hpc/runtime.sh")]
CORE = ("serial", "multicore", "hybrid", "multigpu", "strong", "weak")
FULL = (*CORE, "density", "layout", "combined", "transfers")
SUITE_MODES = {"smoke": CORE, "core": CORE, "full": FULL}
MODES = (*FULL, "backbone")


def integers(value):
    try:
        result = [int(part) for part in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Enter a comma-separated list of integers") from exc
    if len(set(result)) != len(result):
        raise argparse.ArgumentTypeError("Entries must be distinct")
    return result


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--submit", action="store_true")
    action.add_argument("--dry-run", action="store_true", help="Preflight and print commands (default)")
    action.add_argument("--plan-only", action="store_true", help="Generate manifest without runtime imports")
    parser.add_argument("--config", type=Path, default=REPO / "configs/hpc_matrix.json")
    parser.add_argument("--suite", choices=SUITE_MODES, default="core")
    parser.add_argument("--mode", action="append", choices=MODES)
    parser.add_argument("--profile", help="Restrict the plan to one named profile")
    parser.add_argument("--tag", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    parser.add_argument("--output-root", type=Path, default=REPO / "outputs/hpc_matrix")
    for flag in ("nodes", "collectors", "densities", "gpu-counts", "seeds"):
        parser.add_argument(f"--{flag}", type=integers)
    for flag in ("cpus-per-node", "single-cpus", "gpus-per-node", "workers", "envs-per-worker",
                 "gpu-workers", "gpu-envs-per-worker", "reserved-cpus", "trials", "weak-trials-per-node",
                 "steps", "repetitions", "frames-per-batch", "n-steps", "batch-size", "epochs",
                 "checkpoint-steps", "production-updates", "schedule-steps"):
        parser.add_argument(f"--{flag}", type=int)
    parser.add_argument("--learner", choices=("cpu", "cuda", "both"))
    parser.add_argument("--runtime", choices=("native", "apptainer"), default=os.getenv("MARL_RUNTIME", "apptainer"))
    parser.add_argument("--wandb-mode", choices=("disabled", "offline", "online"), default="disabled")
    parser.add_argument("--profiling", choices=("light", "stages", "cuda-sync"), default="light")
    for flag in ("partition", "cpu-partition", "gpu-partition", "account", "qos", "mem", "gpu-type"):
        parser.add_argument(f"--{flag}")
    parser.add_argument("--walltime", default="04:00:00")
    parser.add_argument("--transfer-repeats", type=int, default=5)
    parser.add_argument("--combined", action="store_true", help="Enable optional combined scaling in full suite")
    return parser.parse_args()


def profiles(args, config):
    config = {key: getattr(args, key, None) if getattr(args, key, None) is not None else val
              for key, val in config.items() if key != "repetitions"} | {
                  "repetitions": args.repetitions or config["repetitions"][args.suite]}
    modes = args.mode or SUITE_MODES[args.suite]
    smoke = args.suite == "smoke"
    nodes = sorted(args.nodes or ([1, 2] if smoke else config["nodes"]))
    workers = args.workers or (2 if smoke else config["workers"])
    envs = args.envs_per_worker or (1 if smoke else config["envs_per_worker"])
    cpus = args.cpus_per_node or (8 if smoke else config["cpus_per_node"])
    single_cpus = args.single_cpus or (16 if smoke else config["single_cpus"])
    total = args.trials or (2 if smoke else config["trials"])
    reserved = config["reserved_cpus"]
    seeds = config["seeds"]
    learner = args.learner or "both"
    ensemble_device = "cpu" if learner == "cpu" or config["gpus_per_node"] == 0 else "cuda"
    ensemble_gpus = config["gpus_per_node"] if ensemble_device == "cuda" else 0
    collector_counts = args.collectors or ([1, 2] if smoke else config["collectors"])
    if (min(*nodes, *collector_counts, *config["densities"], *config["gpu_counts"], workers, envs,
            cpus, single_cpus, total, config["weak_trials_per_node"], config["repetitions"]) < 1
            or min(reserved, config["gpus_per_node"]) < 0):
        raise ValueError("Invalid matrix counts")
    if len(seeds) != len(set(seeds)) or any(not 0 <= seed < 2**32 for seed in seeds):
        raise ValueError("Training seeds must be distinct unsigned 32-bit integers")
    rows = []

    def add(name, mode, device, n, c, g, w, e, trials=1, *, native=False, process=True,
            concurrent=None, validation=False):
        per_trial = w + max(reserved, 1) if process else 1
        slots = c // per_trial
        if device == "cuda":
            slots = min(slots, g)
        errors = []
        if not validation and (min(w, e, trials, slots) < 1 or trials > len(seeds)):
            errors.append(f"Need {per_trial} CPUs per trial and {trials} seeds, with {c} CPUs and {g} GPUs per node")
        concurrency = min(trials, n * slots) if concurrent is None else concurrent
        if concurrency > n * slots:
            errors.append(f"Need {concurrency} simultaneous trials, only {n * slots} fit")
        if mode == "weak" and slots != config["weak_trials_per_node"]:
            errors.append(f"Weak scaling requires exactly {config['weak_trials_per_node']} trial slots per node to fill every node")
        active_per_node = min(concurrency, slots)
        row = dict(profile=name, modes=[mode], algorithm="ppo", learner=device, runtime=args.runtime,
                   nodes=n, cpus_per_node=c, gpus_per_node=g, workers=w, envs_per_worker=e,
                   trials=trials, seeds=seeds[:trials], cpus_per_trial=per_trial, concurrency=concurrency,
                   max_trial_cpus_per_node=active_per_node * per_trial,
                   logical_cpu_headroom_per_node=c - active_per_node * per_trial,
                   validation=validation, native=native, process=process,
                   feasibility_error="; ".join(errors))
        if mode in {"strong", "weak"}:
            same = next((old for old in rows if set(old["modes"]) & {"strong", "weak"} and
                         all(row[key] == old[key] for key in row.keys() - {"modes", "profile"})), None)
            if same is not None:
                same["modes"].append(mode)
                return
        rows.append(row)

    if "serial" in modes:
        for device in ("cpu", "cuda") if learner == "both" else (learner,):
            add(f"serial_{device}", "serial", device, 1, 1, int(learner != "cpu"), 1, 1,
                native=True, process=False)
    for mode, device in (("multicore", "cpu"), ("hybrid", "cuda")):
        if mode in modes and learner in {"both", device}:
            for count in collector_counts:
                add(f"{mode}_{count}", mode, device, 1, single_cpus, int(learner != "cpu"),
                    count, args.envs_per_worker or 1, native=True)
    for mode in ("density", "layout"):
        if mode in modes:
            layouts = ([(workers, e) for e in config["densities"]] if mode == "density" else config["layouts"])
            for w, e in layouts:
                add(f"{mode}_{w}x{e}", mode, ensemble_device, 1, single_cpus,
                    int(ensemble_device == "cuda"), w, e, native=True)
    gpu_workers = config["gpu_workers"]
    gpu_envs = config["gpu_envs_per_worker"]
    if "multigpu" in modes and learner != "cpu":
        gpu_counts = args.gpu_counts or ([1, 2] if smoke else config["gpu_counts"])
        for g in gpu_counts:
            add(f"multigpu_g{g}", "multigpu", "cuda", 1, single_cpus, g,
                gpu_workers, gpu_envs, total, concurrent=min(total, g))
    for mode in ("strong", "weak"):
        if mode in modes:
            for n in nodes:
                weak = n * config["weak_trials_per_node"] if mode == "weak" else None
                add(f"{mode}_n{n}", mode, ensemble_device, n, cpus, ensemble_gpus,
                    workers, envs, weak or total, concurrent=weak)
    if "combined" in modes and (args.mode or args.combined) and learner != "cpu":
        g = max(config["gpu_counts"])
        for n in nodes:
            for kind, count in (("strong", args.trials or max(nodes) * g), ("weak", n * g)):
                add(f"combined_{kind}_n{n}", "combined", "cuda", n, single_cpus, g,
                    gpu_workers, gpu_envs, count, concurrent=count if kind == "weak" else None)
    if "transfers" in modes:
        n = next((n for n in nodes if n > 1), 2)
        add("ray_transfers", "transfers", "cpu", n, cpus, 0, 1, 1, 0, validation=True)
    if "backbone" in modes:
        w, e = args.workers or config["workers"], args.envs_per_worker or config["envs_per_worker"]
        add("backbone", "backbone", ensemble_device, 1, cpus, min(1, ensemble_gpus), w, e,
            native=True, process=w * e > 1)

    selected = [row for row in rows if not args.profile or row["profile"] == args.profile or
                ("weak" in row["modes"] and args.profile == f"weak_n{row['nodes']}")]
    if not selected:
        raise ValueError("No configurations match the selected modes and profile")
    for row in selected:
        production = row["profile"] == "backbone" or args.production_updates is not None
        row["scenario"] = "scenarios/ppo_backbone.yaml" if production else "scenarios/ppo_serial_profile.yaml"
        defaults = (15155200, 4096, 409600, 1024, 10) if production else (
            (2048, 256, 512, 128, 2) if smoke else
            tuple(config[key] for key in ("steps", "frames_per_batch", "n_steps", "batch_size", "epochs")))
        for key, val in zip(("steps", "frames_per_batch", "n_steps", "batch_size", "epochs"), defaults):
            row[key] = getattr(args, key) if getattr(args, key) is not None else val
        if args.production_updates is not None:
            row["steps"] = args.production_updates * row["n_steps"]
        n, frames, batch = (row[key] for key in ("n_steps", "frames_per_batch", "batch_size"))
        if (min(n, frames, batch, row["steps"], row["epochs"]) < 1 or
                frames % (row["workers"] * row["envs_per_worker"]) or n % frames or n % batch or row["steps"] % n):
            row["feasibility_error"] = "; ".join(filter(None, (
                row["feasibility_error"], "Budget, rollout, minibatch and collector slots must divide exactly")))
        for repetition in range(1, config["repetitions"] + 1):
            yield {**row, "repetition": repetition}


def specification(args, row):
    is_backbone = row["profile"] == "backbone" and args.production_updates is None
    production = row["scenario"].endswith("ppo_backbone.yaml")
    schedule = args.schedule_steps or (15155200 if production and not is_backbone else None)
    checkpoint = args.checkpoint_steps or (819200 if production else 2 * row["n_steps"])
    settings = {
        "experiment.parallel_envs": row["workers"], "experiment.envs_per_worker": row["envs_per_worker"],
        "experiment.force_process": row["process"], "experiment.measure_stages": args.profiling != "light",
        "++experiment.measure_cuda_sync": args.profiling == "cuda-sync", "experiment.schedule_steps": schedule,
        "experiment.measure_collector_startup": True, "++experiment.profiling_warmup_updates": 1,
        "algorithm.params.n_steps": row["n_steps"], "algorithm.params.frames_per_batch": row["frames_per_batch"],
        "algorithm.params.batch_size": row["batch_size"], "algorithm.params.n_epochs": row["epochs"],
        "execution.params.device": row["learner"], "execution.params.collection_device": "cpu",
        "checkpoint.every_steps": checkpoint, "evaluation.enabled": production,
        "++logging.physics_episodes": production, "wandb.enabled": args.wandb_mode != "disabled",
        "wandb.mode": "offline" if args.wandb_mode == "disabled" else args.wandb_mode,
    }
    return dict(experiment_id=row["experiment_id"], scenario=row["scenario"], steps=row["steps"], seeds=row["seeds"],
                resources={"cpu": row["cpus_per_trial"], "gpu": int(row["learner"] == "cuda")},
                overrides=[f"{key}={json.dumps(value)}" for key, value in settings.items()],
                modes=row["modes"], concurrency=row["concurrency"], final_evaluation=is_backbone,
                layout={"workers": row["workers"], "envs_per_worker": row["envs_per_worker"],
                        "process": row["process"], "frames": row["frames_per_batch"], "rollout": row["n_steps"]})


def launch(args, row, path, out):
    command = ["sbatch", "--parsable", "--export=ALL", f"--nodes={row['nodes']}",
               f"--ntasks={row['nodes']}", "--ntasks-per-node=1", f"--cpus-per-task={row['cpus_per_node']}",
               f"--time={args.walltime}", f"--output={out}/%x-%j.log"]
    partition = args.gpu_partition if row["gpus_per_node"] else args.cpu_partition
    for option, value in (("partition", partition or args.partition), ("account", args.account),
                          ("qos", args.qos), ("mem", args.mem)):
        if value:
            command.append(f"--{option}={value}")
    if row["gpus_per_node"]:
        gpu_type = f"{args.gpu_type}:" if args.gpu_type else ""
        command.append(f"--gres=gpu:{gpu_type}{row['gpus_per_node']}")
    env = dict(MARL_RUNTIME=row["runtime"], RESTORE="0", RAY_TUNE_JOB_ROOT=row["root"],
               MARL_SHARED_ROOTS=":".join(filter(None, (os.getenv("MARL_SHARED_ROOTS"), str(out)))),
               RAY_TUNE_FIXED_NODES=str(row["nodes"]), RAY_TUNE_FIXED_CPUS_PER_NODE=str(row["cpus_per_node"]),
               RAY_TUNE_FIXED_GPUS_PER_NODE=str(row["gpus_per_node"]), MARL_VALIDATE_CLUSTER="1",
               MARL_HOMOGENEOUS_GPUS="1",
               MARL_VALIDATE_ONLY=str(int(row["validation"])), MARL_NATIVE_BENCHMARK=str(int(row["native"])),
               MARL_RAY_TRANSFERS=str(args.transfer_repeats if row["validation"] else 0))
    if args.runtime == "apptainer" and os.getenv("MARL_CONTAINER_DIGEST"):
        env["MARL_CONTAINER_DIGEST"] = os.environ["MARL_CONTAINER_DIGEST"]
    if args.runtime == "apptainer" and os.getenv("MARL_SIF_REVISION"):
        env["MARL_SIF_REVISION"] = os.environ["MARL_SIF_REVISION"]
    command.append("scripts/hpc/ray_tune.sbatch")
    if path is not None:
        env["MARL_EXPECTED_BENCHMARK_SPEC_SHA"] = hashlib.sha256(path.read_bytes()).hexdigest()
        command.extend(["--spec", str(path), "--root", row["root"]])
    return command, env


def main():
    args = arguments()
    os.chdir(REPO)
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.tag):
        raise ValueError("Use letters, numbers, hyphens and underscores in --tag")
    if any(value is not None and value < 1 for value in (
            args.repetitions, args.production_updates, args.checkpoint_steps, args.schedule_steps, args.transfer_repeats,
            args.cpus_per_node, args.single_cpus, args.workers, args.envs_per_worker, args.gpu_workers,
            args.gpu_envs_per_worker, args.trials, args.weak_trials_per_node)):
        raise ValueError("Counts, repetitions, intervals and production updates must be positive")
    if args.production_updates is not None and args.steps is not None:
        raise ValueError("Choose --production-updates or --steps")
    if args.submit:
        if not shutil.which("sbatch"):
            raise ValueError("sbatch unavailable")
        if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
            raise ValueError("Submit from a clean source checkout")
    if not args.plan_only:
        result = subprocess.run([*RUNTIME, "--application-revision"], capture_output=True, text=True,
                                env={**os.environ, "MARL_RUNTIME": args.runtime})
        if result.returncode:
            raise ValueError(result.stderr.strip() or "Could not determine the expected application revision")
        application_revision = result.stdout.strip()
    if args.runtime == "apptainer" and not args.plan_only:
        image = os.getenv("MARL_SIF")
        if not image:
            raise ValueError("Set MARL_SIF to the container image before preflight")
        with Path(image).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if os.getenv("MARL_CONTAINER_DIGEST", digest).removeprefix("sha256:") != digest:
            raise ValueError("SIF digest differs from MARL_CONTAINER_DIGEST")
        os.environ["MARL_CONTAINER_DIGEST"] = "sha256:" + digest
    rows = list(profiles(args, json.loads(args.config.read_text())))
    out = args.output_root.resolve() / args.tag
    out.mkdir(parents=True, exist_ok=False)
    for name in ("specs", "preflight", "runs"):
        (out / name).mkdir()

    def prepare(row):
        name = f"{row['profile']}_r{row['repetition']}"
        row.update(experiment_id=f"{args.tag}_{name}", root=str(out / "runs" / name),
                   suite=args.suite, steps_per_trial=row["steps"], job_id="", preflight_status="planned",
                   failure_reason=row.pop("feasibility_error"))
        path = None if row["validation"] else out / "specs" / f"{name}.json"
        if path is not None:
            path.write_text(json.dumps(specification(args, row), indent=2) + "\n")
        row["spec"] = str(path) if path else ""
        argv, env = launch(args, row, path, out)
        if row["failure_reason"]:
            row["preflight_status"] = "failed"
        elif not args.plan_only:
            report = out / "preflight" / f"{name}.json"
            log_path = report.with_suffix(".log")
            runner = ["scripts/ray_tune_trials.py", "--preflight-only", "--spec", str(path),
                      "--cluster-nodes", str(row["nodes"]), "--cpus-per-node", str(row["cpus_per_node"]),
                      "--gpus-per-node", str(row["gpus_per_node"]), "--preflight-report", str(report)]
            with log_path.open("w") as log:
                result = subprocess.run([*RUNTIME, "python", *(runner if path else ["-c", "import ray"])],
                                        env={**os.environ, **env}, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                row.update(preflight_status="failed", failure_reason=f"See {log_path}")
            elif path:
                identity = json.loads(report.read_text())
                row.update(preflight_status="passed", contract=identity.pop("contract"),
                           expected_work=json.dumps(identity.pop("expected_work"), sort_keys=True),
                           software=json.dumps(identity, sort_keys=True))
                if row["learner"] == "cuda" and identity["cuda_build"] is None:
                    row.update(preflight_status="failed", failure_reason="The runtime uses a CPU-only PyTorch build")
                if identity["revision"] != application_revision:
                    row.update(preflight_status="failed", failure_reason="Runtime and expected application revisions differ")
                if not row["native"] and identity["versions"]["ray"] is None:
                    row.update(preflight_status="failed", failure_reason="Ray Tune is missing from the runtime")
                spec = specification(args, row)
                spec.update(contract=row["contract"], software=identity, expected_work=json.loads(row["expected_work"]))
                path.write_text(json.dumps(spec, indent=2) + "\n")
                argv, env = launch(args, row, path, out)
            else:
                row["preflight_status"] = "passed"
        return row, argv, env

    with ThreadPoolExecutor(max_workers=2) as pool:
        prepared = list(pool.map(prepare, rows))
    fields = ("profile experiment_id job_id nodes gpus_per_node cpus_per_node workers envs_per_worker "
              "trials steps_per_trial suite modes learner algorithm scenario runtime repetition seeds "
              "cpus_per_trial concurrency max_trial_cpus_per_node logical_cpu_headroom_per_node root contract "
              "expected_work software preflight_status failure_reason spec command").split()
    manifest = out / "jobs.tsv"
    failures = [row["profile"] for row, _, _ in prepared if row["preflight_status"] == "failed"]
    with manifest.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for row, argv, env in prepared:
            row["command"] = shlex.join(["env", *(f"{k}={v}" for k, v in env.items()), *argv])
            if args.submit and not failures:
                result = subprocess.run(argv, env={**os.environ, **env}, capture_output=True, text=True)
                job = result.stdout.strip().split(";", 1)[0]
                if result.returncode or not job.isdigit():
                    row["failure_reason"] = result.stderr.strip() or f"Invalid sbatch result {result.stdout!r}"
                    failures.append(row["profile"])
                else:
                    row["job_id"] = job
            elif not args.submit:
                print(row["command"])
            writer.writerow({**row, "modes": ",".join(row["modes"]), "seeds": ",".join(map(str, row["seeds"]))})
            stream.flush()
    print(f"Manifest {manifest}")
    if failures:
        raise SystemExit(f"Failed configurations: {', '.join(failures)}")


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
