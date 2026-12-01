#!/usr/bin/env python3
"""Run one PPO benchmark allocation with native subprocesses or Ray Tune."""

import argparse
import csv
import fcntl
import io
import json
import math
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from ray_tune_sweeps import digest, read_spec, software, workload


def atomic_json(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


@contextmanager
def exclusive(path, *, wait_seconds=0):
    """Reject concurrent allocations/retries writing the same persistent output."""
    with path.open("a") as stream:
        deadline = time.monotonic() + wait_seconds
        while True:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError as exc:
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"Already in use: {path.parent}") from exc
                time.sleep(.1)
        yield stream


class Tail:
    """Incremental complete-record reader; re-read only on replacement/truncation.

    CSVLogger atomically replaces CSVs when expanding their schema. Retain a
    small prefix/tail fingerprint too, to detect same-inode rewrites. Incomplete
    lines (including quoted multiline CSV records) stay pending until flushed.
    """

    def __init__(self, path, *, csv_file=False, at_end=False):
        self.path, self.csv_file = path, csv_file
        self.offset = 0
        self.identity = None
        self.fields = None
        self.prefix = self.anchor = b""
        if at_end:
            self.read(discard=True)

    def read(self, *, discard=False):
        rows = []
        try:
            with self.path.open("rb") as stream:
                stat = os.fstat(stream.fileno())
                identity = (stat.st_dev, stat.st_ino)
                prefix = stream.read(len(self.prefix))
                stream.seek(max(0, self.offset - len(self.anchor)))
                anchor = stream.read(len(self.anchor))
                if (identity != self.identity or stat.st_size < self.offset
                        or prefix != self.prefix or anchor != self.anchor):
                    self.offset, self.fields = 0, None
                self.identity = identity
                stream.seek(self.offset)
                while True:
                    start = stream.tell()
                    line = stream.readline()
                    if not line or not line.endswith(b"\n"):
                        break
                    try:
                        if self.csv_file:
                            # strict CSV parsing waits for the end of quoted records.
                            while True:
                                try:
                                    values = next(csv.reader(io.StringIO(line.decode()), strict=True))
                                    break
                                except csv.Error:
                                    more = stream.readline()
                                    if not more or not more.endswith(b"\n"):
                                        stream.seek(start)
                                        values = None
                                        break
                                    line += more
                            if values is None:
                                break
                            if self.fields is None:
                                self.fields = values
                            elif not discard and len(values) == len(self.fields):
                                rows.append(dict(zip(self.fields, values)))
                        else:
                            value = json.loads(line)
                            if not discard:
                                rows.append(value)
                    except (ValueError, UnicodeDecodeError):
                        # A complete malformed line must not poison future polling.
                        pass
                    self.offset = stream.tell()
                stream.seek(0)
                self.prefix = stream.read(min(self.offset, 128))
                stream.seek(max(0, self.offset - 128))
                self.anchor = stream.read(min(self.offset, 128))
        except FileNotFoundError:
            pass
        return rows


def scalars(values, prefix=""):
    result = {}
    for key, value in values.items():
        if value is None or isinstance(value, (dict, list)):
            continue
        if isinstance(value, str):
            if value in {"True", "False"}:
                value = value == "True"
            else:
                try:
                    value = float(value)
                except ValueError:
                    continue
        if isinstance(value, (bool, int, float)) and math.isfinite(value):
            result[prefix + key] = value
    return result


COUNTERS = {"environment_steps": "train/environment_steps", "learner_samples": "train/agent_steps",
            "completed_episodes": "train/completed_episodes", "updates": "train/updates",
            "optimizer_steps": "train/optimizer_steps_total"}


class Metrics:
    """Native metrics plus monotonic Tune progress aliases across recovery.

    Fresh episodes can change learner participation and episode counts during
    replay. ``train/*`` retains native values; unprefixed counters retain their
    high-water marks until replay catches up, without redefining Tune iterations.
    """
    def __init__(self, out, saved=None, *, resumed=False):
        self.updates = Tail(out / "update_metrics.csv", csv_file=True, at_end=resumed)
        self.evaluations = Tail(out / "evaluation_history.jsonl", at_end=resumed)
        self.values = dict(saved or {})
        self.eval_clock = (self.values.get("eval/environment_steps", -1),
                           self.values.get("eval/policy_version", -1))
        self.update_clock = (self.values.get("adapter/csv_environment_steps", -1),
                             self.values.get("adapter/csv_updates", -1))

    def poll(self):
        changed = False
        for row in self.updates.read():
            values = scalars(row)
            steps, updates = values.get("train/environment_steps", 0), values.get("train/updates", 0)
            if ((steps, updates) > self.update_clock
                    and steps >= self.values.get("environment_steps", -1)
                    and updates >= self.values.get("updates", -1)):
                self.update_clock = (steps, updates)
                self.values.update(values)
                self.values.update({"adapter/csv_environment_steps": steps, "adapter/csv_updates": updates})
                self.values.update({name: max(self.values.get(name, 0), int(values[key]))
                                    for name, key in COUNTERS.items() if key in values})
                changed = True
        for row in self.evaluations.read():
            clock = (row.get("environment_steps", 0), row.get("policy_version", 0))
            if clock <= self.eval_clock:
                continue
            self.eval_clock = clock
            self.values.update(scalars(row, "eval/"))
            for index, value in enumerate(row.get("selection_score", [])):
                if value is not None and math.isfinite(value):
                    self.values[f"eval/selection_score/{index}"] = value
            changed = True
        return changed

    def progress(self, progress):
        if progress["environment_steps"] < self.values.get("environment_steps", -1):
            return
        for name, key in COUNTERS.items():
            source = {"learner_samples": "agent_steps"}.get(name, name)
            if source in progress:
                self.values[key] = progress[source]
                self.values[name] = max(self.values.get(name, 0), progress[source])

    def summary(self, out):
        summary = json.loads((out / "run_summary.json").read_text())
        self.progress(summary)
        self.values.update({k: v for k, v in scalars(summary).items() if k.startswith("perf/")})
        return summary


def stop_group(process):
    pid = process.pid
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        process.poll()  # Reap the leader; a zombie otherwise keeps its group alive.
        try:
            os.killpg(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(.1)
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def supervise(parent_pid, command):
    """Watch the Ray worker even if it dies while its function thread reports.

    This process has its own session; trainers/collectors share a second process
    group. Signal handlers run here on the main thread, outside Ray's threads.
    """
    process = None
    runtime_path = os.environ.get("RAY_TUNE_ATTEMPT_PATH")
    started_unix, started_clock = time.time(), time.monotonic()

    def runtime(complete=False):
        if runtime_path:
            atomic_json(Path(runtime_path) / "execution.json", {
                "started_unix": started_unix, "observed_unix": time.time(),
                "wall_seconds": time.monotonic() - started_clock,
                "closed": complete, "returncode": process.returncode if process else None})

    def interrupted(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        process = subprocess.Popen(command, start_new_session=True)
        runtime()
        next_sample = time.monotonic() + 5
        while process.poll() is None:
            if os.getppid() != parent_pid:
                raise SystemExit("Ray worker exited; terminating trainer process group")
            if time.monotonic() >= next_sample:
                runtime()
                next_sample = time.monotonic() + 5
            time.sleep(.5)
        return process.wait()
    finally:
        if process is not None:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            stop_group(process)
            process.wait()
        runtime(complete=True)


def _attempts(out):
    path = out / "attempts"
    path.mkdir(exist_ok=True)
    return path


@contextmanager
def execution_attempt(root, operation):
    directory = os.getenv("RAY_TUNE_ALLOCATION_DIR")
    attempt = Path(directory) if directory else Path(tempfile.mkdtemp(prefix="local_", dir=_attempts(root)))
    path = attempt / "execution.json"
    job = os.getenv("SLURM_JOB_ID")
    record = {"operation": operation, "mode": "slurm" if job else "local", "hostname": socket.gethostname(),
              "slurm_job_id": job, "slurm_partition": os.getenv("SLURM_JOB_PARTITION"),
              "slurm_account": os.getenv("SLURM_JOB_ACCOUNT"), "slurm_qos": os.getenv("SLURM_JOB_QOS"),
              "slurm_restart_count": os.getenv("SLURM_RESTART_COUNT"), "started_unix": time.time(),
              "status": "running"}
    started = time.monotonic()
    atomic_json(path, record)
    try:
        yield path, record
        record["status"] = "completed"
    except BaseException as exc:
        record["status"] = "interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "failed"
        raise
    finally:
        record.update(finished_unix=time.time(), execution_wall_seconds=time.monotonic() - started)
        atomic_json(path, record)


def visible_resources(*, slurm=False, batch=False):
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    cpus = os.process_cpu_count() if hasattr(os, "process_cpu_count") else os.cpu_count()
    cpus = cpus or 1
    if affinity is not None:
        cpus = min(cpus, len(affinity))
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            cpus = min(cpus, max(1, int(quota) // int(period)))
    except (OSError, ValueError):
        pass
    visible = os.getenv("CUDA_VISIBLE_DEVICES")
    gpu_ids = "SLURM_JOB_GPUS" if batch else "SLURM_STEP_GPUS"
    step_gpus = os.getenv(gpu_ids, "") if slurm else None
    if slurm and not step_gpus and int(os.getenv("SLURM_GPUS_ON_NODE", "0")):
        raise ValueError(f"Slurm reports GPUs without step device IDs in {gpu_ids}")
    gpus = 0
    if not slurm or step_gpus:
        from torch import cuda

        gpus = cuda.device_count() if cuda.is_available() else 0
    if slurm:
        cpus = min(cpus, int(os.getenv("SLURM_CPUS_PER_TASK", "1")))
        if step_gpus and (not visible or gpus != len(step_gpus.split(","))):
            raise ValueError(f"Slurm GPUs {step_gpus} disagree with CUDA visibility {visible!r} ({gpus} usable GPUs)")
    return {"cpu": cpus, "gpu": gpus}, affinity


def trial_slots(resources, nodes):
    return sum(min(int(node.get(key, 0) // amount) for key, amount in resources.items() if amount)
               for node in nodes)


def validate_capacity(resources, nodes):
    if not trial_slots(resources, nodes):
        raise ValueError(f"Trial resources {resources} do not fit on any single Ray node. Node capacities: {nodes}")


def cluster_nodes(ray):
    expected_nodes = int(os.getenv("RAY_EXPECTED_NODES", "0"))
    expected_gpus = int(os.getenv("RAY_EXPECTED_GPUS", "0"))
    # The Slurm launcher sets these from the per-node probes. An external cluster
    # normally needs no readiness contract, but can still opt into a startup wait.
    capacity_env = {"cpu": "RAY_EXPECTED_CPUS_PER_NODE", "gpu": "RAY_EXPECTED_GPUS_PER_NODE"}
    exact_capacity = {key: int(os.environ[name]) for key, name in capacity_env.items() if name in os.environ}
    deadline = time.monotonic() + 180
    while True:
        nodes = [{"host": n.get("NodeManagerHostname"), "cpu": n.get("Resources", {}).get("CPU", 0),
                  "gpu": n.get("Resources", {}).get("GPU", 0)} for n in ray.nodes() if n["Alive"]]
        if not expected_nodes or len(nodes) == expected_nodes:
            if any(any(node[key] != amount for key, amount in exact_capacity.items()) for node in nodes):
                raise RuntimeError(f"Ray nodes differ from the allocation ({exact_capacity} per node): {nodes}")
            if sum(n["gpu"] for n in nodes) >= expected_gpus:
                return nodes
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Ray cluster not ready for {expected_nodes} nodes, {expected_gpus} GPUs: {nodes}")
        time.sleep(2)


def current_revision():
    from core.provenance import source_revision

    return source_revision(REPO, require_clean=bool(os.getenv("SLURM_JOB_ID")))["commit"]


def trainer_command(spec, seed, output, run_id):
    return [
        sys.executable, str(REPO / "run.py"), "--scenario", spec["scenario"],
        "--output-dir", str(output), "--run-id", run_id, "--seed", str(seed),
        "--total-steps", str(spec["steps"]), "--torch-threads", "1", "--no-render",
        *spec["overrides"],
    ]


def trial(config, *, native=False):
    spec, seed, root = config["spec"], config["seed"], Path(config["root"])
    if not native:
        import ray
        from ray import tune

        gpu_ids = ray.get_gpu_ids()
        expected = spec["resources"]["gpu"]
        visible = (os.getenv("CUDA_VISIBLE_DEVICES") or "").split(",") if expected else []
        if len(gpu_ids) != expected or (expected and (len(visible) != expected or not all(visible))):
            raise RuntimeError(f"Expected {expected} allocated GPUs, received {gpu_ids}")
        if software() != spec["software"]:
            raise ValueError("Ray worker software differs from benchmark preflight")

    run_id = f"{spec['experiment_id']}_s{seed}"
    out = root / "trial_runs" / f"s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    with exclusive(out / ".lock", wait_seconds=20) as lease:
        result_path = out / "result.json"
        if result_path.is_file():
            result = json.loads(result_path.read_text())
            if not native:
                tune.report(result)
            return result

        identity = {"spec": digest(spec), "run_id": run_id, "seed": seed}
        identity_path = out / "ray_trial.json"
        if identity_path.is_file() and json.loads(identity_path.read_text()) != identity:
            raise ValueError(f"Trial identity changed at {out}")
        atomic_json(identity_path, identity)
        attempt = Path(tempfile.mkdtemp(prefix=f"{os.getenv('SLURM_JOB_ID', 'local')}_", dir=_attempts(out)))
        latest = out / "latest.pt"
        resumed = latest.is_file()
        recovered = resumed or len(list(attempt.parent.iterdir())) > 1
        command = trainer_command(spec, seed, out, run_id)
        if resumed:
            command += ["--resume", str(latest)]
        env = {**os.environ, "RAY_TUNE_ATTEMPT_PATH": str(attempt),
               "PYTHONUNBUFFERED": "1", "WANDB_DIR": str(out), "MARL_BENCHMARK": "1",
               "HPC_BENCHMARK_SPEC": json.dumps(spec),
               "MARL_SERIAL_CPU": str(int("serial" in spec["modes"]))}
        if not spec["resources"]["gpu"]:
            env["CUDA_VISIBLE_DEVICES"] = ""
        atomic_json(attempt / "attempt.json", {
            "hostname": socket.gethostname(), "seed": seed, "command": command,
            "slurm_job_id": os.getenv("SLURM_JOB_ID"),
            "resources_per_trial": spec["resources"],
            "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
            "cuda_visible_devices": env.get("CUDA_VISIBLE_DEVICES"),
        })
        journal = out / "ray_report_state.json"
        saved = json.loads(journal.read_text()) if resumed and journal.exists() else None
        metrics = Metrics(out, saved, resumed=resumed)
        started = time.monotonic()

        def run(command, logfile, *, report=False):
            with logfile.open("w") as stream:
                process = subprocess.Popen(
                    [sys.executable, str(Path(__file__).resolve()), "--supervise", str(os.getpid()), *command],
                    cwd=REPO, env=env, start_new_session=True, stdout=stream,
                    stderr=subprocess.STDOUT, pass_fds=(lease.fileno(),))
                try:
                    while process.poll() is None:
                        if report and metrics.poll():
                            atomic_json(journal, metrics.values)
                            if not native:
                                tune.report({**metrics.values, "status": "running", "seed": seed})
                        if config["timeout"] and time.monotonic() - started > config["timeout"]:
                            raise TimeoutError(f"Trial exceeded deadline. See {logfile}")
                        time.sleep(config["poll_interval"])
                    if process.returncode:
                        raise RuntimeError(f"Process exited {process.returncode}. See {logfile}")
                finally:
                    stop_group(process)
                    process.wait()

        try:
            # A recovered model may already have completed before the driver saved its result.
            summary_path = out / "run_summary.json"
            if not (out / "final.pt").is_file() or not summary_path.is_file():
                run(command, attempt / "train.log", report=True)
            from agents.common.checkpoints import read_checkpoint

            metrics.poll()
            summary = metrics.summary(out)
            final = read_checkpoint(out / "final.pt")
            latest_payload = read_checkpoint(latest)
            for counters in (summary, final["metadata"]["progress"], latest_payload["training"]["progress"]):
                mismatches = {key: (counters.get(key), expected) for key, expected in spec["expected_work"].items()
                              if counters.get(key) != expected}
                if mismatches:
                    raise ValueError(f"Actual workload counters differ from the benchmark budget: {mismatches}")
            if any(payload["metadata"]["provenance"].get("run_id") != run_id
                   for payload in (final, latest_payload)):
                raise ValueError("Checkpoint identity differs from the benchmark trial")
            training_seconds = time.monotonic() - started
            if spec.get("final_evaluation"):
                report_dir = out / "final_evaluation"
                if not (report_dir / "evaluation_report.json").is_file():
                    run(trainer_command(spec, seed, report_dir, run_id + "_final") + [
                        "--eval", "--eval-protocol", "final", "--checkpoint", str(out)],
                        attempt / "evaluation.log")
            result = {
                "status": "completed", "algorithm": "ppo", "hostname": socket.gethostname(),
                "training_output_dir": str(out), "environment_steps": spec["steps"], "seed": seed,
                "benchmark_contract": spec["contract"], "trainer_wall_seconds": training_seconds,
                "recovered_or_retried": recovered, "error": None,
            }
            atomic_json(result_path, result)
            if not native:
                tune.report({**metrics.values, **result})
            return result
        except BaseException as error:
            atomic_json(attempt / "failure.json", {"status": "failed", "error": str(error)})
            raise


def validate_memory(spec, attempt):
    """Check concurrent trials against available host and collector shared memory."""
    from hpc.validate_cluster import MIB

    layout = spec.get("layout")
    if not layout:
        return
    slot_bytes = 32768
    frame_bytes = 8192
    workers = layout["workers"]
    concurrent = spec["concurrency"]
    # Parent and worker RSS vary by runtime. These configurable floors cover
    # interpreter, Torch and Numba state before slot and rollout storage.
    worker_base = int(os.getenv("HPC_WORKER_MEMORY_MIB", "256")) * MIB
    parent_base = int(os.getenv("HPC_TRAINER_MEMORY_MIB", "1024")) * MIB
    if min(worker_base, parent_base) < 1:
        raise ValueError("Memory planning floors must be positive")
    shared = (workers * layout["envs_per_worker"] * slot_bytes + layout["frames"] * frame_bytes) * 2
    needed = parent_base + (worker_base * workers if layout["process"] else 0) + layout["rollout"] * frame_bytes
    for path in attempt.glob("hardware_*.json"):
        data = json.loads(path.read_text())
        memory = data["memory"]
        reusable = min(trial_slots(spec["resources"], [data["allocation"]]), concurrent)
        free = memory.get("application_bytes", memory["physical_available_bytes"])
        shm = memory["shm_available_bytes"] - memory.get("object_store_bytes", 0)
        if reusable * needed > free or layout["process"] and reusable * shared > shm:
            raise ValueError(f"Insufficient host or shared memory for {reusable} trials on {data['hostname']}: "
                             f"host {free} bytes, shared {shm} bytes, estimated per trial {needed}/{shared} bytes")


def run_allocation(args, spec, root):
    if args.native and (len(spec["seeds"]) != 1 or int(os.getenv("RAY_EXPECTED_NODES", "1")) != 1):
        raise ValueError("Native allocations run one trial on one node")
    root.mkdir(parents=True, exist_ok=True)
    with exclusive(root / ".experiment.lock"), execution_attempt(root, "native" if args.native else "ray_tune") as (record_path, record):
        record["restored"] = args.restore
        manifest = root / "experiment.json"
        from core.provenance import source_revision

        identity = {
            "spec": spec, "native": args.native, "software": software(),
            "revision": source_revision(REPO, require_clean=bool(os.getenv("SLURM_JOB_ID"))),
            "container_digest": os.getenv("MARL_CONTAINER_DIGEST"),
        }
        if manifest.exists():
            if not args.restore:
                raise ValueError(f"Allocation exists. Use --restore with {root}")
            if json.loads(manifest.read_text()) != identity:
                raise ValueError("Recovery requires the original workload, revision, and software")
        elif args.restore:
            raise ValueError(f"Missing allocation manifest at {manifest}")
        else:
            atomic_json(manifest, identity)
        base = {"spec": spec, "root": str(root), "timeout": args.trial_timeout,
                "poll_interval": args.poll_interval}
        resources = spec["resources"]
        if args.native:
            from hpc.validate_cluster import hardware

            report = hardware(slurm=bool(os.getenv("SLURM_JOB_ID")))
            if not (record_path.parent / "hardware_0.json").exists():
                atomic_json(record_path.parent / "hardware_0.json", report)
            validate_capacity(resources, [report["allocation"]])
            validate_memory(spec, record_path.parent)
        else:
            import ray
            from ray import tune

            connect = time.monotonic()
            address = os.getenv("RAY_ADDRESS", "local")
            kwargs = {}
            if address == "local":
                local, _ = visible_resources()
                kwargs = dict(num_cpus=local["cpu"], num_gpus=local["gpu"], include_dashboard=False,
                              object_store_memory=256 * 1024**2)
            ray.init(address=address, logging_level="ERROR", **kwargs)
            nodes = cluster_nodes(ray)
            validate_capacity(resources, nodes)
            if trial_slots(resources, nodes) < spec["concurrency"]:
                raise ValueError("The allocation cannot provide the planned trial concurrency")
            record.update(nodes=nodes, ray_node_count=len(nodes), resources_per_trial=resources, ray_ready_unix=time.time(),
                          driver_connect_seconds=time.monotonic() - connect)
            if address == "local":
                from hpc.validate_cluster import hardware

                atomic_json(record_path.parent / "hardware_0.json", hardware())
            validate_memory(spec, record_path.parent)
            trainable = tune.with_resources(trial, resources=resources)
            path = root / "tune_results" / "independent_trials"
            if args.restore and tune.Tuner.can_restore(str(path)):
                tuner = tune.Tuner.restore(str(path), trainable=trainable,
                                           resume_unfinished=True, resume_errored=True)
            else:
                if args.restore and path.exists():
                    raise ValueError(f"Tune state cannot be restored from {path}")
                tuner = tune.Tuner(trainable, param_space={**base, "seed": tune.grid_search(spec["seeds"])},
                                   tune_config=tune.TuneConfig(max_concurrent_trials=spec["concurrency"]),
                                   run_config=tune.RunConfig(name="independent_trials", storage_path=str(path.parent),
                                                             failure_config=tune.FailureConfig(max_failures=args.max_failures),
                                                             verbose=1))
        started = time.monotonic()
        record["ensemble_started_unix"] = time.time()
        atomic_json(record_path, record)
        try:
            if args.native:
                seed = spec["seeds"][0]
                try:
                    rows = [trial({**base, "seed": seed}, native=True)]
                except Exception as exc:
                    rows = [{"status": "failed", "seed": seed, "error": str(exc)}]
            else:
                rows = []
                for result in tuner.fit():
                    seed = result.config["seed"]
                    path = root / "trial_runs" / f"s{seed}" / "result.json"
                    if result.error or not path.is_file():
                        rows.append({"status": "failed", "seed": seed,
                                     "error": str(result.error or "Missing trial result")})
                    else:
                        rows.append(json.loads(path.read_text()))
            atomic_json(root / "results.json", rows)
            if len(rows) != len(spec["seeds"]) or any(row["status"] != "completed" for row in rows):
                raise RuntimeError(f"One or more trials failed. See {root / 'results.json'}")
        finally:
            record["ensemble_finished_unix"] = time.time()
            record["ensemble_makespan_seconds"] = time.monotonic() - started
            if not args.native:
                ray.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--native", action="store_true", help="Measure the trainer without Ray")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--preflight-report", type=Path)
    parser.add_argument("--cluster-nodes", type=int)
    parser.add_argument("--cpus-per-node", type=int)
    parser.add_argument("--gpus-per-node", type=int)
    parser.add_argument("--restore", action="store_true", default=os.getenv("RESTORE") == "1")
    parser.add_argument("--trial-timeout", type=float, default=0)
    parser.add_argument("--poll-interval", type=float, default=1)
    parser.add_argument("--max-failures", type=int, default=0)
    args = parser.parse_args()
    if (not math.isfinite(args.trial_timeout) or args.trial_timeout < 0 or not math.isfinite(args.poll_interval)
            or args.poll_interval <= 0 or args.max_failures < 0):
        parser.error("Choose a nonnegative finite timeout, positive poll interval, and nonnegative retries")
    spec = read_spec(args.spec)
    spec["contract"], spec["expected_work"] = workload(spec)
    runtime_software = software()
    if spec.get("software") and spec["software"] != runtime_software:
        raise ValueError("Runtime software differs from benchmark preflight")
    spec["software"] = runtime_software
    allocation = args.cluster_nodes, args.cpus_per_node, args.gpus_per_node
    if any(value is not None for value in allocation):
        if None in allocation or args.cluster_nodes < 1 or args.cpus_per_node < 1 or args.gpus_per_node < 0:
            parser.error("Specify valid node, CPU and GPU counts together")
        nodes = [{"cpu": args.cpus_per_node, "gpu": args.gpus_per_node}] * args.cluster_nodes
        if trial_slots(spec["resources"], nodes) < spec["concurrency"]:
            raise ValueError("Requested concurrency exceeds allocation capacity")
    if args.preflight_report:
        atomic_json(args.preflight_report, {"contract": spec["contract"], "expected_work": spec["expected_work"],
                                           **runtime_software})
    if args.preflight_only:
        print(f"Preflight passed for {spec['experiment_id']} ({len(spec['seeds'])} trials)")
    elif args.root is None:
        parser.error("--root is required to run a benchmark")
    else:
        run_allocation(args, spec, args.root.resolve())


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--supervise":
        sys.exit(supervise(int(sys.argv[2]), sys.argv[3:]))
    def stop(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGUSR1, stop)
    main()
