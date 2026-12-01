#!/usr/bin/env python3
"""Ray orchestration of native PPO/MAPPO subprocesses on a shared filesystem.

Native loggers own metrics and W&B. Tune iterations are polling/report events;
``environment_steps`` is the comparison axis. Recovery uses run.py --resume.
"""

import argparse
import csv
import fcntl
import hashlib
import io
import json
import math
import os
import shlex
import shutil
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
from hierarchical import ENTROPY_COEFFICIENTS, ENTROPY_SETTINGS, REGULARIZATION_COSTS
from ray_tune_sweeps import (read_spec, generate_plan, trial_settings, preflight, ranking,
                             digest, identifier, select_path, sampled_value, uses_model_groups,
                             validate_override_conflicts)
from ray_tune_sources import configuration_digest, verify_source, inspect_model
SCENARIOS = {
    "ppo": "scenarios/ppo_lap_completion_pretrain.yaml",
    "mappo": "scenarios/mappo_2v2_completion_scratch.yaml",
}
DEFAULT_TRIAL_RESOURCES = {"cpu": 6, "gpu": 1}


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


def checkpoint_payload(path, identity):
    # Reuse native schema validation; full model/task/optimizer validation occurs
    # in run.py before any training. Never fall back after a loading failure.
    if str(REPO / "src") not in sys.path:
        sys.path.insert(0, str(REPO / "src"))
    from agents.common.checkpoints import read_checkpoint, RESUME_BOUNDARY
    payload = read_checkpoint(path)
    metadata, state = payload["metadata"], payload["training"]
    if not state or state.get("boundary") != RESUME_BOUNDARY:
        raise ValueError(f"Not a resumable native checkpoint: {path}")
    expected = (identity["algorithm"], identity["run_id"], identity["wandb_id"])
    actual = (metadata["algorithm"], metadata["provenance"].get("run_id"),
              metadata["provenance"].get("wandb_run_id"))
    enabled = identity["settings"]["wandb"]["mode"] != "disabled"
    if actual[:2] != expected[:2] or (enabled and actual[2] != expected[2]):
        raise ValueError(f"Checkpoint belongs to a different trial: {path}")
    if state["budget"]["total_steps"] != identity["settings"]["total_steps"]:
        raise ValueError("Checkpoint training budget differs from the original trial")
    entry = identity["settings"].get("sweep_trial")
    if entry:
        configuration = metadata["configuration"]
        if configuration["experiment"]["seed"] != entry["seed"]:
            raise ValueError("Checkpoint training seed differs from the sweep trial")
        for path, value in entry["parameters"].items():
            if sampled_value(configuration, path, entry) != value:
                raise ValueError(f"Checkpoint hyperparameter differs: {path}")
        if entry.get("config_digest") and configuration_digest(configuration) != entry["config_digest"]:
            raise ValueError("Checkpoint frozen architecture/adaptation configuration differs")
        source = metadata["adaptation"]["source_checkpoint"]
        expected_source = entry.get("source") or entry.get("benchmark_source")
        if expected_source and (not source or source.get("sha256") != expected_source["sha256"]):
            raise ValueError("Checkpoint PPO source identity differs from frozen trial")
    return payload


def copy_checkpoint(source, target):
    # Native saves use atomic rename. Open once to pin that complete generation,
    # then copy bytes, never symlink the mutable latest.pt into a Ray checkpoint.
    with source.open("rb") as old, target.open("wb") as new:
        shutil.copyfileobj(old, new)
        new.flush()
        os.fsync(new.fileno())


def restore_native(checkpoint, out, attempt, identity):
    candidates = []
    if checkpoint is not None:
        with checkpoint.as_directory() as directory:
            directory = Path(directory)
            stored = json.loads((directory / "adapter.json").read_text())
            if stored["identity"] != identity:
                raise ValueError("Ray checkpoint trial identity/configuration mismatch")
            copy_checkpoint(directory / "latest.pt", attempt / "resume.pt")
            payload = checkpoint_payload(attempt / "resume.pt", identity)
            candidates.append((attempt / "resume.pt", payload))
    # Shared latest may be newer than Tune's last durable experiment-state save.
    # Validate it too; a corrupt/incompatible latest must fail visibly.
    if (out / "latest.pt").exists():
        copy_checkpoint(out / "latest.pt", attempt / "native_resume.pt")
        candidates.append((attempt / "native_resume.pt", checkpoint_payload(attempt / "native_resume.pt", identity)))
    if not candidates:
        if (out / "started.json").exists():
            raise RuntimeError(f"Trial already started but has no recovery checkpoint: {out}")
        return None
    # A boundary checkpoint has the same decision count as the preceding PPO
    # checkpoint but commits an additional completed task and evaluation row.
    # On a tie prefer the shared native checkpoint, which is written later.
    def recovery_order(item):
        index, (_, payload) = item
        state = payload["training"]
        task_index = state.get("hooks", {}).get("ContinualHook", {}).get("task_index", 0)
        return state["progress"]["environment_steps"], task_index, index
    return max(enumerate(candidates), key=recovery_order)[1][0]


def verify_native_completion(out, identity):
    from agents.common.checkpoints import read_checkpoint

    summary = json.loads((out / "run_summary.json").read_text())
    latest = checkpoint_payload(out / "latest.pt", identity)
    final = read_checkpoint(out / "final.pt")["metadata"]
    entry = identity["settings"]["sweep_trial"]
    budget = identity["settings"]["total_steps"]
    if identity["settings"].get("sweep", {}).get("continual", False):
        state = latest["training"]["hooks"]["ContinualHook"]
        if state["task_index"] != len(state["task_protocol"]):
            raise ValueError(f"Continual protocol is incomplete: {out}")
    if (summary["environment_steps"] < budget or latest["training"]["progress"]["environment_steps"] < budget
            or final["progress"]["environment_steps"] < budget):
        raise ValueError(f"Actual native budget not reached: {out}")
    if (final["provenance"].get("run_id") != identity["run_id"]
            or configuration_digest(final["configuration"]) != entry["config_digest"]
            or final["adaptation"] != latest["metadata"]["adaptation"]):
        raise ValueError(f"Final checkpoint identity/configuration/source differs: {out}")
    return summary, final


def trainer_command(settings, identity, out):
    entry = settings.get("sweep_trial", {})
    scenario = entry.get("input_path", settings["scenarios"][identity["algorithm"]])
    if entry.get("input_path") and hashlib.sha256(Path(scenario).read_bytes()).hexdigest() != entry["input_sha256"]:
        raise ValueError("Frozen sweep input was modified")
    cmd = [sys.executable, str(REPO / "run.py"), "--scenario", scenario,
           "--output-dir", str(out), "--run-id", identity["run_id"],
           "--total-steps", str(settings["total_steps"]), "--seed", str(settings["seed"]),
           "--torch-threads", "1", "--no-render"]
    smoke = [] if settings.get("sweep") else ["algorithm.params.n_steps=1024", "algorithm.params.frames_per_batch=256",
                                            "algorithm.params.batch_size=128", "algorithm.params.n_epochs=2"]
    device = "cuda" if settings.get("resources_per_trial", {}).get("gpu", 1) else "cpu"
    # Architecture and continual sweeps inherit collector settings from the resolved
    # scenario. Legacy smoke trials keep the historical two-worker fallback.
    architecture_sweep = uses_model_groups(settings.get("sweep"))
    continual = bool(settings.get("sweep", {}).get("continual", False))
    overridden = {value.lstrip("+").split("=", 1)[0] for value in settings["overrides"]}
    collectors = [] if architecture_sweep or continual else [
        f"{path}={value}" for path, value in (("experiment.parallel_envs", 2), ("experiment.envs_per_worker", 1))
        if path not in overridden]
    overrides = [*collectors, "experiment.distributed=false", *smoke,
                 f"checkpoint.every_steps={settings['checkpoint_every_steps']}",
                 f"checkpoint.every_updates={settings['checkpoint_every_updates'] or 'null'}",
                 f"evaluation.enabled={str(settings['evaluation'] and not continual).lower()}",
                 f"execution.params.device={device}", "execution.params.collection_device=cpu", *settings["overrides"]]
    if entry.get("input_path"):
        # Frozen files have no Hydra defaults. Never reapply group selections or
        # rematerialize a different adaptation topology during remote recovery.
        overrides = []
    if settings.get("sweep") and not entry.get("input_path"):
        spec = settings["sweep"]
        strategy = "completion_progress" if identity["algorithm"] == "ppo" else "team_completion"
        evaluation = {"enabled": not continual, "selection_strategy": strategy, **spec["evaluation"]}
        overrides.extend(f"++evaluation.{key}={json.dumps(value)}" for key, value in evaluation.items())
        overrides.append(f"++experiment.name={json.dumps(spec['name'])}")
        if entry.get("benchmark_source"):
            source = json.dumps(entry["benchmark_source"]["checkpoint"])
            overrides.append(f"paths.pretrained_checkpoint={source}")
    wandb = settings["wandb"]
    metadata = {"experiment_id": settings["experiment_id"], "trial_id": identity["trial_id"],
                "algorithm": identity["algorithm"], "scenario": settings["scenarios"][identity["algorithm"]],
                "git_sha": settings["git_sha"]}
    if settings.get("sweep"):
        metadata.update(search_method=settings["sweep"]["search"]["method"], sweep_seed=settings["sweep"]["sweep_seed"],
                        training_seed=settings["seed"], total_steps=settings["total_steps"],
                        configuration_id=entry["configuration_id"], sampled_parameters=entry["parameters"],
                        sample_index=entry["sample_index"], replicate=entry["replicate"])
        if settings["sweep"].get("benchmark"):
            metadata.update(benchmark=settings["sweep"]["benchmark"])
        if entry.get("model") and not entry.get("input_path"):
            metadata.update(**entry["model"], network_preset=entry["network_preset"], adaptation=entry["adaptation"],
                            source_sha256=entry.get("source", {}).get("sha256"),
                            source_checkpoint=entry.get("source", {}).get("checkpoint"),
                            pretraining_seed=entry.get("pretraining_seed"), trial_key=entry["trial_key"], config_digest=entry["config_digest"])
    wb = {"enabled": wandb["mode"] != "disabled", "mode": wandb["mode"],
          "name": identity["run_id"], "id": identity["wandb_id"],
          "group": wandb["group"] or (settings["experiment_id"] + ("-pretraining" if identity["algorithm"] == "ppo" else "-adaptation")
                                     if architecture_sweep else settings["experiment_id"]),
          "job_type": identity["algorithm"], "tune": metadata}
    wb.update({key: wandb[key] for key in ("project", "entity") if wandb[key] is not None})
    if "tags" in wandb:
        wb["tags"] = wandb["tags"]
    overrides.extend(f"++wandb.{key}={json.dumps(value)}" for key, value in wb.items() if key != "tune")
    # Dot-containing parameter paths are values inside a JSON string, so Hydra
    # does not mistake them for nested override keys.
    overrides.extend(f"++wandb.tune.{key}={json.dumps(json.dumps(value) if isinstance(value, (dict, list)) else value)}"
                     for key, value in metadata.items())
    for override in overrides:
        cmd.extend(["--set", override])
    return cmd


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


def trial(config):
    import ray
    from ray import tune
    sys.path.insert(0, str(REPO / "src"))

    settings = trial_settings(config["settings"], config.get("sweep_trial"))
    entry = settings.get("sweep_trial", {})
    if entry.get("source"):
        # Runs on the allocated node, including every recovery attempt. The
        # frozen record, rather than a mutable external manifest, is authoritative.
        verify_source(entry["source"])
        from core.scenario import load_and_expand_scenario
        inspect_model(load_and_expand_scenario(entry["input_path"]), entry["source"])
    label, trial_id = config["algorithm"], tune.get_context().get_trial_id()
    out = Path(settings["root"]) / "trial_runs" / f"{label}_{trial_id}"
    identity = {"algorithm": label, "trial_id": trial_id, "settings": settings,
                "run_id": f"{settings['experiment_id']}_{label}_{trial_id}",
                "wandb_id": hashlib.sha256(f"{settings['root']}:{trial_id}:{label}".encode()).hexdigest()[:24]}
    out.mkdir(parents=True, exist_ok=True)
    with exclusive(out / ".lock", wait_seconds=20) as lease:
        identity_path = out / "ray_trial.json"
        if identity_path.exists():
            if json.loads(identity_path.read_text()) != identity:
                raise ValueError(f"Refusing to reuse unrelated results: {out}")
        elif any(p.name != ".lock" for p in out.iterdir()):
            raise ValueError(f"Unrecognized trial directory: {out}")
        else:
            atomic_json(identity_path, identity)
        allocated = ray.get_gpu_ids()
        expected_gpus = settings.get("resources_per_trial", {}).get("gpu", 1)
        if len(allocated) != expected_gpus or expected_gpus and not os.environ.get("CUDA_VISIBLE_DEVICES"):
            raise RuntimeError(f"Expected {expected_gpus} Ray GPU: {allocated}, CVD={os.getenv('CUDA_VISIBLE_DEVICES')!r}")
        trial_attempts = _attempts(out)
        prior_attempts = any(trial_attempts.iterdir())
        attempt = Path(tempfile.mkdtemp(prefix=f"{os.getenv('SLURM_JOB_ID', 'local')}_", dir=trial_attempts))
        checkpoint = tune.get_checkpoint()
        resume = restore_native(checkpoint, out, attempt, identity)
        input_path = out / "trial_input.yaml"
        command = trainer_command(settings, identity, out)
        if not input_path.exists():
            if resume:
                raise RuntimeError("Missing original trial_input.yaml; refusing to recompose recovery configuration")
            resolved = subprocess.run([*command, "--resolve-config"], cwd=REPO, text=True, capture_output=True)
            if resolved.returncode:
                raise RuntimeError(f"Native configuration resolution failed:\n{resolved.stderr}")
            input_path.write_text(resolved.stdout)
            atomic_json(out / "input_identity.json", {"sha256": hashlib.sha256(input_path.read_bytes()).hexdigest()})
        if hashlib.sha256(input_path.read_bytes()).hexdigest() != json.loads((out / "input_identity.json").read_text())["sha256"]:
            raise ValueError("Original resolved trial configuration was modified")
        # Reuse the frozen native resolved configuration, including all budgets
        # and transfer sources. Only attempt-specific tracking metadata changes.
        command = [sys.executable, str(REPO / "run.py"), "--scenario", str(input_path),
                   "--output-dir", str(out), "--run-id", identity["run_id"]]
        for key, value in {"slurm_job_id": os.getenv("SLURM_JOB_ID"), "hostname": socket.gethostname()}.items():
            command.extend(["--set", f"++wandb.tune.{key}={json.dumps(value)}"])
        if resume:
            command.extend(["--resume", str(resume)])
        metadata = {"hostname": socket.gethostname(), "slurm_job_id": os.getenv("SLURM_JOB_ID"),
                    "slurm_partition": os.getenv("SLURM_JOB_PARTITION"),
                    "slurm_restart_count": os.getenv("SLURM_RESTART_COUNT"),
                    "resources_per_trial": settings.get("resources_per_trial", DEFAULT_TRIAL_RESOURCES),
                    "ray_gpu_ids": [str(x) for x in allocated], "command": command,
                    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}
        atomic_json(attempt / "attempt.json", metadata)
        env = os.environ.copy()
        env["RAY_TUNE_ATTEMPT_PATH"] = str(attempt)
        benchmark = settings.get("sweep", {}).get("benchmark")
        if benchmark:
            env.update(WANDB_DIR=str(out), MARL_BENCHMARK="1",
                       MARL_SERIAL_CPU=str(int("serial" in benchmark["modes"])))
        env.update({"PYTHONUNBUFFERED": "1", "WEIGHT_SYNC_TIMEOUT": "900", "OMP_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1",
                    "NUMEXPR_NUM_THREADS": "1", "PYGLET_HEADLESS": "true", "F110_SUMMARY_EVERY": "10"})
        journal = out / "ray_report_state.json"
        saved = json.loads(journal.read_text()) if journal.exists() else {}
        metrics = Metrics(out, saved, resumed=bool(resume))
        process, checkpoint_stamp = None, None
        if checkpoint is not None and (out / "latest.pt").exists():
            progress = checkpoint_payload(out / "latest.pt", identity)["training"]["progress"]
            if progress["environment_steps"] <= saved.get("checkpoint_environment_steps", -1):
                stat = (out / "latest.pt").stat()
                checkpoint_stamp = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
        base = {"algorithm": label, "hostname": metadata["hostname"], "training_output_dir": str(out)}
        if settings.get("sweep_trial"):
            entry = settings["sweep_trial"]
            base.update(seed=entry["seed"], hyperparameters=entry["parameters"], configuration_id=entry["configuration_id"],
                        sample_index=entry["sample_index"], replicate=entry["replicate"],
                        total_steps=settings["total_steps"], schedule=entry["schedule"], ray_trial_id=trial_id)
            base.update({key: entry.get(key) for key in ("network_preset", "adaptation", "pretraining_seed", "source", "model", "trial_key", "config_digest")})

        def report(completed=False):
            nonlocal checkpoint_stamp
            changed = metrics.poll()
            latest = out / "latest.pt"
            stamp = None
            try:
                stat = latest.stat()
                stamp = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
            except FileNotFoundError:
                pass
            if completed:
                metrics.summary(out)
                if settings.get("sweep", {}).get("benchmark"):
                    summary, _ = verify_native_completion(out, identity)
                    if summary["environment_steps"] != settings["total_steps"]:
                        raise ValueError("Benchmark exceeded the requested decision budget")
                    for key in ("physics_steps", "agent_steps", "optimizer_steps", "perf/elapsed_seconds"):
                        if not math.isfinite(summary[key]) or summary[key] <= 0:
                            raise ValueError(f"Invalid benchmark metric: {key}={summary[key]}")
            if stamp is not None and stamp != checkpoint_stamp:
                with tempfile.TemporaryDirectory(prefix=".ray-checkpoint-", dir=out) as directory:
                    directory = Path(directory)
                    copy_checkpoint(latest, directory / "latest.pt")
                    payload = checkpoint_payload(directory / "latest.pt", identity)
                    metrics.progress(payload["training"]["progress"])
                    metrics.values["checkpoint_environment_steps"] = payload["training"]["progress"]["environment_steps"]
                    atomic_json(directory / "adapter.json", {"identity": identity})
                    # Include frozen config for auditing; persistent native outputs
                    # remain required when restoring this shared-filesystem experiment.
                    shutil.copyfile(input_path, directory / "trial_input.yaml")
                    send(directory, completed)
                    checkpoint_stamp = stamp
            elif changed or completed:
                send(None, completed)

        def send(directory, completed):
            values = {**metrics.values, **base, "status": "completed" if completed else "running"}
            # Write ahead: replay may skip an in-flight report, but never emits a
            # lower decision/update clock after a worker or driver failure.
            atomic_json(journal, metrics.values)
            tune.report(values, checkpoint=tune.Checkpoint.from_directory(str(directory)) if directory else None)

        base["recovered_or_retried"] = bool(resume or prior_attempts)
        # A native run can finish before Tune durably records its terminal state.
        if resume and entry and all((out / name).is_file() for name in ("run_summary.json", "final.pt", "latest.pt")):
            verify_native_completion(out, identity)
            report(completed=True)
            return

        started = time.monotonic()
        timeout = float(os.getenv("RAY_TUNE_TRIAL_TIMEOUT", settings["trial_timeout"]))
        if not math.isfinite(timeout) or timeout < 0:
            raise ValueError("Trial timeout must be finite and >=0 (0 disables it)")
        try:
            atomic_json(out / "started.json", metadata)
            with (attempt / "train.log").open("w") as logfile:
                process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--supervise",
                                            str(os.getpid()), *command], cwd=REPO, env=env,
                                           stdout=logfile, stderr=subprocess.STDOUT, start_new_session=True,
                                           # Keep the output lease until orphan cleanup finishes.
                                           pass_fds=(lease.fileno(),))
                while process.poll() is None:
                    report()
                    if timeout and time.monotonic() - started > timeout:
                        raise TimeoutError(f"{label} exceeded {timeout}s; inspect {attempt / 'train.log'}")
                    time.sleep(settings["poll_interval"])
                if process.returncode != 0:
                    report()
                    raise RuntimeError(f"{label} trainer exited {process.returncode}; inspect {attempt / 'train.log'}")
                summary = json.loads((out / "run_summary.json").read_text())
                if settings.get("sweep", {}).get("continual", False):
                    latest = checkpoint_payload(out / "latest.pt", identity)
                    state = latest["training"]["hooks"]["ContinualHook"]
                    if state["task_index"] != len(state["task_protocol"]):
                        report()
                        raise RuntimeError(f"{label}: continual run stopped at task {state['task_index']}; "
                                           "restore the experiment to continue from latest.pt")
                if summary["environment_steps"] < settings["total_steps"] or not (out / "final.pt").is_file():
                    report()
                    raise RuntimeError(f"{label}: original training budget not reached; inspect {attempt / 'train.log'}")
                if not (out / "latest.pt").is_file():
                    raise RuntimeError(f"{label}: no native recovery checkpoint")
                base["trainer_wall_seconds"] = time.monotonic() - started
                report(completed=True)
        finally:
            if process is not None:
                stop_group(process)
                process.wait()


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
    from ray._private.utils import get_num_cpus

    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    cpus = int(get_num_cpus(override_docker_cpu_warning=True))
    if affinity is not None:
        cpus = min(cpus, len(affinity))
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


def training_seed_list(value):
    try:
        seeds = [int(part) for part in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Use comma-separated integer training seeds") from exc
    if len(set(seeds)) != len(seeds) or any(not 0 <= seed < 2**32 for seed in seeds):
        raise argparse.ArgumentTypeError("Training seeds must be distinct and in the NumPy seed range")
    return seeds


def apply_hierarchical_regularization(spec, **settings):
    enabled = {}
    for key in (*REGULARIZATION_COSTS, *ENTROPY_SETTINGS):
        value = settings.get(key)
        if value is None:
            continue
        flag = "--" + key.replace("_", "-")
        if spec is None:
            raise ValueError(f"{flag} requires --sweep-spec")
        if key == "normalize_layer_entropy":
            if value:
                enabled[key] = "true"
            continue
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{flag} must be finite and nonnegative")
        if value or key in ENTROPY_COEFFICIENTS:
            enabled[key] = repr(value or 0.)
    if not enabled:
        return
    spec["fixed_overrides"].extend(f"++hierarchical.regularization.{key}={value}" for key, value in enabled.items())
    validate_override_conflicts(spec)
    suffix = "".join(f"-{key.replace('_', '-')}-{value.replace('.', 'p').replace('+', '')}"
                     for key, value in enabled.items())
    spec["experiment_id"] += suffix
    spec["name"] += " (" + ", ".join(f"{key.replace('_', ' ')} {value}" for key, value in enabled.items()) + ")"
    wandb = spec["wandb"]
    wandb["group"] = wandb["group"] + suffix if "group" in wandb else spec["experiment_id"]
    wandb.setdefault("tags", []).extend(f"{key.replace('_', '-')}={value}" for key, value in enabled.items())


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slurm-environment", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--experiment-id", default=os.getenv("EXPERIMENT_ID"))
    parser.add_argument("--sweep-spec", default=os.getenv("SWEEP_SPEC"), help="YAML sweep specification; paths relative to the repository")
    composition = parser.add_mutually_exclusive_group()
    composition.add_argument("--action-mixture", action="store_true",
                             help="Run the matched H3 action-space version of an H2 composition sweep")
    composition.add_argument("--layerwise", action="store_true",
                             help="Run the matched H4 layer-wise version of an H2 composition sweep")
    parser.add_argument("--adaptive-duration", action="store_true",
                        help="Add learned durations to a matched composition or categorical sweep")
    parser.add_argument("--decision-cost", type=float,
                        help="Cost per high-level decision in a matched hierarchical sweep (default 0)")
    parser.add_argument("--temporal-cost", type=float, help="Cost weight for changes in executed coefficients (default 0)")
    parser.add_argument("--sparsity-cost", type=float, help="Cost weight for per-LL coefficient sparsity (default 0)")
    parser.add_argument("--magnitude-cost", type=float, help="Cost weight for per-LL squared residual coefficients (default 0)")
    parser.add_argument("--routing-entropy-coef", type=float, help="Routing entropy weight (default inherits ent_coef)")
    parser.add_argument("--duration-entropy-coef", type=float, help="Learned duration entropy weight (default inherits ent_coef)")
    parser.add_argument("--normalize-layer-entropy", action="store_true", default=None,
                        help="Average routing policy entropy over the adapted layers for the PPO bonus")
    parser.add_argument("--preflight-report", type=Path, help="Write benchmark configuration and software identity")
    parser.add_argument("--preflight-only", action="store_true", help="Validate a sweep in temporary storage without Ray cluster startup or training")
    parser.add_argument("--cluster-nodes", type=int, help="Allocation nodes for preflight resource checks")
    parser.add_argument("--cpus-per-node", type=int, help="Allocation CPUs per node for preflight resource checks")
    parser.add_argument("--gpus-per-node", type=int, help="Allocation GPUs per node for preflight resource checks")
    parser.add_argument("--root", default=os.getenv("RAY_TUNE_JOB_ROOT"), help="Persistent shared experiment root")
    parser.add_argument("--restore", action="store_true", default=os.getenv("RESTORE", "0") == "1")
    parser.add_argument("--mode", choices=("ppo", "mappo", "both"), default=os.getenv("TRIAL_MODE", "ppo"))
    parser.add_argument("--total-steps", type=int, default=int(os.getenv("RAY_TUNE_TOTAL_STEPS", "4096")))
    parser.add_argument("--checkpoint-every-steps", type=int, default=int(os.getenv("RAY_TUNE_CHECKPOINT_STEPS", "2048")))
    parser.add_argument("--checkpoint-every-updates", type=int, default=None)
    parser.add_argument("--trial-timeout", type=float, default=float(os.getenv("RAY_TUNE_TRIAL_TIMEOUT", "1200")), help="Seconds per attempt; 0 disables")
    parser.add_argument("--poll-interval", type=float, default=3)
    parser.add_argument("--max-failures", type=int, default=0, help="Tune automatic retries per trial")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--training-seeds", type=training_seed_list, metavar="SEED,SEED,...",
                        help="Replicate a sweep with a separate experiment identity")
    parser.add_argument("--wandb-mode", choices=("disabled", "online", "offline"), default=os.getenv("RAY_TUNE_WANDB_MODE", "disabled"))
    for key in ("project", "entity", "group"):
        parser.add_argument(f"--wandb-{key}", default=os.getenv(f"RAY_TUNE_WANDB_{key.upper()}"))
    parser.add_argument("--evaluation", action="store_true", default=os.getenv("RAY_TUNE_EVALUATION", "0") == "1")
    parser.add_argument("--set", dest="overrides", action="append", default=[], help="Native Hydra override (repeatable)")
    for label, path in SCENARIOS.items():
        parser.add_argument(f"--{label}-scenario", default=path)
    return parser.parse_args()


def current_revision():
    from core.provenance import source_revision

    return source_revision(REPO, require_clean=True)["commit"]


def validate_restoration(settings, spec, experiment_id, root):
    if settings["git_sha"] != current_revision():
        raise ValueError("Git revision differs from the saved experiment; restore with the original source revision")
    if settings["experiment_id"] != experiment_id or settings["root"] != str(root):
        raise ValueError("Restore identity/path differs from the saved experiment")
    if spec is not None and settings.get("sweep") != spec:
        raise ValueError("Sweep specification differs from the saved experiment; sampled configurations cannot change")
    if "manifest_digest" in settings and settings["manifest_digest"] != digest({k: v for k, v in settings.items() if k != "manifest_digest"}):
        raise ValueError("Saved experiment configuration/plan was modified")
    if settings.get("source_manifest_sha256"):
        path = Path(settings["sweep"]["source_manifest"])
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != settings["source_manifest_sha256"]:
            raise ValueError("Source manifest changed from the frozen experiment")
    for entry in settings.get("trial_plan", []):
        if hashlib.sha256(Path(entry["input_path"]).read_bytes()).hexdigest() != entry["input_sha256"]:
            raise ValueError("Frozen sweep configuration was modified")
        if entry.get("source"):
            verify_source(entry["source"])
        if entry.get("benchmark_source"):
            from launch_experiment import sha256

            source = entry["benchmark_source"]
            if sha256(Path(source["checkpoint"])) != source["sha256"]:
                raise ValueError("Benchmark source checkpoint differs from the frozen experiment")


def prepare_settings(args, spec, root, tune, git_sha):
    settings = {"experiment_id": args.experiment_id, "root": str(root), "mode": args.mode,
                "total_steps": args.total_steps, "seed": args.seed,
                "checkpoint_every_steps": args.checkpoint_every_steps,
                "checkpoint_every_updates": args.checkpoint_every_updates,
                "trial_timeout": args.trial_timeout, "poll_interval": args.poll_interval,
                "evaluation": args.evaluation, "overrides": args.overrides,
                "scenarios": {label: str((REPO / getattr(args, f"{label}_scenario")).resolve()) for label in SCENARIOS},
                "wandb": {key: getattr(args, f"wandb_{key}") for key in ("mode", "project", "entity", "group")},
                "git_sha": git_sha}
    if spec:
        settings.update(sweep=spec, mode=spec["algorithm"], total_steps=spec["total_steps"],
                        evaluation=spec["evaluation"].get("enabled", True), overrides=spec["fixed_overrides"],
                        resources_per_trial=spec["resources_per_trial"], max_concurrent_trials=spec["max_concurrent_trials"])
        settings["scenarios"][spec["algorithm"]] = spec["scenario"]
        settings["wandb"].update({"mode": "online", **spec["wandb"]})
        if getattr(args, "training_seeds", None) is not None:
            settings["training_seeds_override"] = True
        sys.path.insert(0, str(REPO / "src"))
        settings["trial_plan"] = generate_plan(spec, tune)
        preflight(settings, trainer_command, REPO)
        if spec.get("benchmark"):
            expected = os.getenv("MARL_EXPECTED_BENCHMARK_CONTRACT")
            contracts = sorted({e["benchmark_contract"] for e in settings["trial_plan"]})
            if expected and ",".join(contracts) != expected:
                raise ValueError("Effective benchmark workload differs from matrix preflight")
            expected_software = os.getenv("MARL_EXPECTED_BENCHMARK_SOFTWARE")
            if expected_software and benchmark_software() != json.loads(expected_software):
                raise ValueError("Allocated software differs from matrix preflight")
    return settings


def benchmark_software():
    from importlib.metadata import version
    import platform
    import torch

    return {"cuda_build": torch.version.cuda, "versions": {"python": platform.python_version(),
        **{name: version(name) for name in ("torch", "torchrl", "tensordict", "numpy", "numba", "ray",
                                           "pandas", "scipy", "wandb", "llvmlite", "pillow", "hydra-core")}}}


def main():
    args = arguments()
    spec = read_spec(args.sweep_spec, REPO) if args.sweep_spec else None
    if args.action_mixture or args.layerwise or args.adaptive_duration:
        prefix = "hierarchical-composition-"
        h2_id = spec["experiment_id"] if spec else ""
        arm = h2_id.removeprefix(prefix) if h2_id.startswith(prefix) else None
        categorical = {"hierarchical-continual-b": "k5", "hierarchical-categorical-k20": "k20"}.get(h2_id)
        if arm not in tuple("abcdefgh") and not (categorical and args.adaptive_duration
                                                  and not (args.action_mixture or args.layerwise)):
            if args.adaptive_duration:
                raise ValueError("--adaptive-duration requires a matched composition or categorical sweep")
            flag = "--layerwise" if args.layerwise else "--action-mixture"
            raise ValueError(f"{flag} requires an H2 composition sweep (A–H)")
        overrides = spec["fixed_overrides"]
        architecture = ("categorical" if categorical else "layerwise" if args.layerwise else
                        "action-mixture" if args.action_mixture else None)
        if args.layerwise:
            family, group, override = "H4", "hierarchical-layerwise", "++hierarchical.composition.granularity=layerwise"
            overrides.append(override)
        elif args.action_mixture:
            family, group, override = "H3", "hierarchical-action-mixture", "hierarchical.composition.backend=action_mixture"
            overrides.append(override)
        if args.adaptive_duration:
            family, group = "H5", "hierarchical-adaptive-duration"
            if architecture:
                group += f"-{architecture}"
            overrides.append("++hierarchical.duration_mode=learned")
        arm = categorical or arm
        spec["experiment_id"] = f"{group}-{arm}"
        tag = f"{family}-{arm.upper()}"
        subject = "categorical" if categorical else "composition"
        spec["name"] = f"Hierarchical {subject} {tag}"
        if args.adaptive_duration and architecture in ("layerwise", "action-mixture"):
            spec["name"] += f" {architecture}"
        validate_override_conflicts(spec)
        tags = [tag for tag in spec["wandb"].get("tags", []) if tag != f"H2-{arm.upper()}"]
        if args.adaptive_duration:
            schedule = categorical.upper() if categorical else "K5" if arm in "aceg" else "K20"
            tags = [tag for tag in tags if tag not in ("K5", "K20")] + [f"{schedule}-collection", "learned-duration"]
        spec["wandb"].update(group=group, tags=[*tags, tag])
    apply_hierarchical_regularization(spec, **{
        key: getattr(args, key) for key in (*REGULARIZATION_COSTS, *ENTROPY_SETTINGS)})
    default_id = spec["experiment_id"] if spec else f"slurm_{os.getenv('SLURM_JOB_ID', 'local')}"
    if getattr(args, "training_seeds", None) is not None:
        if spec is None:
            raise ValueError("--training-seeds requires --sweep-spec")
        spec["seeds"] = args.training_seeds
        default_id += "-seeds-" + "-".join(map(str, args.training_seeds))
    args.experiment_id = args.experiment_id or default_id
    identifier(args.experiment_id)
    root = Path(args.root or REPO / "outputs" / f"ray_tune_{args.experiment_id}").expanduser().resolve()
    if args.slurm_environment:
        for key, value in {"SWEEP_SPEC": args.sweep_spec or "", "EXPERIMENT_ID": args.experiment_id,
                           "RAY_TUNE_JOB_ROOT": str(root), "RESTORE": str(int(args.restore)),
                           "PREFLIGHT_ONLY": str(int(args.preflight_only))}.items():
            print(f"export {key}={shlex.quote(value)}")
        return
    if spec and args.overrides:
        raise ValueError("Use fixed_overrides inside the sweep specification, rather than --set")
    controlled = {"--mode", "--total-steps", "--seed", "--evaluation", "--ppo-scenario", "--mappo-scenario",
                  "--wandb-mode", "--wandb-project", "--wandb-entity", "--wandb-group", "--set"}
    conflicting_flags = controlled & {value.split("=", 1)[0] for value in sys.argv[1:]}
    if spec and conflicting_flags:
        raise ValueError(f"Configure these options in the sweep specification: {sorted(conflicting_flags)}")
    if (args.total_steps <= 0 or args.checkpoint_every_steps <= 0 or args.max_failures < 0
            or args.checkpoint_every_updates is not None and args.checkpoint_every_updates <= 0
            or not math.isfinite(args.poll_interval) or args.poll_interval <= 0
            or not math.isfinite(args.trial_timeout) or args.trial_timeout < 0):
        raise ValueError("Budgets/intervals must be positive; timeout and max-failures must be >=0")
    import ray
    from ray import tune

    if args.preflight_only:
        if spec is None or args.restore:
            raise ValueError("--preflight-only requires --sweep-spec and cannot restore an experiment")
        allocation = (args.cluster_nodes, args.cpus_per_node, args.gpus_per_node)
        if any(value is not None for value in allocation):
            if (None in allocation or args.cluster_nodes < 1 or args.cpus_per_node < 1 or args.gpus_per_node < 0):
                raise ValueError("Supply --cluster-nodes and --cpus-per-node >= 1 and --gpus-per-node >= 0 together")
            validate_capacity(spec["resources_per_trial"], [{"cpu": args.cpus_per_node, "gpu": args.gpus_per_node}])
        with tempfile.TemporaryDirectory(prefix="ray-tune-preflight-") as directory:
            checked = prepare_settings(args, spec, Path(directory), tune, "preflight-only")
            if args.preflight_report:
                contracts = sorted({e["benchmark_contract"] for e in checked["trial_plan"]})
                comparison_contracts = sorted({e["benchmark_comparison_contract"] for e in checked["trial_plan"]})
                atomic_json(args.preflight_report, {"contracts": contracts, "comparison_contracts": comparison_contracts,
                                                    **benchmark_software()})
            print(f"PREFLIGHT PASSED: {args.experiment_id}; {len(checked['trial_plan'])} trials; "
                  f"resources/trial={spec['resources_per_trial']}; frozen configurations reconstructed", flush=True)
        return

    root.mkdir(parents=True, exist_ok=True)
    with exclusive(root / ".experiment.lock"), execution_attempt(root, "ray_tune") as (allocation_path, allocation):
        manifest = root / "experiment.json"
        experiment_path = root / "tune_results" / "independent_trials"
        restore_tuner = False
        if args.restore:
            settings = json.loads(manifest.read_text())
            if settings.get("sweep") and conflicting_flags:
                raise ValueError("Restored sweep configuration cannot be overridden")
            validate_restoration(settings, spec, args.experiment_id, root)
            restore_tuner = tune.Tuner.can_restore(str(experiment_path))
            # A saved plan can precede Tune initialization. With existing Tune or
            # trial artifacts, only Ray's original trial identities are acceptable.
            if not restore_tuner and any(path.exists() for path in
                                         (experiment_path, root / "trial_runs", root / "results.json")):
                raise RuntimeError(f"No restorable Tune experiment at {experiment_path}")
            resources = settings.get("resources_per_trial", DEFAULT_TRIAL_RESOURCES)
        else:
            if manifest.exists() or experiment_path.exists() or (root / "trial_runs").exists():
                raise FileExistsError(f"Experiment already exists; use --restore: {root}")
            revision = current_revision()
            resources = spec["resources_per_trial"] if spec else DEFAULT_TRIAL_RESOURCES
        startup_started = time.monotonic()
        address = os.getenv("RAY_ADDRESS")
        if address and address != "local":
            ray.init(address=address, logging_level="ERROR")
        else:
            local, _ = visible_resources()
            allocation.update(nodes=[{"host": socket.gethostname(), **local}], ray_node_count=0)
            validate_capacity(resources, [local])
            os.environ.setdefault("RAY_DISABLE_USAGE_STATS", "1")
            ray.init(address="local", num_cpus=local["cpu"], num_gpus=local["gpu"],
                     include_dashboard=False, logging_level="ERROR")
        try:
            nodes = cluster_nodes(ray)
            allocation.update(nodes=nodes, ray_node_count=len(nodes), resources_per_trial=resources,
                              driver_connect_seconds=time.monotonic() - startup_started)
            validate_capacity(resources, nodes)
            print(f"Ray allocation: {nodes}; resources/trial={resources}", flush=True)
            if not args.restore:
                settings = prepare_settings(args, spec, root, tune, revision)
                settings["manifest_digest"] = digest(settings)
                atomic_json(manifest, settings)
            algorithms = ["ppo", "mappo"] if settings["mode"] == "both" else [settings["mode"]]
            expected_trials = len(settings["trial_plan"]) if "trial_plan" in settings else len(algorithms)
            concurrency = settings.get("max_concurrent_trials", len(algorithms))
            allocation.update(sweep_concurrency_limit=concurrency,
                              allocation_trial_capacity=min(expected_trials, concurrency, trial_slots(resources, nodes)))
            atomic_json(allocation_path, allocation)
            trainable = tune.with_resources(trial, resources=resources)
            if restore_tuner:
                tuner = tune.Tuner.restore(str(experiment_path), trainable=trainable,
                                           resume_unfinished=True, resume_errored=True, restart_errored=False)
            else:
                space = {"algorithm": tune.grid_search(algorithms), "settings": settings}
                if "trial_plan" in settings:
                    space = {"algorithm": settings["mode"], "settings": settings,
                             "sweep_trial": tune.grid_search(settings["trial_plan"])}
                tuner = tune.Tuner(trainable, param_space=space,
                                   tune_config=tune.TuneConfig(max_concurrent_trials=concurrency),
                                   run_config=tune.RunConfig(name="independent_trials", storage_path=str(root / "tune_results"),
                                                            progress_reporter=tune.CLIReporter(
                                                                metric_columns=list(COUNTERS), parameter_columns=["algorithm"]),
                                                            failure_config=tune.FailureConfig(max_failures=args.max_failures),
                                                            checkpoint_config=tune.CheckpointConfig(num_to_keep=2), verbose=1))
            results = []
            if os.getenv("PIPELINE_ROOT"):
                previous_signal = signal.signal(signal.SIGUSR1, lambda *_: os.kill(os.getpid(), signal.SIGINT))
            else:
                previous_signal = None
            ensemble_started = time.monotonic()
            allocation["ensemble_started_unix"] = time.time()
            atomic_json(allocation_path, allocation)
            try:
                fitted = tuner.fit()
            finally:
                allocation["ensemble_makespan_seconds"] = time.monotonic() - ensemble_started
                allocation["ensemble_finished_unix"] = time.time()
                if previous_signal is not None:
                    signal.signal(signal.SIGUSR1, previous_signal)
            for result in fitted:
                metrics = result.metrics or {}
                row = {key: metrics.get(key) for key in ("algorithm", "hostname", "status", "environment_steps", "training_output_dir",
                           "recovered_or_retried", "trainer_wall_seconds")}
                row.update(tune_result_path=str(result.path), error=str(result.error) if result.error else None)
                if "trial_plan" in settings:
                    entry = (getattr(result, "config", {}) or {}).get("sweep_trial", {})
                    row.update({key: metrics.get(key, entry.get(key)) for key in
                                ("seed", "configuration_id", "sample_index", "replicate", "schedule", "network_preset", "adaptation",
                                 "pretraining_seed", "source", "model", "trial_key", "config_digest", "benchmark_contract")})
                    row.update(algorithm=settings["mode"], hyperparameters=entry.get("parameters", metrics.get("hyperparameters")),
                               total_steps=settings["total_steps"], last_attempt_training_seconds=metrics.get("perf/elapsed_seconds"))
                results.append(row)
            atomic_json(root / "results.json", results)
            if ("trial_plan" in settings and not settings["sweep"].get("continual", False)
                    and settings["evaluation"]):
                sys.path.insert(0, str(REPO / "src"))
                atomic_json(root / "ranked_summary.json", {"experiment_id": settings["experiment_id"],
                                                          "evaluation_protocol": settings["evaluation_protocol"], **ranking(results)})
            print(json.dumps(results, indent=2), flush=True)
            if len(results) != expected_trials or any(r["error"] or r["status"] != "completed" for r in results):
                raise RuntimeError("One or more Ray Tune trials failed")
        finally:
            ray.shutdown()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--supervise":
        sys.exit(supervise(int(sys.argv[2]), sys.argv[3:]))
    if sys.argv[1:] == ["--slurm-node-resources"]:
        resources, affinity = visible_resources(slurm=True)
        print(resources["cpu"], resources["gpu"], ",".join(map(str, affinity or [])),
              os.getenv("SLURM_STEP_GPUS", ""), os.getenv("CUDA_VISIBLE_DEVICES", ""), sep="\t")
        sys.exit(0)
    main()
