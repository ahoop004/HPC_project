"""Training hooks — called by trainers at step, episode, and update boundaries."""
from __future__ import annotations

import csv
import json
import os
import time
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING, Any, Deque, Dict, List, Optional

import numpy as np

from training.evaluation_config import EVALUATION_STRATEGIES
from loggers.console import ConsoleLogger
from loggers.lap_completion import episode_lap_summary
from loggers.wandb_logger import WandbLogger

if TYPE_CHECKING:
    from env.types import TransitionRecord
    from loggers.csv_logger import CSVLogger
    from training.selection import BackgroundSelectionEvaluator


class TrainingHook:
    """Base class — all methods are no-ops by default."""

    requires_transition_record: Optional[bool] = None
    service_name = None

    def bind_trainer(self, trainer):
        self._trainer = trainer

    def on_episode_start(self, metadata: Dict) -> None:
        """Small reset provenance record, independent of transition capture."""
        pass

    def on_step(self, record: "TransitionRecord") -> None:
        """Called after each agent decision with the full transition record.

        Override to collect transitions for dataset logging, custom metrics,
        or any per-step side-effect.  Default is a no-op.
        """
        pass

    def on_episode_end(
        self,
        episode: int,
        reward: float,
        info: Dict,
        metrics: Dict[str, float],
    ) -> None:
        pass

    def on_update(self, metrics: Dict[str, float]) -> None:
        pass

    def on_training_end(self) -> None:
        pass


def transition_record_hooks(hooks: List[Any]) -> List[Any]:
    """Return hooks that consume full per-agent transition records.

    Explicit ``requires_transition_record`` declarations take priority.  For
    custom hooks without a declaration, an overridden ``on_step`` method is
    treated as requiring the full stable record contract.
    """
    consumers: List[Any] = []
    for hook in hooks:
        explicit = getattr(hook, "requires_transition_record", None)
        if explicit is not None:
            if bool(explicit):
                consumers.append(hook)
            continue
        on_step = getattr(type(hook), "on_step", None)
        if on_step is not None and on_step is not TrainingHook.on_step:
            consumers.append(hook)
    return consumers


class ConsoleHook(TrainingHook):
    """Logs per-episode stats to the console."""
    service_name = "logging"

    def __init__(
        self,
        logger: ConsoleLogger,
        summary_every: int = 25,
        lap_completion: bool = False,
    ) -> None:
        self._log = logger
        self._summary_every = max(1, summary_every)
        self._rewards: Deque[float] = deque(maxlen=summary_every)
        self._outcomes: Deque[str] = deque(maxlen=self._summary_every)
        self._agent_outcomes: Dict[str, Deque[str]] = {}
        self._lap_completion = lap_completion

    def on_episode_end(self, episode: int, reward: float, info: Dict, metrics: Dict) -> None:
        self._rewards.append(reward)
        outcome = info.get("outcome", "?") if isinstance(info, dict) else "?"
        self._outcomes.append(str(outcome))

        agent_outcomes = metrics.get("agent_outcomes") if isinstance(metrics, dict) else None
        if isinstance(agent_outcomes, dict):
            for aid, agent_outcome in agent_outcomes.items():
                self._agent_outcomes.setdefault(aid, deque(maxlen=self._summary_every)).append(
                    str(agent_outcome)
                )
        agent_terminal_reasons = (
            metrics.get("agent_terminal_reasons") if isinstance(metrics, dict) else None
        )

        mean_r = np.mean(self._rewards) if self._rewards else 0.0
        laps, lap_time, outcomes = episode_lap_summary(info, metrics)
        laps_text = "n/a" if laps is None else f"{laps:g}"
        time_text = "n/a" if lap_time is None else f"{lap_time:.2f}s"
        completion_index = metrics.get("episode/completion_index", episode)
        environment_id = metrics.get("environment_id", metrics.get("race_record", {}).get("environment_id"))
        environment_text = f"env={environment_id}  " if environment_id is not None else ""
        self._log.print_info(
            f"ep {completion_index:>6}  {environment_text}reward={reward:+.2f}  mean={mean_r:+.2f}  "
            f"laps={laps_text}  lap_time={time_text}  outcome={outcomes}")

        agent_rewards = metrics.get("agent_rewards") if isinstance(metrics, dict) else None
        if not self._lap_completion and isinstance(agent_rewards, dict) and len(agent_rewards) > 1:
            rewards_str = "  ".join(f"{aid}={r:+.2f}" for aid, r in agent_rewards.items())
            self._log.print_info(f"  agent rewards: {rewards_str}")
            if isinstance(agent_terminal_reasons, dict):
                terminal_str = "  ".join(
                    f"{aid}={reason or 'active'}"
                    for aid, reason in agent_terminal_reasons.items()
                )
                self._log.print_info(f"  terminal reasons: {terminal_str}")
            individual_rewards = metrics.get("agent_individual_rewards")
            if metrics.get("reward_mode") == "team_shared" and isinstance(individual_rewards, dict):
                individual_str = "  ".join(
                    f"{aid}={r:+.2f}" for aid, r in individual_rewards.items()
                )
                self._log.print_info(f"  individual reward signals: {individual_str}")

        if (completion_index + 1) % self._summary_every == 0 and self._outcomes:
            from collections import Counter
            if self._lap_completion and len(self._agent_outcomes) > 1:
                counts = Counter(value for outcomes in self._agent_outcomes.values() for value in outcomes)
                self._log.print_info(f"  learner outcomes (last {len(self._rewards)} episodes): {dict(counts)}")
                return
            counts = Counter(self._outcomes)
            self._log.print_info(f"  outcomes (last {self._summary_every}): {dict(counts)}")
            for aid, outcomes in self._agent_outcomes.items():
                if len(self._agent_outcomes) == 1:
                    break
                agent_counts = Counter(outcomes)
                self._log.print_info(f"    {aid} outcomes: {dict(agent_counts)}")

    def on_update(self, metrics: Dict[str, float]) -> None:
        self._log.print_info(
            f"update {metrics['train/updates']}  "
            f"environment_steps={metrics['train/environment_steps']}  "
            f"physics_steps={metrics['train/physics_steps']}  "
            f"learner_samples={metrics['train/agent_steps']}  "
            f"episodes={metrics['train/completed_episodes']}  "
            f"optimizer_steps={metrics['train/optimizer_steps_total']}")

    def on_training_end(self) -> None:
        trainer = getattr(self, "_trainer", None)
        if trainer is not None:
            progress = trainer.checkpoint_progress()
            self._log.print_info("Training stopped: " + "  ".join(
                f"{key}={value}" for key, value in progress.items() if key != "next_episode"))


class WandbHook(TrainingHook):
    """Log completed episode facts without requesting per-step transitions."""

    requires_transition_record = False
    service_name = "logging"

    def __init__(self, wandb_logger: WandbLogger) -> None:
        self._wandb = wandb_logger
        self._update = 0

    def on_episode_end(self, episode: int, reward: float, info: Dict, metrics: Dict) -> None:
        should_log = getattr(self._wandb, "should_log", lambda group: True)
        if not should_log("train"):
            return
        race = metrics.get("race_record", {})
        learners = {aid: facts for aid, facts in race.get("agents", {}).items()
                    if facts["team"] == "trainable"}
        log = {"episode/reward": reward, "episode/number": episode}
        log.update({f"episode/{key}": value for key, value in metrics.items()
                    if key.startswith(("hierarchical/", "composition/", "duration/", "regularization/"))
                    and isinstance(value, (int, float))})
        if "episode/completion_index" in metrics:
            log["episode/completion_index"] = metrics["episode/completion_index"]
        for key in ("episode_id", "environment_id", "environment_episode"):
            value = metrics.get(key, race.get(key))
            if value is not None:
                log[f"episode/{key}"] = value
        log.update({key.replace("train/", "episode/"): value for key, value in metrics.items() if key in {
            "train/environment_steps", "train/physics_steps", "train/agent_steps",
            "train/completed_episodes", "train/updates", "train/optimizer_steps_total"}})
        for key in ("outcome", "map_bundle"):
            value = info.get(key)
            if value is not None:
                log[f"episode/{key}"] = value
        if race.get("map_id") is not None:
            log["episode/map_bundle"] = race["map_id"]
        laps, lap_time, _ = episode_lap_summary(info, metrics)
        for name, value in (
            ("steps", metrics.get("episode_steps")), ("lap_count", laps),
            ("lap_time_s", lap_time),
            ("net_progress_laps", race.get("mean_net_progress_laps")),
        ):
            if value is not None:
                log[f"episode/{name}"] = value

        agent_rewards = metrics.get("agent_rewards", {})
        agent_outcomes = metrics.get("agent_outcomes", {})
        terminal_reasons = metrics.get("agent_terminal_reasons", {})
        multi = len(learners or agent_rewards or agent_outcomes) > 1
        if multi:
            for aid, value in agent_rewards.items():
                log[f"episode/reward/{aid}"] = value
            if metrics.get("reward_mode") == "team_shared":
                for aid, value in metrics.get("agent_individual_rewards", {}).items():
                    log[f"episode/individual_reward/{aid}"] = value
            for name in ("agent_outcomes", "agent_terminal_reasons", "agent_finish_positions", "agent_lap_counts"):
                for aid, value in metrics.get(name, {}).items():
                    if value is not None:
                        log[f"episode/{name.removeprefix('agent_')}/{aid}"] = value
        outcomes = list(agent_outcomes.values()) or [info.get("outcome")]
        reasons = list(terminal_reasons.values()) or [info.get("terminal_reason")]
        if multi:
            log["episode/team/completion_rate"] = sum(v == "finished" for v in outcomes) / len(outcomes)
            log["episode/team/all_finished"] = float(all(v == "finished" for v in outcomes))
            log["episode/team/failure_rate"] = sum(v in {"collision", "track_boundary"} for v in reasons) / len(reasons)
            log["episode/team/timeout_rate"] = sum(v == "time_limit" for v in reasons) / len(reasons)
            for key in ("first_place", "sweep", "rank_score"):
                if race.get(key) is not None:
                    log[f"episode/team/{key}"] = race[key]
        else:
            log["episode/completed"] = float(outcomes[0] == "finished")
            log["episode/failed"] = float(reasons[0] in {"collision", "track_boundary"}
                                           or outcomes[0] in {"self_crash", "collision", "track_boundary"})
            log["episode/timeout"] = float(reasons[0] == "time_limit" or outcomes[0] == "timeout")
        if should_log("reward_components"):
            totals: Dict[str, float] = {}
            for aid, facts in learners.items():
                for component, value in facts.get("reward_components", {}).items():
                    log[f"episode/reward_component/{component}/{aid}"] = value
                    totals[component] = totals.get(component, 0.) + value
            if multi:
                for component, total in totals.items():
                    log[f"episode/reward_component_mean/{component}"] = total / len(learners)
            for component, value in race.get("team_reward_components", {}).items():
                log[f"episode/team_reward_component/{component}"] = value
        self._wandb.log_metrics(log)

    def on_update(self, metrics: Dict[str, float]) -> None:
        self._update += 1
        self._wandb.log_metrics({"train/updates": self._update, **metrics})

    def on_training_end(self) -> None:
        trainer = getattr(self, "_trainer", None)
        if trainer is not None:
            self._wandb.log_metrics(trainer.counter_metrics())


class CSVHook(TrainingHook):
    """Persist normal training metrics locally, independent of W&B."""
    service_name = "logging"

    def __init__(self, csv_logger: "CSVLogger") -> None:
        self._csv = csv_logger

    def on_episode_end(self, episode: int, reward: float, info: Dict, metrics: Dict) -> None:
        self._csv.log_training_episode(episode, reward, info, metrics)

    def on_update(self, metrics: Dict[str, float]) -> None:
        self._csv.log_update(metrics)

    def on_training_end(self) -> None:
        trainer = getattr(self, "_trainer", None)
        if trainer is not None:
            self._csv.save_summary({**trainer.checkpoint_progress(), **trainer.performance_metrics(),
                                   **({"mpc_profile": trainer.mpc_summary()} if trainer.measure_mpc else {}),
                                   **({"hybrid_profile": trainer.hybrid_summary()} if trainer.measure_hybrid else {})})
        self._csv.close()



class CheckpointHook(TrainingHook):
    """Atomically save latest recovery state and the final budget model."""
    service_name = "checkpoint"

    def __init__(self, agent, output_dir, *, provenance=None, configuration=None,
                 save_every_steps=None, save_every_updates=None):
        from pathlib import Path
        self._agent = agent
        self._dir = Path(output_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._provenance = dict(provenance or {})
        self._configuration = dict(configuration or {})
        for name, value in (("save_every_steps", save_every_steps), ("save_every_updates", save_every_updates)):
            if value is not None and (type(value) is not int or value <= 0):
                raise ValueError(f"{name} must be a positive integer")
        self._save_every_steps, self._save_every_updates = save_every_steps, save_every_updates
        self._environment_steps = self._policy_version = self._latest_update = 0
        self._due = False
        self._trainer = None

    def bind_trainer(self, trainer):
        self._trainer = trainer

    def state_dict(self):
        return {"latest_update": self._latest_update}

    def load_state_dict(self, state):
        self._latest_update = state["latest_update"]

    def on_update(self, metrics):
        previous_steps, previous_updates = self._environment_steps, self._policy_version
        self._environment_steps = int(metrics["train/environment_steps"])
        self._policy_version = int(metrics["train/updates"])
        self._due = ((self._save_every_steps is not None and
                      self._environment_steps // self._save_every_steps > previous_steps // self._save_every_steps)
                     or (self._save_every_updates is not None and
                         self._policy_version // self._save_every_updates > previous_updates // self._save_every_updates))

    def on_checkpoint_boundary(self):
        if self._due:
            self._latest_update = self._policy_version
            self._save(self._dir / "latest.pt", resumable=True)
            self._due = False

    def request_recovery_checkpoint(self):
        self._due = True

    def on_training_end(self):
        if self._trainer is None:
            return
        if self._trainer.checkpoint_ready and self._policy_version > self._latest_update:
            self._latest_update = self._policy_version
            self._save(self._dir / "latest.pt", resumable=True)
        if self._trainer.budget_reached():
            self._save(self._dir / "final.pt")

    def _save(self, path, *, selection=None, resumable=False):
        training = self._trainer.checkpoint_state() if resumable else None
        progress = self._trainer.checkpoint_progress() if self._trainer else {
            "environment_steps": self._environment_steps, "updates": self._policy_version}
        save = self._agent.save_checkpoint
        if self._trainer is not None:
            self._trainer.measure_service("checkpoint", save, path, provenance=self._provenance,
                configuration=self._configuration, progress=progress, selection=selection, training_state=training)
        else:
            save(path, provenance=self._provenance, configuration=self._configuration,
                 progress=progress, selection=selection, training_state=training)


class EvaluationCheckpointHook(CheckpointHook):
    """Select ``best.pt`` using deterministic racing outcomes.

    Completion selection uses earned progress, clean finishes and lap times.
    Outcomes come from simulator facts rather than reward values.
    """

    service_name = "logging"  # Evaluation history/reporting excludes nested evaluation and saving.

    def __init__(
        self,
        agent: Any,
        output_dir: str,
        evaluator: Any,
        evaluate_every: int,
        provenance: Optional[Dict[str, Any]] = None,
        console: Optional[ConsoleLogger] = None,
        wandb_logger: Optional[WandbLogger] = None,
        selection_strategy: str = "completion_progress",
        evaluate_every_steps: Optional[int] = None,
        configuration: Optional[Dict[str, Any]] = None,
        background: Optional[BackgroundSelectionEvaluator] = None,
        recovery_checkpoint: Optional[CheckpointHook] = None,
    ) -> None:
        if selection_strategy not in EVALUATION_STRATEGIES:
            raise ValueError(f"Unknown checkpoint selection strategy: {selection_strategy!r}")
        self._selection_strategy = selection_strategy
        super().__init__(agent, output_dir, provenance=provenance, configuration=configuration)
        self._evaluator = evaluator
        self._evaluate_every = max(1, int(evaluate_every))
        if evaluate_every_steps is not None and (isinstance(evaluate_every_steps, bool)
                or not isinstance(evaluate_every_steps, int) or evaluate_every_steps <= 0):
            raise ValueError("evaluate_every_steps must be a positive integer")
        self._evaluate_every_steps = evaluate_every_steps
        self._next_evaluation_step = evaluate_every_steps
        self._console = console
        self._wandb = wandb_logger
        self._best_score: Optional[tuple[float, ...]] = None
        self._history_path = self._dir / "evaluation_history.jsonl"
        self._evaluation_csv = self._dir / "evaluation_metrics.csv"
        self._evaluation_count = 0
        self.evaluation_seconds = 0.0
        self._policy_version = 0
        self._background = background
        self._recovery_checkpoint = recovery_checkpoint
        self._pending = deque()
        self._active = False
        if console is not None and selection_strategy == "team_completion":
            console.print_info("Checkpoint priority: " + self.selection_priority(selection_strategy))

    def on_checkpoint_boundary(self):
        self._start_evaluation()

    def on_training_end(self):
        self._start_evaluation()
        while self._pending:
            self._collect_evaluation(wait=True)
        if self._background is not None and self._trainer is not None and self._trainer.budget_reached():
            if self._best_score is None or not (self._dir / "best.pt").is_file():
                raise RuntimeError("Training reached its budget without a validation-selected best.pt")

    def state_dict(self):
        return {"best_score": self._best_score, "evaluation_count": self._evaluation_count,
                "evaluation_seconds": self.evaluation_seconds,
                **({"pending_evaluations": list(self._pending)} if self._background is not None else {})}

    def load_state_dict(self, state):
        self._best_score = state["best_score"]
        self._evaluation_count = state["evaluation_count"]
        self.evaluation_seconds = state["evaluation_seconds"]
        if self._background is not None:
            self._pending = deque(state.get("pending_evaluations", ()))
            self._restore_evaluation_outputs()
            self._start_evaluation()
        elif state.get("pending_evaluations"):
            raise ValueError("Resume with asynchronous evaluation enabled to finish pending checkpoints")
        if self._evaluate_every_steps is not None:
            self._next_evaluation_step = (self._environment_steps // self._evaluate_every_steps + 1) * self._evaluate_every_steps

    def _restore_evaluation_outputs(self):
        # The journal commits results before best.pt or CSV can be published.
        records = []
        if self._history_path.is_file():
            with self._history_path.open("r+b") as stream:
                offset = 0
                for line in stream:
                    if not line.endswith(b"\n"):
                        stream.truncate(offset)
                        break
                    offset += len(line)
                    records.append(json.loads(line))
        if records:
            self._evaluation_count = max(self._evaluation_count, records[-1].get("evaluation_index", len(records)))
            self.evaluation_seconds = max(self.evaluation_seconds, records[-1]["evaluation_seconds_total"])
        best = self._dir / "best.pt"
        from agents.common.checkpoints import read_checkpoint

        saved = read_checkpoint(best)["metadata"]["selection"] if best.is_file() else None
        winner = next((row for row in reversed(records) if row["is_best"]), None)
        if winner and winner.get("snapshot_sha256") and (saved is None or
                saved.get("evaluation_index", 0) < winner["evaluation_index"]):
            self._publish_best(winner)
            saved = winner
        if saved:
            self._best_score = self.selection_score(saved, self._selection_strategy)
            self._evaluation_count = max(self._evaluation_count, saved.get("evaluation_index", 0))
            self.evaluation_seconds = max(self.evaluation_seconds, saved["evaluation_seconds_total"])
        finished = {row["policy_version"]: row["snapshot_sha256"] for row in records if row.get("snapshot_sha256")}
        for job in self._pending:
            version = job["policy_version"]
            if version in finished and job["snapshot_sha256"] != finished[version]:
                raise ValueError(f"Evaluation journal disagrees with recovery snapshot for PPO update {version}")
            if version not in finished and not self._background.snapshot(version).is_file():
                raise ValueError(f"Missing recovery snapshot for PPO update {version}")
        self._pending = deque(job for job in self._pending if job["policy_version"] not in finished)
        self._background.prune(job["policy_version"] for job in self._pending)
        if records:
            self._write_evaluation_csv(records, rebuild=True)

    @staticmethod
    def selection_priority(strategy):
        return ("both-finished rate > at-least-one-finished rate > fewer learner collision DNFs > "
                "clean finish time if both-finished=100%, otherwise earned net progress")

    @staticmethod
    def selection_score(summary: Dict[str, Any], strategy: str = "completion_progress") -> tuple[float, ...]:
        if strategy not in EVALUATION_STRATEGIES:
            raise ValueError(f"Unknown checkpoint selection strategy: {strategy!r}")
        if strategy == "team_completion":
            complete = float(summary["team_both_finished_rate"])
            finish = summary.get("mean_clean_finish_time_s")
            if complete == 1.0:
                tie_break = -float(finish) if finish is not None else float("-inf")
            else:
                tie_break = round(float(summary.get("mean_net_progress") or 0.0), 6)
            return (complete,
                    float(summary["team_completion_rate"]),
                    -float(summary["team_collision_rate"]),
                    tie_break)
        if strategy == "lap_time":
            fastest = summary.get("fastest_valid_lap_s")
            error = summary.get("offtrack_error_m_s_per_lap")
            return (float(summary.get("completion_rate", 0.0)),
                    float(summary.get("valid_laps", 0)),
                    -float(fastest) if fastest is not None else float("-inf"),
                    -float(error) if error is not None else float("-inf"))
        completion = float(summary.get("completion_rate", 0.0))
        collision = float(summary.get("collision_rate", 1.0))
        finish_steps = summary.get("mean_finish_steps")
        finish_speed_score = (
            -float(finish_steps) if finish_steps is not None else float("-inf")
        )
        if strategy == "completion_progress":
            net_progress = summary.get("mean_net_progress")
            if net_progress is None or not np.isfinite(net_progress):
                raise ValueError("completion_progress selection requires finite centerline progress deltas in every evaluation episode.")
            if completion == 1.0:
                # Successful episodes end just past the line. Their numerical
                # overshoot must not outrank safety or a faster race time.
                return (completion, 0.0, -collision, finish_speed_score)
            # Ignore sub-millionth-lap numerical jitter when selecting a model.
            return (completion, round(float(net_progress), 6), -collision, finish_speed_score)

    def on_episode_end(self, episode: int, reward: float, info: Dict, metrics: Dict) -> None:
        if self._evaluate_every_steps is not None:
            return
        if (episode + 1) % self._evaluate_every != 0:
            return
        self._evaluate_checkpoint(episode + 1)

    def on_update(self, metrics: Dict[str, float]) -> None:
        self._environment_steps = int(metrics.get("train/environment_steps", self._environment_steps))
        self._policy_version = int(metrics.get("train/updates", self._policy_version + 1))
        self._collect_evaluation()
        due = self._next_evaluation_step is not None and self._environment_steps >= self._next_evaluation_step
        final_fallback = (self._background is not None and not self._evaluation_count and not self._pending
                          and self._trainer is not None and self._trainer.budget_reached())
        if due or final_fallback:
            if self._background is None:
                self._evaluate_checkpoint(None)
            else:
                if len(self._pending) >= 2:
                    if self._console is not None:
                        self._console.print_info("Evaluation queue full. Waiting for the oldest checkpoint result.")
                    self._collect_evaluation(wait=True)
                path = self._background.snapshot(self._policy_version)
                self._save(path)
                from agents.common.checkpoints import checkpoint_sha256

                self._pending.append(dict(environment_steps=self._environment_steps,
                                          policy_version=self._policy_version, snapshot_sha256=checkpoint_sha256(path),
                                          evaluation_queued_unix=time.time(), evaluation_queue_depth=len(self._pending) + 1))
                if self._recovery_checkpoint is not None:
                    self._recovery_checkpoint.request_recovery_checkpoint()
            self._next_evaluation_step = (self._environment_steps // self._evaluate_every_steps + 1) * self._evaluate_every_steps

    def _start_evaluation(self):
        if self._pending and not self._active:
            self._background.start(self._pending[0]["policy_version"])
            self._active = True

    def _collect_evaluation(self, *, wait=False):
        if not self._active:
            return
        job = self._pending[0]
        version = job["policy_version"]
        result = (self._trainer.measure_service("evaluation", self._background.result, version, wait=True)
                  if wait and self._trainer is not None else self._background.result(version, wait=wait))
        if result is None:
            return
        summary, seconds = result
        if summary["snapshot_sha256"] != job["snapshot_sha256"]:
            raise ValueError(f"Evaluation result for PPO update {version} does not match its frozen snapshot")
        summary.update(evaluation_queue_depth=job["evaluation_queue_depth"],
                       evaluation_queue_wait_seconds=max(0., summary["evaluation_started_unix"] - job["evaluation_queued_unix"]),
                       evaluation_lag_steps=self._environment_steps - job["environment_steps"])
        self._record_evaluation(summary, seconds, None, job["environment_steps"], version)
        self._pending.popleft()
        self._active = False
        self._background.prune(item["policy_version"] for item in self._pending)
        self._start_evaluation()

    def _publish_best(self, record):
        from agents.common.checkpoints import read_checkpoint
        from utils.torch_io import atomic_save

        checkpoint = read_checkpoint(self._background.snapshot(record["policy_version"]))
        if (checkpoint.pop("_identity")["sha256"] != record["snapshot_sha256"]
                or checkpoint["metadata"]["progress"]["environment_steps"] != record["environment_steps"]
                or checkpoint["metadata"]["progress"]["updates"] != record["policy_version"]):
            raise ValueError("Best evaluation does not match its policy snapshot")
        checkpoint["metadata"]["selection"] = record
        if self._trainer is not None:
            self._trainer.measure_service("checkpoint", atomic_save, checkpoint, self._dir / "best.pt")
        else:
            atomic_save(checkpoint, self._dir / "best.pt")

    def _write_evaluation_csv(self, records, *, rebuild=False):
        fields = ("run_id", "environment_steps", "policy_version", "snapshot_sha256", "evaluation_index", "is_best",
                  "completion_rate", "timeout_rate", "valid_laps", "fastest_valid_lap_s", "evaluation_seconds",
                  "evaluation_queue_depth", "evaluation_queue_wait_seconds", "evaluation_lag_steps")
        path = self._evaluation_csv.with_suffix(".tmp") if rebuild else self._evaluation_csv
        header = rebuild or not path.exists()
        with path.open("w" if rebuild else "a", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            if header:
                writer.writeheader()
            writer.writerows(records)
        if rebuild:
            path.replace(self._evaluation_csv)

    def _evaluate_checkpoint(self, completed_episodes: Optional[int]) -> None:
        started = time.perf_counter()
        summary = (self._trainer.measure_service("evaluation", self._evaluator.evaluate)
                   if self._trainer is not None else self._evaluator.evaluate())
        self._record_evaluation(summary, time.perf_counter() - started, completed_episodes,
                                self._environment_steps, self._policy_version)

    def _record_evaluation(self, summary, seconds, completed_episodes, environment_steps, policy_version):
        summary = dict(summary, evaluation_seconds=seconds)
        self.evaluation_seconds += seconds
        summary["evaluation_seconds_total"] = self.evaluation_seconds
        self._evaluation_count += 1
        run_id = self._provenance.get("run_id", self._dir.name)
        for index, row in enumerate(summary.get("episode_results", [])):
            row.update(run_id=run_id, environment_id="evaluation",
                       episode_id=f"{run_id}_eval{self._evaluation_count:06d}_ep{index:06d}",
                       policy_version=policy_version,
                       reported_at_environment_steps=self._environment_steps)
        score = self.selection_score(summary, self._selection_strategy)
        is_best = self._best_score is None or score > self._best_score
        record = {
            "training_episode": completed_episodes,
            "run_id": run_id,
            "policy_version": policy_version,
            "environment_steps": environment_steps,
            "selection_strategy": self._selection_strategy,
            "selection_priority": (self.selection_priority(self._selection_strategy)
                                   if self._selection_strategy == "team_completion" else None),
            "selection_score": [
                value if np.isfinite(value) else None for value in score
            ],
            "is_best": is_best,
            **summary,
        }
        if self._trainer is not None:
            record["recorded_unix"] = time.time()
            record["training_attempt"] = os.environ.get("RAY_TUNE_ATTEMPT_PATH")
        if self._background is not None:
            record["evaluation_index"] = self._evaluation_count
        with self._history_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
            if self._background is not None:
                stream.flush()
                os.fsync(stream.fileno())
        if self._background is not None:
            if is_best:
                self._publish_best(record)
            self._write_evaluation_csv([record])

        if self._wandb is not None:
            scalar_metrics = {
                f"eval/{key}": value
                for key, value in summary.items()
                if isinstance(value, (int, float)) and value is not None
            }
            if completed_episodes is not None:
                scalar_metrics["eval/training_episode"] = completed_episodes
            scalar_metrics["eval/environment_steps"] = environment_steps
            self._wandb.log_metrics(scalar_metrics)

        if self._console is not None and self._selection_strategy in {"team_completion", "lap_time"}:
            finish = summary.get("mean_clean_finish_time_s")
            finish_text = "n/a" if finish is None else f"{finish:.2f}s"
            completion_key = "team_both_finished_rate" if self._selection_strategy == "team_completion" else "completion_rate"
            lap_time = summary.get("mean_valid_lap_time_s")
            lap_text = "n/a" if lap_time is None else f"{lap_time:.2f}s"
            self._console.print_info(
                f"checkpoint eval races={summary.get('episodes', 0)} steps={environment_steps} "
                f"{'both_finished' if self._selection_strategy == 'team_completion' else 'completion'}={summary.get(completion_key, 0):.1%} "
                f"failed={summary.get('learner_failure_rate', 0):.1%} "
                f"timeout={summary.get('timeout_rate', 0):.1%} "
                f"lap_time={lap_text} clean_finish={finish_text} "
                f"checkpoint={'saved best' if is_best else 'kept previous'}")
        elif self._console is not None:
            finish = summary.get("mean_clean_finish_time_s")
            finish_text = "n/a" if finish is None else f"{float(finish):.1f}"
            progress_key = "mean_net_progress" if self._selection_strategy == "completion_progress" else "mean_progress"
            self._console.print_info(
                "checkpoint eval  "
                f"episode={completed_episodes}  steps={environment_steps}  "
                f"completion={float(summary.get('completion_rate', 0.0)):.1%}  "
                f"collision={float(summary.get('collision_rate', 0.0)):.1%}  "
                f"timeout={float(summary.get('timeout_rate', 0.0)):.1%}  "
                f"{progress_key}={float(summary.get(progress_key, 0.0)):.3f}  "
                f"clean_finish_s={finish_text}  best={is_best}"
            )

        if is_best:
            self._best_score = score
            if self._background is None:
                self._save(self._dir / "best.pt", selection=record)


class PhysicsEpisodeHook(TrainingHook):
    """Write sampled episode physics through the shared provenance logger."""
    requires_transition_record = True
    service_name = "logging"

    def __init__(self, output_dir, *, transition_records=False) -> None:
        from core.provenance import PhysicsEpisodeLog
        self.requires_transition_record = transition_records
        self._log = PhysicsEpisodeLog(output_dir)
        self.path = self._log.path

    def on_episode_start(self, metadata) -> None:
        self._log.write(metadata['episode_id'], metadata['map_id'], metadata.get('physics'))

    def on_step(self, record) -> None:
        self._log.write(record.episode_id, record.map_id, record.info.get('physics'))
