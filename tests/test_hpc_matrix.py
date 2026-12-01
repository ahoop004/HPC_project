"""Small checks for ensemble accounting and scheduler resource limits."""
import json
from pathlib import Path
import sys

import pytest

HPC = Path(__file__).resolve().parents[1] / "scripts/hpc"
sys.path.insert(0, str(HPC))

from submit_ppo_matrix import arguments, profiles
from summarize_ppo_matrix import scaling, statistics_by_profile
from validate_cluster import memory_layout, MIB


def test_default_node_matrix_has_fixed_strong_and_nested_weak_workloads(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["matrix", "--suite", "core", "--mode", "strong", "--mode", "weak",
                                    "--runtime", "native"])
    args = arguments()
    matrix = list(profiles(args, json.loads(args.config.read_text())))
    strong = [row for row in matrix if "strong" in row["modes"]]
    weak = sorted((row for row in matrix if "weak" in row["modes"]), key=lambda row: row["nodes"])
    assert len(matrix) == 5
    assert [row["nodes"] for row in strong] == [1, 2, 4]
    assert [row["concurrency"] for row in strong] == [1, 2, 4]
    assert all(row["steps"] == 262144 and row["seeds"] == list(range(42, 46)) for row in strong)
    assert [row["seeds"] for row in weak] == [list(range(42, 42 + row["nodes"])) for row in weak]
    assert strong[-1] is weak[-1]


def test_memory_uses_tightest_limit_and_leaves_shm_for_collectors():
    settings = dict(physical=128 * 1024 * MIB, available=64 * 1024 * MIB, shm=2048 * MIB,
                    cpus=24, slurm=True, environment={"SLURM_MEM_PER_NODE": "16384"},
                    cgroup_limit=12000 * MIB, cgroup_free=11000 * MIB)
    layout = memory_layout(**settings)
    assert layout["allocated_bytes"] == 12000 * MIB
    assert layout["object_store_bytes"] < settings["shm"] // 2
    assert sum(layout[key] for key in ("application_bytes", "object_store_bytes", "system_reserve_bytes")) == 11000 * MIB
    with pytest.raises(ValueError, match="Insufficient Ray memory"):
        memory_layout(**{**settings, "shm": 64 * MIB})


def test_scaling_counts_allocations_and_excludes_mismatched_work():
    common = dict(status="valid", cpus_per_node="24", gpus_per_node="1", workers="16", envs_per_worker="8",
                  cpus_per_trial="20", steps_per_trial="100", repetition="1", hardware="CPU", gpu_models="GPU",
                  runtime="native", algorithm="ppo", learner="cuda")
    strong = {**common, "profile": "strong_n1", "modes": "strong", "nodes": "1", "trials": "2", "seeds": "42,43",
              "ensemble_makespan_seconds": 20, "environment_steps": 200, "agent_steps": 200, "physics_steps": 200,
              "optimizer_steps": 10}
    weak = {**strong, "profile": "weak_n1", "modes": "weak", "trials": "1", "seeds": "42",
            "ensemble_makespan_seconds": 10, "environment_steps": 100, "agent_steps": 100, "physics_steps": 100,
            "optimizer_steps": 5}
    shared = {**strong, "profile": "strong_n2", "modes": "strong,weak", "nodes": "2", "ensemble_makespan_seconds": 12}
    mismatch = {**shared, "profile": "mismatch", "agent_steps": 199}
    rows = [strong, weak, shared, mismatch]
    scaling(rows)
    assert shared["strong_speedup"] == pytest.approx(20 / 12)
    assert shared["strong_efficiency"] == shared["weak_efficiency"] == pytest.approx(10 / 12)
    assert "strong_efficiency" not in mismatch and "weak_efficiency" not in mismatch
    one_gpu = {**strong, "modes": "multigpu", "profile": "multigpu_g1"}
    four_gpus = {**one_gpu, "profile": "multigpu_g4", "gpus_per_node": "4", "ensemble_makespan_seconds": 8}
    scaling([one_gpu, four_gpus])
    assert four_gpus["multigpu_speedup"] == pytest.approx(2.5)
    assert four_gpus["multigpu_efficiency"] == pytest.approx(.625)
    repeated = [{**shared, "repetition": "2", "ensemble_makespan_seconds": 14}, {**shared, "status": "invalid"}]
    summary = next(row for row in statistics_by_profile([*rows, *repeated]) if
                   row["profile"] == "strong_n2" and row["metric"] == "ensemble_makespan_seconds")
    assert summary["allocations"] == 2 and summary["total_allocations"] == 3 and summary["mean"] == 13


def test_production_and_short_profiles_share_circle_task():
    from core.scenario import load_and_expand_scenario
    from training.evaluation_config import resolve_evaluation_protocol

    backbone = load_and_expand_scenario("scenarios/ppo_backbone.yaml")
    profile = load_and_expand_scenario("scenarios/ppo_serial_profile.yaml")
    assert profile["environment"] == backbone["environment"]
    assert profile["agents"] == backbone["agents"]
    assert profile["network"] == backbone["network"]
    assert profile["environment"]["friction"]["train"]["mode"] == "gaussian"
    params = backbone["training_defaults"]
    assert backbone["experiment"]["total_steps"] == 37 * params["n_steps"] == 15155200
    assert params["frames_per_batch"] == 4096
    assert backbone["checkpoint"]["every_steps"] == 819200
    assert backbone["evaluation"]["every_steps"] == 2048000
    for stage, expected in (("selection", (10042, 20)), ("final", (20042, 100))):
        protocol = resolve_evaluation_protocol(backbone, stage)
        assert (protocol["seed"], protocol["episodes"]) == expected


def test_multigpu_and_combined_profiles_fit_without_cpu_oversubscription(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["matrix", "--mode", "multigpu", "--mode", "combined"])
    args = arguments()
    matrix = list(profiles(args, json.loads(args.config.read_text())))
    gpu = [row for row in matrix if row["modes"] == ["multigpu"]]
    assert [row["concurrency"] for row in gpu] == [1, 2, 4]
    assert {tuple(row["seeds"]) for row in gpu} == {(42, 43, 44, 45)}
    assert {(row["workers"], row["envs_per_worker"], row["cpus_per_trial"]) for row in matrix} == {(2, 8, 6)}
    assert gpu[-1]["max_trial_cpus_per_node"] == 24 and gpu[-1]["logical_cpu_headroom_per_node"] == 8
    assert all(not row["feasibility_error"] for row in matrix)
    assert all(row["cpus_per_trial"] * row["concurrency"] <= row["cpus_per_node"] * row["nodes"] for row in matrix)


def test_report_preserves_invalid_measurements_and_reads_reward_clock(tmp_path):
    from summarize_ppo_matrix import backbone_rewards, run

    manifest = tmp_path / "jobs.tsv"
    manifest.write_text(
        "profile\texperiment_id\tjob_id\tnodes\tgpus_per_node\tcpus_per_node\tworkers\t"
        "envs_per_worker\ttrials\tmodes\troot\tfailure_reason\n"
        f"bad\tbad\t\t1\t1\t24\t16\t8\t1\tstrong\t{tmp_path / 'bad'}\tResource unavailable\n"
    )
    rows = run(manifest)
    assert rows[0]["status"] == "incomplete"
    assert "Resource unavailable" in rows[0]["failure_reason"]
    assert "strong_speedup" not in rows[0]
    (tmp_path / "episode_metrics.csv").write_text("environment_steps,wall_seconds,reward\n2,1,0\n4,2,2\n")
    assert backbone_rewards(tmp_path) == [{"environment_steps": 4, "wall_seconds": 2.0, "reward": 1.0, "races": 2}]


def test_smoke_suite_fits_and_resolves_one_training_contract(monkeypatch):
    from application.cli import apply_cli_overrides, parse_args
    from core.scenario import load_and_expand_scenario
    from ray_tune_sweeps import workload
    from submit_ppo_matrix import specification

    monkeypatch.setattr(sys, "argv", ["matrix", "--suite", "smoke"])
    args = arguments()
    matrix = list(profiles(args, json.loads(args.config.read_text())))
    assert all(not row["feasibility_error"] for row in matrix)
    contracts = [workload(specification(args, {**row, "experiment_id": row["profile"]})) for row in matrix]
    assert len({contract for contract, _ in contracts}) == 1
    assert all(work == dict(environment_steps=2048, physics_steps=2048, agent_steps=2048,
                            updates=4, optimizer_steps=32) for _, work in contracts)
    row = matrix[0]
    spec = specification(args, {**row, "experiment_id": row["profile"]})
    spec["contract"] = contracts[0][0]
    cli = parse_args(["--scenario", spec["scenario"], "--total-steps", str(spec["steps"]),
                      "--seed", str(spec["seeds"][0]), "--torch-threads", "1", "--no-render", *spec["overrides"]])
    config = apply_cli_overrides(load_and_expand_scenario(cli.scenario, overrides=cli.overrides), cli)
    config["evaluation"]["episodes"] += 1
    with pytest.raises(ValueError, match="Resolved workload differs from preflight"):
        workload(spec, config=config)


def test_host_accounting_and_timing_fallback_read_copied_attempt(tmp_path, monkeypatch):
    from summarize_ppo_matrix import collect_accounting, run

    manifest = tmp_path / "jobs.tsv"
    manifest.write_text(
        "profile\texperiment_id\tjob_id\tnodes\tgpus_per_node\tcpus_per_node\tworkers\t"
        "envs_per_worker\ttrials\tmodes\troot\tfailure_reason\n"
        "strong_n1\tstrong1\t123\t1\t1\t24\t16\t8\t4\tstrong\t/cluster/strong_n1_r1\t\n"
    )
    attempt = tmp_path / "runs/strong_n1_r1/attempts/124"
    attempt.mkdir(parents=True)
    (attempt / "allocation_timing.tsv").write_text("batch_wall_seconds\t42\nexit_code\t1\n")
    fallback, = run(manifest)
    assert fallback["accounting_job_id"] == "124"
    assert fallback["allocation_seconds"] == 42 and fallback["allocation_time_source"] == "batch_wall_seconds"

    def sacct(command, **kwargs):
        assert command[:4] == ["sacct", "--parsable2", "--jobs", "123,124"]
        from subprocess import CompletedProcess

        return CompletedProcess(command, 0, stdout=(
            "JobIDRaw|State|ExitCode|Reason|Submit|Start|End|ElapsedRaw|AllocCPUS|AllocTRES|MaxRSS\n"
            "124|OUT_OF_MEMORY|0:125|None|2026-01-01T00:00:00|2026-01-01T00:00:30|2026-01-01T00:01:20|"
            "50|24|cpu=24,mem=64G,gres/gpu=1,gres/gpu:a100=1|\n"
            "124.batch||||||||||512M\n124.0||||||||||1.25G\n"
        ))

    monkeypatch.setattr("summarize_ppo_matrix.subprocess.run", sacct)
    collect_accounting(manifest)
    accounted, = run(manifest)
    assert accounted["queue_seconds"] == 30 and accounted["allocation_seconds"] == 50
    assert accounted["allocation_end"] == "2026-01-01T00:01:20"
    assert accounted["slurm_allocated_cpus"] == 24 and accounted["slurm_allocated_gpus"] == 1
    assert accounted["slurm_allocated_memory_bytes"] == 64 * 1024**3
    assert accounted["slurm_max_rss_bytes"] == 1280 * 1024**2
    assert accounted["status"] == "incomplete" and "OUT_OF_MEMORY" in accounted["failure_reason"]
