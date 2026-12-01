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
    assert len(matrix) == 7
    assert [row["nodes"] for row in strong] == [1, 2, 3, 6]
    assert [row["concurrency"] for row in strong] == [1, 2, 3, 6]
    assert all(row["steps"] == 262144 and row["seeds"] == list(range(42, 48)) for row in strong)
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
    repeated = [{**shared, "repetition": "2", "ensemble_makespan_seconds": 14}, {**shared, "status": "invalid"}]
    summary = next(row for row in statistics_by_profile([*rows, *repeated]) if
                   row["profile"] == "strong_n2" and row["metric"] == "ensemble_makespan_seconds")
    assert summary["allocations"] == 2 and summary["total_allocations"] == 3 and summary["mean"] == 13
