#!/usr/bin/env bash
# Backward-compatible matrix entry point. Slurm commands run on the host.
set -Eeuo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo"
exec "${MARL_HOST_PYTHON:-python3}" scripts/hpc/submit_ppo_matrix.py "$@"
