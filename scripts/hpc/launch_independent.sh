#!/usr/bin/env bash
# Shared runtime for independent experiments. Allocation comes from sbatch.
set -Eeuo pipefail
trap 'status=$?; if (( status != 0 )); then echo "Allocation ${SLURM_JOB_ID:-unknown} failed/interrupted (exit $status); recover with RESUME=1 RUN_ROOT=${RUN_ROOT:-unset}" >&2; fi' EXIT
trap 'echo "Slurm termination received; recover from latest.pt" >&2; exit 143' TERM
trap 'exit 130' INT

REPO_DIR=${REPO_DIR:-"$HOME/marl_race"}
cd "$REPO_DIR"
runtime=(bash "$PWD/scripts/hpc/runtime.sh")
export MARL_RUNTIME="${MARL_RUNTIME:-auto}"
if [[ "$MARL_RUNTIME" == auto && -z "${MARL_SIF:-}${CRUN:-}" ]] &&
   command -v module >/dev/null 2>&1 && module is-avail container_env/0.1; then
  module load container_env/0.1 python3/2025.1-py312
fi
export WEIGHT_SYNC_TIMEOUT=${WEIGHT_SYNC_TIMEOUT:-900}
CPU_INDEPENDENT=${CPU_INDEPENDENT:-0}
if [[ "$CPU_INDEPENDENT" == 1 ]]; then
  [[ "${SLURM_NTASKS:?}" == "${SLURM_JOB_NUM_NODES:?}" ]] || { echo 'Request one task per node' >&2; exit 2; }
  [[ "${SLURM_GPUS_PER_TASK:-0}" == 0 && -z "${SLURM_JOB_GPUS:-}" ]] || { echo 'Use a CPU-only allocation' >&2; exit 2; }
  export CUDA_VISIBLE_DEVICES=""
else
  [[ "${SLURM_JOB_NUM_NODES:-1}" == 1 ]] || { echo 'Requires a single node' >&2; exit 2; }
fi
: "${SCENARIO:?Set SCENARIO to an experiment definition}"
RESUME=${RESUME:-0}
EXTRA=()
if [[ "$RESUME" == 1 ]]; then
  : "${RUN_ROOT:?Set RUN_ROOT to the original experiment directory}"
  [[ -d "$RUN_ROOT" ]] || { echo 'Missing recovery root' >&2; exit 3; }
  EXTRA+=(--resume)
elif [[ "$RESUME" == 0 ]]; then
  RUN_ROOT=${RUN_ROOT:-"$REPO_DIR/outputs/$(basename "$SCENARIO" .yaml)_${SLURM_JOB_ID}"}
  mkdir -p "$RUN_ROOT"
  if [[ "$CPU_INDEPENDENT" == 1 ]]; then
    EXTRA+=(--set execution.params.device=cpu --set execution.params.collection_device=cpu
      --set experiment.torch_threads=1 --set experiment.distributed=false
      --set evaluation.enabled=true --set experiment.async_evaluation=true
      --set experiment.async_evaluation_device=cpu --set experiment.measure_services=true)
    WORKERS=${WORKERS:-24}
    ENVS_PER_WORKER=${ENVS_PER_WORKER:-4}
    RESERVED_CPUS=${RESERVED_CPUS:-8}
  fi
  if [[ -n "${SOURCE_CHECKPOINT:-}" ]]; then EXTRA+=(--source "$SOURCE_CHECKPOINT"); fi
  if [[ -n "${PROFILE:-}" ]]; then EXTRA+=(--profile "$PROFILE"); fi
  if [[ -n "${SEED:-}" ]]; then EXTRA+=(--seed "$SEED"); fi
  if [[ -n "${STEPS_PER_TASK:-}" ]]; then EXTRA+=(--steps-per-task "$STEPS_PER_TASK"); fi
  if [[ -n "${WORKERS:-}" ]]; then EXTRA+=(--workers "$WORKERS"); fi
  if [[ -n "${ENVS_PER_WORKER:-}" ]]; then EXTRA+=(--envs-per-worker "$ENVS_PER_WORKER"); fi
  if [[ -n "${RESERVED_CPUS:-}" ]]; then EXTRA+=(--reserved-cpus "$RESERVED_CPUS"); fi
else
  echo 'RESUME must be 0 or 1' >&2; exit 2
fi
RUN_ROOT=$(cd "$RUN_ROOT" && pwd)
exec 9<>"$RUN_ROOT/.allocation.lock"
flock -n 9 || { echo 'Experiment already has an active allocation' >&2; exit 3; }
printf 'Root=%s; scenario=%s; tasks=%s; CPUs/task=%s\n' \
  "$RUN_ROOT" "$SCENARIO" "${SLURM_NTASKS:-1}" "${SLURM_CPUS_PER_TASK:-affinity}"
COMMAND=("${runtime[@]}" python scripts/launch_experiment.py
  --scenario "$SCENARIO" --root "$RUN_ROOT" "${EXTRA[@]}" "$@")
if [[ "$CPU_INDEPENDENT" == 1 ]]; then
  scontrol -o show partition "${SLURM_JOB_PARTITION:?}"
  scontrol -o show job "$SLURM_JOB_ID"
  IFS= read -r shared_token < /proc/sys/kernel/random/uuid
  printf '%s\n' "$shared_token" >&9
  COMMAND+=(--independent-cpu --shared-token "$shared_token")
  SRUN=(srun --exact --ntasks="$SLURM_NTASKS" --ntasks-per-node=1 --cpu-bind=cores
    --cpus-per-task="${SLURM_CPUS_PER_TASK:?}" --kill-on-bad-exit=0 --label)
  "${SRUN[@]}" "${COMMAND[@]}" --verify-allocation
  if [[ "${PREFLIGHT_ONLY:-0}" == 1 ]]; then exit 0; fi
  "${SRUN[@]}" "${COMMAND[@]}"
else
  # Slurm sets task-local GPU visibility. The learner uses cuda:0.
  SRUN=(srun --exact --cpu-bind=cores --kill-on-bad-exit=0)
  if [[ "${SLURM_GPUS_ON_NODE:-${SLURM_GPUS_PER_TASK:-0}}" != 0 || -n "${SLURM_JOB_GPUS:-}" ]]; then
    SRUN+=(--gpu-bind=single:1)
  fi
  if [[ "${PREFLIGHT_ONLY:-0}" == 1 ]]; then
    "${SRUN[@]}" "${COMMAND[@]}" --verify-allocation
  else
    "${SRUN[@]}" "${COMMAND[@]}"
  fi
fi
