#!/usr/bin/env bash
# Native, Apptainer, and local Docker entry point.
set -Eeuo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo"
runtime="${MARL_RUNTIME:-native}"
export MARL_RUNTIME="$runtime"
if [[ "${1:-}" == --application-revision ]]; then
    launcher_revision="$(git rev-parse HEAD)"
    application_revision="${MARL_SIF_REVISION:-$launcher_revision}"
    if [[ "$application_revision" != "$launcher_revision" ]]; then
        [[ "$runtime" == apptainer && "$application_revision" =~ ^([0-9a-f]{40}|[0-9a-f]{64})$ &&
           "${MARL_CONTAINER_DIGEST:-}" =~ ^(sha256:)?[0-9a-f]{64}$ ]] || {
            echo 'SIF reuse requires Apptainer, a full application commit, and the original SIF SHA-256' >&2; exit 2;
        }
        checkout_changes="$(git status --porcelain --untracked-files=all)"
        [[ "$(git rev-parse --verify "${application_revision}^{commit}")" == "$application_revision" &&
           -z "$checkout_changes" ]] || {
            echo 'SIF reuse requires the original application commit and a clean checkout' >&2; exit 2;
        }
        # Only these host-side entry points are absent from the image and may differ.
        git diff --quiet --no-ext-diff --no-textconv "$application_revision" "$launcher_revision" -- . \
            ':(exclude)scripts/hpc/runtime.sh' ':(exclude)scripts/hpc/ray_tune.sbatch' \
            ':(exclude)scripts/hpc/submit_ppo_matrix.py' || {
            echo 'The source differs beyond the host launchers. Rebuild the SIF.' >&2; exit 2;
        }
    fi
    printf '%s\n' "$application_revision"
    exit
fi
scratch="${MARL_SCRATCH:-${SLURM_TMPDIR:-/tmp}/hp-$(id -u)-${SLURM_JOB_ID:-local}${SLURM_RESTART_COUNT:+-$SLURM_RESTART_COUNT}}"
[[ "$scratch" == /* ]] || { echo 'MARL_SCRATCH must be an absolute node-local path' >&2; exit 2; }
(umask 077; mkdir -p "$scratch"/{cache,config,numba,spill,tmp,home})
[[ -O "$scratch" && ! -L "$scratch" ]] || { echo 'Scratch must belong to the calling user' >&2; exit 2; }
chmod 700 "$scratch"
export MARL_SCRATCH="$scratch" XDG_CACHE_HOME="$scratch/cache" XDG_CONFIG_HOME="$scratch/config"
export NUMBA_CACHE_DIR="$scratch/numba" MPLCONFIGDIR="$scratch/config/matplotlib"
export TMPDIR="$scratch/tmp" RAY_TMPDIR="$scratch" WANDB_CACHE_DIR="$scratch/cache/wandb"
export TORCH_HOME="$scratch/cache/torch" TORCHINDUCTOR_CACHE_DIR="$scratch/cache/inductor"
export TRITON_CACHE_DIR="$scratch/cache/triton" CUDA_CACHE_PATH="$scratch/cache/cuda"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 RAY_DISABLE_USAGE_STATS=1 HF_HUB_OFFLINE=1

cmd="${1:?Supply python, ray, or a command}"
shift
if [[ "$runtime" == native ]]; then
    # The caller can activate a venv or explicitly select its interpreter.
    unset PYTHONNOUSERSITE
    export PYTHONPATH="$repo/src:$repo/scripts${PYTHONPATH:+:$PYTHONPATH}"
    if [[ "$cmd" == python ]]; then exec "${HPC_PYTHON:-python3}" "$@"; fi
    if [[ "$cmd" == ray ]]; then exec "${HPC_PYTHON:-python3}" -m ray.scripts.scripts "$@"; fi
    exec "$cmd" "$@"
fi

maps="$(realpath "${MARL_MAPS:-$repo/maps}")"
outputs="$(realpath -m "${HPC_OUTPUTS:-$repo/outputs}")"
mkdir -p "$outputs"
[[ -r "$maps/circle_map/circle_map.yaml" ]] || { echo 'Circle-map input is required' >&2; exit 2; }
binds=("$scratch:$scratch" "$maps:/opt/hpc/maps:ro"
       "$outputs:/opt/hpc/outputs" "$outputs:$outputs")
if [[ -n "${HPC_CONFIGS:-}" ]]; then
    configs="$(realpath "$HPC_CONFIGS")"
    [[ -r "$configs/config.yaml" ]] || { echo 'External Hydra configuration is missing config.yaml' >&2; exit 2; }
    binds+=("$configs:/opt/hpc/configs:ro")
fi
IFS=: read -ra shared <<< "${MARL_SHARED_ROOTS:-}"
for dir in "${shared[@]}"; do
    [[ "$dir" == /* && -d "$dir" ]] || { echo "Invalid shared bind: $dir" >&2; exit 2; }
    binds+=("$dir:$dir")
done
gpu=0
if [[ -n "${SLURM_STEP_GPUS:-}" || "${MARL_APPTAINER_NV:-0}" == 1 ||
      -n "${CUDA_VISIBLE_DEVICES:-}" && "${CUDA_VISIBLE_DEVICES:-}" != "-1" ]]; then gpu=1; fi
keys=(MARL_RUNTIME MARL_SCRATCH MARL_CONTAINER_DIGEST XDG_CACHE_HOME XDG_CONFIG_HOME
      NUMBA_CACHE_DIR MPLCONFIGDIR TMPDIR RAY_TMPDIR WANDB_CACHE_DIR TORCH_HOME TORCHINDUCTOR_CACHE_DIR
      TRITON_CACHE_DIR CUDA_CACHE_PATH CUDA_VISIBLE_DEVICES)
case "$runtime" in
  apptainer)
    : "${MARL_SIF:?Set MARL_SIF to the verified image path}"
    if [[ "${HPC_VERIFY_SIF:-0}" == 1 ]]; then
      actual="$(sha256sum "$MARL_SIF")"
      [[ "sha256:${actual%% *}" == "${MARL_CONTAINER_DIGEST:-}" ]] || {
        echo 'Node SIF digest differs from the allocation image' >&2; exit 2;
      }
    fi
    args=(exec --pwd /opt/hpc --no-mount cwd,home)
    if (( gpu )); then args+=(--nv); fi
    for bind in "${binds[@]}"; do args+=(--bind "$bind"); done
    unset PYTHONPATH PYTHONHOME
    for key in "${keys[@]}"; do
      if [[ -v "$key" ]]; then export "APPTAINERENV_${key}=${!key}"; fi
    done
    export APPTAINERENV_HOME="$scratch/home"
    exec "${APPTAINER:-apptainer}" "${args[@]}" "$MARL_SIF" "$cmd" "$@"
    ;;
  docker)
    : "${HPC_DOCKER_IMAGE:?Set HPC_DOCKER_IMAGE first}"
    args=(run --rm --read-only --tmpfs /tmp --shm-size="${HPC_DOCKER_SHM:-2g}"
          --network="${HPC_DOCKER_NETWORK:-none}" --user "$(id -u):$(id -g)" --workdir /opt/hpc)
    if (( gpu )); then args+=(--gpus all); fi
    for bind in "${binds[@]}"; do args+=(--volume "$bind"); done
    for key in "${keys[@]}"; do
      if [[ -v "$key" ]]; then args+=(--env "$key"); fi
    done
    exec docker "${args[@]}" -e "HOME=$scratch/home" "$HPC_DOCKER_IMAGE" "$cmd" "$@"
    ;;
  *) echo "Unknown MARL_RUNTIME: $runtime" >&2; exit 2 ;;
esac
