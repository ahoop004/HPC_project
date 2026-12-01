#!/usr/bin/env bash
#SBATCH --job-name=marl-ray-tune
#SBATCH --time=04:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --output=ray-tune-%j.log
# Submit with one task per node. Set CPU, GPU, and partition options with sbatch.
set -Eeuo pipefail
umask 077
batch_started="$(date +%s)"

REPO="${RAY_TUNE_REPO:-$PWD}"
RESTORE="${RESTORE:-0}"
ENABLE_DASHBOARD="${ENABLE_DASHBOARD:-0}"
PROFILE_GPU_MONITOR="${PROFILE_GPU_MONITOR:-1}"
HOLD_SECONDS="${HOLD_SECONDS:-0}"
[[ "$RESTORE" =~ ^[01]$ && "$ENABLE_DASHBOARD" =~ ^[01]$ && "$PROFILE_GPU_MONITOR" =~ ^[01]$ ]] || exit 2
[[ "$HOLD_SECONDS" =~ ^[0-9]+$ ]] && (( 10#$HOLD_SECONDS <= 1800 )) || exit 2
cd "$REPO"
REPO="$PWD"
[[ -f scripts/ray_tune_trials.py ]] || { echo "Run from the repository or set RAY_TUNE_REPO" >&2; exit 2; }
runtime=(bash "$REPO/scripts/hpc/runtime.sh")
python_exec=python
ray_exec=ray
export MARL_SCRATCH="${MARL_SCRATCH:-/tmp/mr-$(id -u)-${SLURM_JOB_ID:?Run with sbatch}-${SLURM_RESTART_COUNT:-0}}"
export MARL_RUNTIME="${MARL_RUNTIME:-auto}"
revision_cmd='from core.provenance import source_revision; from pathlib import Path; print(source_revision(Path.cwd(), require_clean=True)["commit"])'
revision="$(git rev-parse HEAD)"
[[ -z "$(git status --porcelain --untracked-files=all -- src configs scenarios scripts run.py Dockerfile .dockerignore pyproject.toml requirements.txt)" ]] || {
  echo "Use a clean source checkout" >&2; exit 2;
}
if [[ -n "${MARL_SIF:-}" && "$MARL_RUNTIME" =~ ^(auto|apptainer)$ ]]; then
  actual_sif="$(sha256sum "$MARL_SIF")"; actual_sif="${actual_sif%% *}"
  [[ -z "${MARL_CONTAINER_DIGEST:-}" || "${MARL_CONTAINER_DIGEST#sha256:}" == "$actual_sif" ]] || {
    echo "SIF digest differs from MARL_CONTAINER_DIGEST" >&2; exit 2;
  }
  export MARL_CONTAINER_DIGEST="sha256:$actual_sif"
fi
runtime_entered="$(date +%s%N)"
runtime_revision="$("${runtime[@]}" "$python_exec" -c "import sys; sys.path.insert(0, 'src'); $revision_cmd")"
[[ "$runtime_revision" == "$revision" ]] || { echo "Runtime and launcher revisions differ" >&2; exit 2; }
runtime_entry_seconds="$(awk -v ns="$(( $(date +%s%N) - runtime_entered ))" 'BEGIN { printf "%.6f", ns / 1e9 }')"

pipeline_action() {
  "${runtime[@]}" "$python_exec" scripts/ppo_mappo_pipeline.py --root "$PIPELINE_ROOT" \
    --stage "$PIPELINE_STAGE" --stage-action "$1"
}
start_allocation() {
  export RAY_TUNE_ALLOCATION_DIR="$1"
  mkdir -p "$RAY_TUNE_ALLOCATION_DIR"
  local job_info submitted="" started=""
  job_info="$(scontrol show job -o "$SLURM_JOB_ID" 2>/dev/null)" || job_info=""
  if [[ "$job_info" =~ SubmitTime=([^[:space:]]+) ]]; then submitted="${BASH_REMATCH[1]}"; fi
  if [[ "$job_info" =~ StartTime=([^[:space:]]+) ]]; then started="${BASH_REMATCH[1]}"; fi
  printf 'batch_started_unix\t%s\nslurm_submit_time\t%s\nslurm_start_time\t%s\n' \
    "$batch_started" "$submitted" "$started" > "$RAY_TUNE_ALLOCATION_DIR/allocation_timing.tsv"
  printf 'runtime_entry_seconds\t%s\n' "$runtime_entry_seconds" >> "$RAY_TUNE_ALLOCATION_DIR/allocation_timing.tsv"
  printf 'slurm_job_id\t%s\nslurm_partition\t%s\nslurm_nodelist\t%s\n' \
    "$SLURM_JOB_ID" "${SLURM_JOB_PARTITION:-}" "${SLURM_JOB_NODELIST:-}" >> "$RAY_TUNE_ALLOCATION_DIR/allocation_timing.tsv"
}
finish_allocation() {
  local finished
  finished="$(date +%s)"
  printf 'batch_finished_unix\t%s\nbatch_wall_seconds\t%s\nexit_code\t%s\n' \
    "$finished" "$((finished - batch_started))" "$1" >> "$RAY_TUNE_ALLOCATION_DIR/allocation_timing.tsv"
  if [[ "${SLURM_JOB_START_TIME:-}" =~ ^[0-9]+$ ]]; then
    printf 'allocation_wall_seconds\t%s\n' "$((finished - SLURM_JOB_START_TIME))" \
      >> "$RAY_TUNE_ALLOCATION_DIR/allocation_timing.tsv"
  fi
}
pipeline_interrupted=0
pipeline_outcome() {
  local rc="$1"
  if [[ -n "${PIPELINE_ROOT:-}" && "$rc" != 0 ]]; then
    if (( pipeline_interrupted )); then
      pipeline_action interrupted || true
      if (( ${SLURM_RESTART_COUNT:-0} < PIPELINE_MAX_RESTARTS )); then
        echo "Requeuing incomplete $PIPELINE_STAGE stage, job=$SLURM_JOB_ID" >&2
        # Requeue while RUNNING: afterok retains the same unfinished parent ID.
        # An actual failed/timeout parent cannot revive an afterok dependency.
        scontrol requeue "$SLURM_JOB_ID" || { pipeline_action failed || true; return 1; }
      else
        echo "Pipeline retry limit reached" >&2
        pipeline_action failed || true
      fi
    else
      pipeline_action failed || true
    fi
  fi
  return "$rc"
}
if [[ -n "${PIPELINE_ROOT:-}" ]]; then
  [[ "${PIPELINE_STAGE:-}" =~ ^(ppo|mappo|team|solo)$ && "$#" == 0 ]] || {
    echo "A pipeline allocation takes its stage configuration from the frozen pipeline" >&2; exit 2;
  }
  exec 8>"$PIPELINE_ROOT/.${PIPELINE_STAGE}_allocation.lock"
  flock -n 8 || { echo "Pipeline stage already active" >&2; exit 2; }
  pipeline_exports="$(pipeline_action environment)"
  eval "$pipeline_exports"
  if [[ "${PIPELINE_STAGE_COMPLETE:-0}" == 1 && "${PIPELINE_LEGACY_LAYOUT:-0}" == 0 ]]; then exit 0; fi
  if [[ "$PIPELINE_STAGE" == team || "$PIPELINE_STAGE" == solo ]]; then
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYGLET_HEADLESS=true
    start_allocation "$PIPELINE_ROOT/evaluations/$PIPELINE_STAGE/attempts/${SLURM_JOB_ID}_r${SLURM_RESTART_COUNT:-0}"
    evaluation_pid=""
    evaluation_cleanup() {
      local rc=$?
      trap - EXIT TERM INT USR1
      if [[ -n "$evaluation_pid" ]]; then
        kill -- "-$evaluation_pid" 2>/dev/null || true
        wait "$evaluation_pid" 2>/dev/null || true
      fi
      finish_allocation "$rc"
      pipeline_outcome "$rc"
      exit "$?"
    }
    trap evaluation_cleanup EXIT
    trap 'pipeline_interrupted=1; exit 75' USR1
    trap 'exit 143' TERM
    trap 'exit 130' INT
    setsid "${runtime[@]}" "$python_exec" scripts/ppo_mappo_pipeline.py \
      --root "$PIPELINE_ROOT" --stage "$PIPELINE_STAGE" --stage-action evaluate &
    evaluation_pid="$!"
    wait "$evaluation_pid"
    exit 0
  fi
fi
if [[ "${MARL_VALIDATE_ONLY:-0}" == 1 ]]; then
  : "${MARL_VALIDATION_ROOT:?Set an absolute shared path for validation output}"
  [[ "$MARL_VALIDATION_ROOT" == /* ]] || exit 2
  export RAY_TUNE_JOB_ROOT="$MARL_VALIDATION_ROOT"
  EXPERIMENT_ID=cluster_validation
  SWEEP_SPEC=""
  PREFLIGHT_ONLY=0
else
  launch_exports="$("${runtime[@]}" "$python_exec" scripts/ray_tune_trials.py --slurm-environment "$@")"
  eval "$launch_exports"
  if [[ -n "${MARL_EXPECTED_BENCHMARK_SPEC_SHA:-}" ]]; then
    actual_spec="$(sha256sum "$SWEEP_SPEC")"
    [[ "${actual_spec%% *}" == "$MARL_EXPECTED_BENCHMARK_SPEC_SHA" ]] || { echo "Benchmark spec changed" >&2; exit 2; }
  fi
fi
export RAY_DISABLE_USAGE_STATS=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export SLURM_EXPORT_ENV=ALL
unset CUDA_VISIBLE_DEVICES SLURM_STEP_GPUS  # Slurm sets task-local GPU visibility.
[[ "${SLURM_HET_SIZE:-1}" == 1 ]] || { echo "Heterogeneous Slurm job groups are unsupported" >&2; exit 2; }
NODE_LIST="$(scontrol show hostnames "${SLURM_JOB_NODELIST:?Run with sbatch}")"
[[ -n "$NODE_LIST" ]] || { echo "No allocated Slurm nodes" >&2; exit 2; }
mapfile -t NODES <<< "$NODE_LIST"
NODE_COUNT="${#NODES[@]}"
REQUESTED_CPUS="${SLURM_CPUS_PER_TASK:-1}"
[[ "$REQUESTED_CPUS" =~ ^[1-9][0-9]*$ ]] || exit 2

mkdir -p "$RAY_TUNE_JOB_ROOT"
chmod 700 "$RAY_TUNE_JOB_ROOT"
exec 9>"$RAY_TUNE_JOB_ROOT/.allocation.lock"
flock -n 9 || { echo "Another allocation is using this experiment" >&2; exit 2; }
ATTEMPT_ROOT="$RAY_TUNE_JOB_ROOT/attempts/${SLURM_JOB_ID}"
if [[ -n "${PIPELINE_ROOT:-}" || "${SLURM_RESTART_COUNT:-0}" != 0 ]]; then
  ATTEMPT_ROOT="${ATTEMPT_ROOT}_r${SLURM_RESTART_COUNT:-0}"
fi
start_allocation "$ATTEMPT_ROOT"
export RAY_AUTH_MODE=token
unset RAY_AUTH_TOKEN || true
export RAY_AUTH_TOKEN_PATH="$ATTEMPT_ROOT/.ray_auth_token"

node_ip() { getent ahostsv4 "$1" | awk '$2=="STREAM" {print $1;exit}'; }
HEAD="${NODES[0]}"
HEAD_IP="$(node_ip "$HEAD")"
[[ -n "$HEAD_IP" ]] || { echo "Cannot resolve Ray head" >&2; exit 1; }
BASE="${MARL_RAY_PORT_BASE:-$((15000 + (SLURM_JOB_ID % 350) * 120))}"
WORKER_PORT_SPAN="${MARL_RAY_WORKER_PORTS:-90}"
[[ "$BASE" =~ ^[1-9][0-9]*$ && "$WORKER_PORT_SPAN" =~ ^[1-9][0-9]*$ ]] &&
  (( BASE >= 1024 && BASE + 19 + WORKER_PORT_SPAN <= 65535 )) || { echo "Invalid Ray port range" >&2; exit 2; }
GCS_PORT=$BASE
CLIENT_PORT=$((BASE + 1))
DASHBOARD_PORT=$((BASE + 2))
NODE_PORT=$((BASE + 3))
OBJECT_PORT=$((BASE + 4))
METRICS_PORT=$((BASE + 5))
RUNTIME_PORT=$((BASE + 6))
AGENT_HTTP_PORT=$((BASE + 7))
AGENT_GRPC_PORT=$((BASE + 8))
MIN_WORKER_PORT=$((BASE + 20))
MAX_WORKER_PORT=$((MIN_WORKER_PORT + WORKER_PORT_SPAN - 1))
export RAY_ADDRESS="$HEAD_IP:$GCS_PORT"
TEMP_DIR="$MARL_SCRATCH/ray"
[[ "${#TEMP_DIR}" -le 48 ]] || { echo "Use a shorter MARL_SCRATCH for Ray UNIX sockets" >&2; exit 2; }
DASHBOARD_FLAG=false
[[ "$ENABLE_DASHBOARD" == 1 ]] && DASHBOARD_FLAG=true

# Steps inherit the job's requested GRES, including typed GPU requests.
srun_base=(srun --overlap --immediate=60 --nodes=1 --ntasks=1 --ntasks-per-node=1
           --cpus-per-task="$REQUESTED_CPUS" --cpu-bind=cores)
run_on() {
  local node="$1"; shift
  # Called as a background job so the tracked PID is the srun process itself.
  exec "${srun_base[@]}" --nodelist="$node" "${runtime[@]}" "$@"
}

steps=()
pending_step=""
driver_step=""
token_created=0
cleanup() {
  local rc=$?
  trap - EXIT INT TERM USR1
  if (( pipeline_interrupted )) && [[ -n "${PIPELINE_ROOT:-}" && -n "$driver_step" ]]; then
    # srun forwards USR1 to the driver without converting it to SIGKILL.
    kill -USR1 "$driver_step" 2>/dev/null || true
    deadline=$((SECONDS + 30))
    while (( SECONDS < deadline )) && kill -0 "$driver_step" 2>/dev/null; do sleep 1; done
  fi
  # The pending step or driver is stopped before the Ray nodes.
  if [[ -n "$pending_step" ]]; then steps+=("$pending_step"); fi
  for ((i=${#steps[@]}-1; i>=0; i--)); do
    kill "${steps[i]}" 2>/dev/null || true
  done
  # Leave time for native trainer supervisors to release their leases before
  # self-requeue, but bound teardown inside the four-minute warning window.
  deadline=$((SECONDS + 60))
  while (( SECONDS < deadline )); do
    alive=0
    for p in "${steps[@]}"; do kill -0 "$p" 2>/dev/null && alive=1 || true; done
    (( alive )) || break
    sleep 1
  done
  for p in "${steps[@]}"; do kill -KILL "$p" 2>/dev/null || true; done
  for p in "${steps[@]}"; do wait "$p" 2>/dev/null || true; done
  if (( token_created )); then rm -f -- "$RAY_AUTH_TOKEN_PATH"; fi
  finish_allocation "$rc"
  if (( rc != 0 )); then
    echo "ERROR: Ray Tune allocation failed, exit $rc" >&2
    for f in "$ATTEMPT_ROOT"/*.log; do [[ -f "$f" ]] && tail -n 25 "$f" >&2; done
  fi
  echo "Ray Tune allocation exited=$rc, output=$RAY_TUNE_JOB_ROOT"
  pipeline_outcome "$rc"
  exit "$?"
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
trap 'pipeline_interrupted=1; exit 75' USR1

allocation="$ATTEMPT_ROOT/allocation.tsv"
printf 'node\tcpus\tgpus\tapplication_memory_bytes\tobject_store_bytes\tcpu_affinity\tslurm_step_gpus\tcuda_visible_devices\n' > "$allocation"
CPUS_PER_NODE=""
GPUS_PER_NODE=""
declare -a APP_MEMORY OBJECT_MEMORY
for i in "${!NODES[@]}"; do
  node="${NODES[i]}"
  run_on "$node" "$python_exec" scripts/hpc/validate_cluster.py --node "$ATTEMPT_ROOT/hardware_${i}.json" > "$ATTEMPT_ROOT/node_resources.tmp" &
  pending_step="$!"
  wait "$pending_step"
  pending_step=""
  read -r cpus gpus app_memory object_memory _ < "$ATTEMPT_ROOT/node_resources.tmp"
  printf '%s\t%s\n' "$node" "$(<"$ATTEMPT_ROOT/node_resources.tmp")" >> "$allocation"
  [[ "$cpus" =~ ^[1-9][0-9]*$ && "$gpus" =~ ^[0-9]+$ ]] || { echo "Invalid resource probe for $node" >&2; exit 2; }
  if [[ -n "$CPUS_PER_NODE" && ( "$cpus" != "$CPUS_PER_NODE" || "$gpus" != "$GPUS_PER_NODE" ) ]]; then
    echo "Heterogeneous Slurm resources are unsupported; see $allocation" >&2
    exit 2
  fi
  APP_MEMORY[i]="$app_memory"; OBJECT_MEMORY[i]="$object_memory"
  CPUS_PER_NODE="$cpus"
  GPUS_PER_NODE="$gpus"
done
rm -f -- "$ATTEMPT_ROOT/node_resources.tmp"
if [[ "$NODE_COUNT" != "${RAY_TUNE_FIXED_NODES:-$NODE_COUNT}" ||
      "$CPUS_PER_NODE" != "${RAY_TUNE_FIXED_CPUS_PER_NODE:-$CPUS_PER_NODE}" ||
      "$GPUS_PER_NODE" != "${RAY_TUNE_FIXED_GPUS_PER_NODE:-$GPUS_PER_NODE}" ]]; then
  echo "Discovered allocation differs from the fixed workload layout; see $allocation" >&2
  exit 2
fi
if [[ "${PIPELINE_STAGE_COMPLETE:-0}" == 1 ]]; then exit 0; fi
export RAY_EXPECTED_NODES="$NODE_COUNT" RAY_EXPECTED_GPUS="$(( NODE_COUNT * GPUS_PER_NODE ))"
export RAY_EXPECTED_CPUS_PER_NODE="$CPUS_PER_NODE" RAY_EXPECTED_GPUS_PER_NODE="$GPUS_PER_NODE"
echo "Git=$revision job=$SLURM_JOB_ID partition=${SLURM_JOB_PARTITION:-unknown} account=${SLURM_JOB_ACCOUNT:-unknown} qos=${SLURM_JOB_QOS:-${SBATCH_QOS:-unknown}}"
echo "Requested CPUs/task=$REQUESTED_CPUS allocated CPUs/node=${SLURM_JOB_CPUS_PER_NODE:-unknown}"
echo "Experiment=$EXPERIMENT_ID sweep=$SWEEP_SPEC outputs=$RAY_TUNE_JOB_ROOT"
cat "$allocation"

# Reject invalid architecture/source matrices before starting any Ray workers.
# Validation uses temporary CPU models and never writes the saved experiment.
if [[ "$PREFLIGHT_ONLY" == 1 || ( "$RESTORE" == 0 && -n "$SWEEP_SPEC" ) ]]; then
  run_on "$HEAD" "$python_exec" scripts/ray_tune_trials.py "$@" --preflight-only \
    --cluster-nodes "$NODE_COUNT" --cpus-per-node "$CPUS_PER_NODE" --gpus-per-node "$GPUS_PER_NODE" &
  pending_step="$!"
  wait "$pending_step"
  pending_step=""
  if [[ "$PREFLIGHT_ONLY" == 1 ]]; then exit 0; fi
fi

[[ ! -e "$RAY_AUTH_TOKEN_PATH" ]] || { echo "Ray authentication token already exists" >&2; exit 2; }
token_created=1
"${runtime[@]}" "$python_exec" -c 'import secrets; print(secrets.token_urlsafe(48))' > "$RAY_AUTH_TOKEN_PATH"
[[ -s "$RAY_AUTH_TOKEN_PATH" ]] || exit 2
common_args=(--num-cpus="$CPUS_PER_NODE" --num-gpus="$GPUS_PER_NODE"
  "--node-manager-port=$NODE_PORT" "--object-manager-port=$OBJECT_PORT"
  "--metrics-export-port=$METRICS_PORT" "--runtime-env-agent-port=$RUNTIME_PORT"
  "--dashboard-agent-listen-port=$AGENT_HTTP_PORT" "--dashboard-agent-grpc-port=$AGENT_GRPC_PORT"
  "--min-worker-port=$MIN_WORKER_PORT" "--max-worker-port=$MAX_WORKER_PORT"
  --plasma-directory=/dev/shm --object-spilling-directory="$MARL_SCRATCH/spill"
  --disable-usage-stats --block)
if [[ "$ENABLE_DASHBOARD" == 1 ]]; then
  echo "Dashboard on $HEAD at http://127.0.0.1:$DASHBOARD_PORT; token file: $RAY_AUTH_TOKEN_PATH"
fi
ray_started="$(date +%s)"
run_on "$HEAD" "$ray_exec" start \
  --head --node-ip-address="$HEAD_IP" --port="$GCS_PORT" \
  --ray-client-server-port="$CLIENT_PORT" --include-dashboard="$DASHBOARD_FLAG" \
  --dashboard-host=127.0.0.1 --dashboard-port="$DASHBOARD_PORT" \
  --temp-dir="$TEMP_DIR" --memory="${APP_MEMORY[0]}" --object-store-memory="${OBJECT_MEMORY[0]}" "${common_args[@]}" > "$ATTEMPT_ROOT/head.log" 2>&1 &
steps+=("$!")
ready=0
for ((i=0; i<90; i++)); do
  if (echo >/dev/tcp/"$HEAD_IP"/"$GCS_PORT") >/dev/null 2>&1; then ready=1; break; fi
  kill -0 "${steps[0]}" 2>/dev/null || { echo "Ray head exited unexpectedly" >&2; exit 1; }
  sleep 2
done
(( ready == 1 )) || { echo "Ray head startup timeout" >&2; exit 1; }

for ((i=1; i<NODE_COUNT; i++)); do
  node="${NODES[i]}"
  ip="$(node_ip "$node")"
  [[ -n "$ip" ]] || exit 1
  run_on "$node" "$ray_exec" start \
    --address="$RAY_ADDRESS" --node-ip-address="$ip" --temp-dir="$TEMP_DIR" \
    --memory="${APP_MEMORY[i]}" --object-store-memory="${OBJECT_MEMORY[i]}" "${common_args[@]}" > "$ATTEMPT_ROOT/worker_${i}.log" 2>&1 &
  steps+=("$!")
done

# Validation-only allocations and experiments share the same startup path.
if [[ "${MARL_VALIDATE_ONLY:-0}" == 1 || "${MARL_VALIDATE_CLUSTER:-0}" == 1 ]]; then
  validate_args=(--cluster "$ATTEMPT_ROOT" --transfers "${MARL_RAY_TRANSFERS:-0}"
    --input maps/circle_map/circle_map.yaml)
  if [[ "${MARL_HOMOGENEOUS_GPUS:-0}" == 1 ]]; then validate_args+=(--homogeneous-gpus); fi
  if [[ -n "$SWEEP_SPEC" ]]; then validate_args+=(--input "$SWEEP_SPEC"); fi
  IFS=: read -ra validation_inputs <<< "${MARL_VALIDATION_INPUTS:-}"
  for input in "${validation_inputs[@]}"; do validate_args+=(--input "$input"); done
  run_on "$HEAD" "$python_exec" scripts/hpc/validate_cluster.py "${validate_args[@]}"     > "$ATTEMPT_ROOT/validation.log" 2>&1 &
  pending_step="$!"
  wait "$pending_step"
  pending_step=""
  if [[ "${MARL_VALIDATE_ONLY:-0}" == 1 ]]; then exit 0; fi
fi
if [[ "$PROFILE_GPU_MONITOR" == 1 ]]; then
  for ((i=0; i<NODE_COUNT; i++)); do
    run_on "${NODES[i]}" "$python_exec" scripts/hpc/validate_cluster.py       --monitor "$ATTEMPT_ROOT/usage_${i}.csv" --metrics-port "$METRICS_PORT"       > "$ATTEMPT_ROOT/monitor_${i}.log" 2>&1 &
    steps+=("$!")
  done
fi
printf 'ray_launch_to_driver_seconds\t%s\n' "$(( $(date +%s) - ray_started ))" >> "$ATTEMPT_ROOT/allocation_timing.tsv"

run_on "$HEAD" "$python_exec" -u scripts/ray_tune_trials.py "$@" \
  > "$ATTEMPT_ROOT/driver.log" 2>&1 &
driver_step="$!"
pending_step="$driver_step"
echo "Driver log: $ATTEMPT_ROOT/driver.log"
wait "$pending_step"
pending_step=""
driver_step=""
if [[ -n "${PIPELINE_ROOT:-}" ]]; then pipeline_action finish; fi
if (( 10#$HOLD_SECONDS > 0 )); then
  sleep "$(( 10#$HOLD_SECONDS ))" &
  pending_step="$!"
  wait "$pending_step"
  pending_step=""
fi
