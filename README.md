# Circle-track PPO on HPC

MSIM 815 · Fall 2026 · Aaron Hooper

Train a TorchRL PPO policy to drive one lap of the F1TENTH circle track. The experiments keep CPU experience collection and vary collector layout and learner placement. Slurm allocates resources, and Ray Tune schedules independent PPO trials for ensemble experiments. Each trial optimizes its own model.

## A. Prepare the runtime

Use a clean checkout of the experiment revision on a Linux amd64 build host with internet access. The image pins Python 3.13.5, PyTorch 2.14.1+cu126, CUDA 12.6, TorchRL 0.14.1, TensorDict 0.14.3, and Ray 2.60.1. The build installs the application dependencies and records the Python and Debian inventories in `/opt/hpc/inventory`. See [LICENSE](LICENSE).

~~~bash
for runtime in docker podman apptainer singularity; do command -v "$runtime" || true; done
test -z "$(git status --porcelain)"
REV=$(git rev-parse HEAD)
mkdir -p artifacts
git archive "$REV" | docker build --platform linux/amd64 --build-arg REVISION="$REV" -t "hpc-ppo:$REV" -
docker image inspect "hpc-ppo:$REV" --format '{{.Id}} {{index .Config.Labels "org.opencontainers.image.revision"}}'
docker save -o "artifacts/hpc-ppo-$REV.tar" "hpc-ppo:$REV"
apptainer build "artifacts/hpc-ppo-$REV.sif" "docker-archive:artifacts/hpc-ppo-$REV.tar"
(cd artifacts && sha256sum "hpc-ppo-$REV.sif" > "hpc-ppo-$REV.sif.sha256")
MARL_RUNTIME=docker HPC_DOCKER_IMAGE="hpc-ppo:$REV" bash scripts/hpc/runtime.sh python run.py --help
~~~

On the cluster, use the same revision and place the SIF and checksum in `artifacts/` on a shared filesystem. All nodes use the same SIF. The launcher verifies the source revision and hashes the SIF on each allocated node. Apptainer uses the host NVIDIA driver with `--nv` on GPU steps. Run as your own user. The application image and input mounts are read-only, while outputs and checkpoints are writable. Ray and application caches use node-local scratch. Training uses local inputs, with W&B disabled by default.

~~~bash
REV=$(git rev-parse HEAD)
IMAGE_DIR="$PWD/artifacts"
(cd "$IMAGE_DIR" && sha256sum -c "hpc-ppo-$REV.sif.sha256")
export MARL_RUNTIME=apptainer
export MARL_SIF="$IMAGE_DIR/hpc-ppo-$REV.sif"
export MARL_CONTAINER_DIGEST="sha256:$(awk 'NR==1 {print $1}' "$MARL_SIF.sha256")"
test "$(bash scripts/hpc/runtime.sh cat /opt/hpc/.marl-revision)" = "$REV"
bash scripts/hpc/runtime.sh python run.py --help
~~~

The runtime mounts the checkout's maps and uses the baked Hydra configs. Optional `MARL_MAPS` and `HPC_CONFIGS` mounts supply alternate inputs. Matrix preflight and each trainer check the resolved workload and map hashes. Use `HPC_OUTPUTS` with a matching matrix `--output-root` to write to a different shared output location.

For a native CPU smoke test, activate a Python 3.12 or 3.13 environment and install with `python -m pip install -r requirements.txt`. Use a compatible PyTorch wheel for the host. Run a short training without a scheduler or GPU.

~~~bash
MARL_RUNTIME=native CUDA_VISIBLE_DEVICES= bash scripts/hpc/runtime.sh python run.py \
  --scenario scenarios/ppo_serial_profile.yaml --total-steps 2048 --no-render \
  --output-dir outputs/local-smoke algorithm.params.n_steps=512 \
  algorithm.params.frames_per_batch=256 algorithm.params.batch_size=128 algorithm.params.n_epochs=2
~~~

## B. Validate the cluster

Set your scheduler parameters before running stages B through E. Wahab users can set `PARTITION=gpu` when that partition is available. The launcher checks memory limits and free `/dev/shm`, declares Ray CPU, GPU, memory, and object-store resources explicitly, and keeps object spilling on node-local scratch. Use `MARL_RAY_OBJECT_MIB`, `MARL_RAY_SYSTEM_MIB`, `HPC_WORKER_MEMORY_MIB`, and `HPC_TRAINER_MEMORY_MIB` to tune the memory reservations. Set `MARL_RAY_PORT_BASE` and `MARL_RAY_WORKER_PORTS` to adapt to site port ranges.

~~~bash
: "${PARTITION:?Set PARTITION to your Slurm partition}"
SLURM_OPTS=(--partition "$PARTITION" --mem 64G)
MATRIX_OPTS=("${SLURM_OPTS[@]}")
if [[ -n "${ACCOUNT:-}" ]]; then SLURM_OPTS+=(--account "$ACCOUNT"); MATRIX_OPTS+=(--account "$ACCOUNT"); fi
if [[ -n "${QOS:-}" ]]; then SLURM_OPTS+=(--qos "$QOS"); MATRIX_OPTS+=(--qos "$QOS"); fi
mkdir -p outputs/validate

validate_allocation() {
  local nodes="$1" tag="$2" transfers="${3:-0}" nccl="${4:-0}"
  MARL_VALIDATE_ONLY=1 MARL_RAY_TRANSFERS="$transfers" MARL_VALIDATE_NCCL="$nccl" \
    RAY_TUNE_JOB_ROOT="$PWD/outputs/validate/$tag" \
    sbatch --parsable "${SLURM_OPTS[@]}" --nodes="$nodes" --ntasks="$nodes" --ntasks-per-node=1 \
      --cpus-per-task=24 --gres=gpu:1 --output="$PWD/outputs/validate/%x-%j.log" scripts/hpc/ray_tune.sbatch
}

GPU_JOB=$(validate_allocation 1 gpu1)
RAY_JOB=$(validate_allocation 2 ray2 5)
# Optional, after both validation allocations pass
NCCL_JOB=$(validate_allocation 2 nccl2 0 1)
~~~

For a typed GPU request, change the Slurm `--gres` value and pass `--gpu-type` to matrix commands. The two-node validation checks shared inputs, CPU affinity, device-local CUDA operations, and Ray object transfers in both directions. Results are in `outputs/validate/*/attempts/`. The optional two-rank NCCL all-reduce checks GPU communication independently of the training jobs.

## C. Run smoke experiments

`--plan-only` generates the manifest without importing the runtime. `--dry-run` checks every resolved workload and records its preflight identity. `--submit` repeats preflight and submits all feasible profiles. Use a unique tag per invocation. Run the reporting commands in stage F after completion.

~~~bash
python3 scripts/hpc/submit_ppo_matrix.py "${MATRIX_OPTS[@]}" --suite smoke --plan-only --tag smoke-plan
python3 scripts/hpc/submit_ppo_matrix.py "${MATRIX_OPTS[@]}" --suite smoke --dry-run --tag smoke-preflight
python3 scripts/hpc/submit_ppo_matrix.py "${MATRIX_OPTS[@]}" --suite smoke --submit --tag smoke
~~~

## D. Run primary experiments

~~~bash
python3 scripts/hpc/submit_ppo_matrix.py "${MATRIX_OPTS[@]}" --suite core --dry-run --tag core-preflight
python3 scripts/hpc/submit_ppo_matrix.py "${MATRIX_OPTS[@]}" --suite core --submit --tag core
~~~

The core suite runs serial CPU and CUDA plans without Ray or collector subprocesses. The multicore and hybrid modes use matched collector counts. The multi-GPU mode runs four fixed-seed trials across one, two, and four GPUs. Each trial uses two collectors with eight environments each, four supporting CPUs, and one GPU. Four simultaneous trials reserve 24 of 32 logical CPUs, leaving eight logical CPUs unreserved. Ray reservations govern scheduling. Trial subprocesses inherit the Slurm step CPU mask and Ray-assigned GPU visibility, so supporting processes and trials can share physical cores within the allocation. Thread pools use one thread per trainer and collector.

Strong scaling fixes the same four seeds across 1, 2, and 4 nodes. Weak scaling adds one trial per node using nested seed sets. Both allocate 24 CPUs and one GPU per node. In a single invocation the four-node profile is reused. To run individual subsets, use the following commands in place of the core submission as needed.

~~~bash
python3 scripts/hpc/submit_ppo_matrix.py "${MATRIX_OPTS[@]}" --mode serial --mode multicore --mode hybrid --submit --tag single-node
python3 scripts/hpc/submit_ppo_matrix.py "${MATRIX_OPTS[@]}" --mode multigpu --gpu-counts 1,2,4 --submit --tag multigpu
python3 scripts/hpc/submit_ppo_matrix.py "${MATRIX_OPTS[@]}" --mode strong --nodes 1,2,4 --submit --tag strong
python3 scripts/hpc/submit_ppo_matrix.py "${MATRIX_OPTS[@]}" --mode weak --nodes 1,2,4 --submit --tag weak
~~~

Use `--nodes 1,2,3` and `--gpu-counts 1,2` on smaller allocations. The full suite adds environment density, fixed-environment collector layouts, and Ray transfers. `--mode combined --nodes 1,2 --gpu-counts 1,2` plans the combined scaling comparison at two GPUs per node. To add the default combined comparison to the full suite, pass `--combined`.

| Generated suite | Allocations | PPO trials | Training decisions | CPUs/node | GPUs/node | Largest node count |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| Smoke | 11 | 15 | 30,720 | 1, 8, 16 | 1, 2 | 2 |
| Core | 20 | 39 | 10,223,616 | 1, 24, 32 | 1, 2, 4 | 4 |
| Full | 93 | 147 | 38,535,168 | 1, 24, 32 | 0, 1, 2, 4 | 4 |
| Full with combined | 111 | 375 | 98,304,000 | 1, 24, 32 | 0, 1, 2, 4 | 4 |

These are default matrix plans. Full includes three transfer-only allocations and uses three repetitions per profile. The short core and full profiles use 262,144 decisions in eight PPO updates at a constant learning rate. Smoke uses 2,048 decisions in four updates. The profiles use the backbone's circle track, dynamics, task, and PPO model. Use the production-matched profile below to measure performance at the backbone batch sizes and schedule.

## E. Profile, train, and evaluate the backbone

First compare collector layouts at production batch sizes. This command runs two 409,600-decision updates on the 15,155,200-decision learning-rate schedule. The training profile keeps the backbone checkpoint, selection, and logging settings. Two updates finish before the first scheduled selection evaluation. Use `--profiling cuda-sync` when you need synchronized CUDA stage timings.

~~~bash
python3 scripts/hpc/submit_ppo_matrix.py "${MATRIX_OPTS[@]}" --mode hybrid --collectors 2,4,8,16 --envs-per-worker 8 \
  --production-updates 2 --profiling stages --submit --tag stages
~~~

The production default is 16 collectors × 8 environments. Set `WORKERS` and `ENVS` to your measured layout. The production budget is 15,155,200 decisions over 37 updates, with a 4,096-decision collection batch, 1,024-sample minibatches, 10 epochs, CPU collection, and a CUDA learner. The learning rate decays linearly from 0.001 to 0.0001. Add `--schedule-steps 120000000` to retain the historical learning-rate horizon.

~~~bash
WORKERS=16
ENVS=8
python3 scripts/hpc/submit_ppo_matrix.py "${MATRIX_OPTS[@]}" --mode backbone --workers "$WORKERS" --envs-per-worker "$ENVS" \
  --walltime 24:00:00 --submit --tag backbone
~~~

The run saves `latest.pt` every 819,200 decisions and `final.pt` on completion. Every 2,048,000 decisions it evaluates the current model on 20 races from seed 10042 and saves `best.pt` when selection improves. The matrix evaluates the selected checkpoint on 100 races from seed 20042, using `final.pt` if selection produced no checkpoint. To repeat final evaluation, run this command in an allocated GPU shell on the same runtime.

~~~bash
RUN="$PWD/outputs/hpc_matrix/backbone/runs/backbone_r1/trial_runs/s42"
bash scripts/hpc/runtime.sh python run.py --scenario scenarios/ppo_backbone.yaml \
  --eval --eval-protocol final --checkpoint "$RUN" --output-dir "$RUN/manual_evaluation"
~~~

Once the interrupted allocation has stopped, recover a matrix run by rerunning its exact `command` field in `jobs.tsv` with `RESTORE=1`. Use the original revision, image, spec, and output directory. For a direct trainer run, repeat its original command with `--resume /absolute/path/to/run`. Recovery restores the training and optimizer state at an update boundary and restarts episodes at the training seed.

## F. Monitor and report

Use the submitted manifest to find the Slurm job ID. This example monitors the first backbone allocation.

~~~bash
MANIFEST="$PWD/outputs/hpc_matrix/backbone/jobs.tsv"
JOB_ID=$(awk -F '\t' 'NR==2 {print $3}' "$MANIFEST")
squeue -j "$JOB_ID"
sacct -j "$JOB_ID" --format=JobID,State,Elapsed,AllocCPUS,AllocTRES,MaxRSS
tail -f "$PWD/outputs/hpc_matrix/backbone/hpc-ppo-$JOB_ID.log"
~~~

After completion, collect accounting on the Slurm host and use the runtime to aggregate and plot the data.

~~~bash
for tag in smoke core stages backbone; do
  MANIFEST="$PWD/outputs/hpc_matrix/$tag/jobs.tsv"
  python3 scripts/hpc/summarize_ppo_matrix.py "$MANIFEST" --collect-accounting
  bash scripts/hpc/runtime.sh python scripts/hpc/summarize_ppo_matrix.py "$MANIFEST" --figures
done
~~~

Copy the full tagged output directory to analyze it on a workstation. Run the summarizer with `--figures` using native Python with the HPC dependencies. The copied `slurm_accounting.psv` supplies queue and allocation timing, allocated resources, exit state, and the largest step MaxRSS sample. When accounting is unavailable, run the summarizer directly to use the recorded allocation or batch timings. Each report also retains Ray startup, ensemble makespan, native trainer time, steady-state timing, and utilization samples from `runs/*/attempts/`.

The figures cover scaling, allocated-resource rates, observed CPU and GPU utilization, training stages for profiled runs, and backbone learning curves. Ensemble throughput divides completed decisions by ensemble makespan. Strong and multi-GPU speedup use `T1/Tp` and efficiency uses `T1/(p*Tp)`. Weak efficiency uses `T1/Tp` with proportional trial counts. Resource rates use scheduler allocation time and allocated CPU or GPU counts when available. Failed, incomplete, and recovered allocations appear in the reports. Scaling uses complete first attempts with matching hardware, software, seeds, and workload counters.
