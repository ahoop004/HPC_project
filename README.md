# Circle-track PPO on HPC

MSIM 815 · Fall 2026 · Aaron Hooper

Train one policy from scratch to drive a simulated F1TENTH car around one lap of `circle_map`. The application keeps the vehicle model, LiDAR, randomized spawn and Gaussian training grip, reward, and TorchRL PPO from the copied research implementation. The class experiments measure how simulation and learner placement affect execution time and how independent PPO runs scale across GPUs and nodes.

- TorchRL runs simulation sequentially or in synchronous CPU collector processes, with optional batching of environments inside each process.
- PyTorch runs the PPO update on a CPU or CUDA device. Experience collection uses CPUs in every benchmark.
- Slurm allocates hardware. For ensemble benchmarks, it launches one Ray node per host. Ray Tune assigns each independent PPO model one GPU or CPUs and schedules another trial when a slot opens. Ensemble scaling measures completed decisions across those models.

The Python entry point is `run.py`. Hydra presets are in `scenarios/` and `configs/`, the circle-track bundle is in `maps/circle_map/`, and runtime, Slurm, validation, matrix, and reporting tools are in `scripts/hpc/`. The destination snapshot originated in `marl_race` and was imported in this repository's commit `a4ac1ac`. See [LICENSE](LICENSE).

## Build and verify the runtime

Use a Linux amd64 build host with internet access for the build. The runtime pins Python 3.13.5, PyTorch 2.14.1+cu126, CUDA 12.6, TorchRL 0.14.1, TensorDict 0.14.3, and Ray 2.60.1. The image includes optional W&B and rendering dependencies. `/opt/hpc/inventory` contains the Python inventory, Debian package list, and dependency lock. Package licenses remain in their installed locations.

~~~bash
REV=$(git rev-parse HEAD)
git archive "$REV" | docker build --platform linux/amd64 --build-arg REVISION="$REV" -t "hpc-ppo:$REV" -
docker image inspect "hpc-ppo:$REV" --format '{{.Id}} {{index .Config.Labels "org.opencontainers.image.revision"}}'
docker save -o "hpc-ppo-$REV.tar" "hpc-ppo:$REV"
apptainer build "hpc-ppo-$REV.sif" "docker-archive:hpc-ppo-$REV.tar"
sha256sum "hpc-ppo-$REV.sif" > "hpc-ppo-$REV.sif.sha256"
sha256sum -c "hpc-ppo-$REV.sif.sha256"
~~~

The launcher checks that the image revision matches the destination checkout. Copy the SIF and checksum to a filesystem shared by all allocated hosts. An NVIDIA host driver compatible with CUDA 12.6 is required for GPU execution. Apptainer passes host drivers via `--nv` in GPU steps. The SIF root is read-only, and local Docker validation uses `--read-only` and the calling UID/GID. The wrapper mounts maps and Hydra configs read-only, persistent outputs read-write, and node-local scratch for temporary files, caches, and Ray spilling. Set `MARL_MAPS`, `HPC_CONFIGS`, or `HPC_OUTPUTS` to override the corresponding host paths. Use `MARL_SHARED_ROOTS` for additional shared directories such as external experiment specs. Execution uses installed packages and local data. W&B is disabled by default and uses offline mode when enabled with `--wandb`.

~~~bash
export MARL_RUNTIME=apptainer
export MARL_SIF="$PWD/hpc-ppo-$(git rev-parse HEAD).sif"
export MARL_CONTAINER_DIGEST="sha256:$(sha256sum "$MARL_SIF" | awk '{print $1}')"
bash scripts/hpc/runtime.sh python run.py --help
MARL_APPTAINER_NV=1 bash scripts/hpc/runtime.sh python -c 'import torch; print(torch.ones(1, device="cuda"))'
MARL_RUNTIME=docker HPC_DOCKER_IMAGE="hpc-ppo:$(git rev-parse HEAD)" \
  bash scripts/hpc/runtime.sh python run.py --help
~~~

For native development, activate a Python 3.12 or 3.13 environment and run `python -m pip install -r requirements.txt`. Use a compatible PyTorch wheel for the host. Add `.[wandb]` or `.[render]` if needed. Run a short local CPU smoke test with:

~~~bash
MARL_RUNTIME=native bash scripts/hpc/runtime.sh python run.py \
  --scenario scenarios/ppo_serial_profile.yaml --total-steps 2048 \
  --output-dir outputs/local-smoke algorithm.params.n_steps=512 \
  algorithm.params.frames_per_batch=256 algorithm.params.batch_size=128 algorithm.params.n_epochs=2
~~~

## Validate the allocation

Set `PARTITION` to a partition available to you. The commands use `gpu` as an example on Wahab. Supply account, QoS, memory, GPU type, or alternate resources through `sbatch` options or the matrix CLI. Default planning uses up to 32 CPUs and four GPUs per node. Reserve memory for Ray, collector buffers, and learner rollouts. The launcher checks job cgroup limits and available `/dev/shm`, reserves space for collectors, and keeps Ray spilling on node-local scratch. Set `HPC_WORKER_MEMORY_MIB` and `HPC_TRAINER_MEMORY_MIB` to refine the per-process memory estimates using measurements from your nodes. `MARL_RAY_OBJECT_MIB`, `MARL_RAY_SYSTEM_MIB`, `MARL_RAY_PORT_BASE`, and `MARL_RAY_WORKER_PORTS` tune Ray's resource and port reservations. The cluster uses a per-allocation Ray token that the launcher removes on cleanup.

~~~bash
export PARTITION=gpu
mkdir -p outputs/validate
bash scripts/hpc/runtime.sh python scripts/hpc/validate_cluster.py --local outputs/validate/local.json

MARL_VALIDATE_ONLY=1 MARL_RAY_TRANSFERS=5 RAY_TUNE_JOB_ROOT="$PWD/outputs/validate" \
  sbatch --partition="$PARTITION" --nodes=2 --ntasks-per-node=1 --cpus-per-task=24 \
  --gres=gpu:1 --mem=64G scripts/hpc/ray_tune.sbatch
~~~

Validation records node hardware, CPU affinity, memory, GPUs, software versions, and container identity. It checks declared resources, tasks and CUDA on allocated devices, access to the circle-track data and shared outputs, and the integrity of inter-node Ray objects. Transfer timings include Ray scheduling, transport, and content verification. Use `MARL_VALIDATE_NCCL=1` on the validation command for an optional two-rank NCCL all-reduce across distinct GPUs.

## Plan and run the experiments

`--plan-only` writes the matrix and commands. `--dry-run` also resolves the workload in the selected runtime and fingerprints its inputs and software. `--submit` explicitly submits jobs. Run it from a clean checkout with the image and runtime variables above. Give each plan or submission a unique tag.

~~~bash
python3 scripts/hpc/submit_ppo_matrix.py --suite smoke --dry-run --partition "$PARTITION" --mem 64G --tag smoke-plan
python3 scripts/hpc/submit_ppo_matrix.py --suite smoke --submit --partition "$PARTITION" --mem 64G --tag smoke
python3 scripts/hpc/submit_ppo_matrix.py --suite core --submit --partition "$PARTITION" --mem 64G --tag core

python3 scripts/hpc/submit_ppo_matrix.py --mode strong --nodes 1,2,4 --submit --partition "$PARTITION" --mem 64G --tag strong
python3 scripts/hpc/submit_ppo_matrix.py --mode weak --nodes 1,2,4 --submit --partition "$PARTITION" --mem 64G --tag weak
~~~

Pass both `--mode strong --mode weak` in one invocation to reuse the identical four-node allocation. Use `--nodes 1,2,3` if four nodes are unavailable. The strong case fixes four seeds and 24 CPUs with one GPU per node. Weak scaling grows the same seed sets one trial per node. Single-node `multigpu` schedules four trials on one, two, or four GPUs with four collectors, eight environments per collector, and eight reserved CPUs per trial. `--learner cpu` selects CPU-only execution for supported modes. The full suite adds `density`, `layout`, and `transfers`. Add `--combined` or select `--mode combined` when the required GPUs are available.

The short performance profile runs 262,144 decisions in eight PPO updates with constant learning rate and one warm-up update. `--production-updates 2` profiles two full backbone-sized updates on a 15.1552M-decision schedule, with selection evaluation disabled. Use `--profiling stages` for stage attribution or `--profiling cuda-sync` for synchronized CUDA timing. Use `--repetitions` for independent allocations. Short runs measure performance and cannot establish convergence.

## Train and evaluate the backbone

Choose a collector layout after measuring single-node performance. The preset defaults to 16 collectors × 8 environments, 15,155,200 decisions over 37 updates, and a linear learning rate from 0.001 to 0.0001. The original schedule ran for 120M decisions. Use `--schedule-steps 120000000` with the backbone matrix or `experiment.schedule_steps=120000000` with `run.py` to keep that horizon under the shorter execution budget. The historical learning curve motivates the proposed budget, with gains around 7–8M decisions and steadier rewards around 13–15M.

~~~bash
python3 scripts/hpc/submit_ppo_matrix.py --mode backbone --workers 16 --envs-per-worker 8 \
  --submit --partition "$PARTITION" --mem 64G --walltime 24:00:00 --tag backbone
~~~

The backbone saves `latest.pt` at 819,200-decision boundaries and `final.pt` at completion. Selection evaluates every 2,048,000 decisions on 20 seeded races from 10042 and writes `best.pt` when the selection score improves. The matrix evaluates the selected model on 100 races from seed 20042 and uses `final.pt` if the run has no selected checkpoint. For a visual demonstration, run evaluation with `--render` in a native graphical session with the rendering extra installed.

~~~bash
RUN="$PWD/outputs/hpc_matrix/backbone/runs/backbone_r1/trial_runs/s42"
bash scripts/hpc/runtime.sh python run.py --scenario scenarios/ppo_backbone.yaml \
  --eval --eval-protocol final --checkpoint "$RUN" --output-dir "$RUN/manual_evaluation"
~~~

Recover a matrix job by rerunning its exact `jobs.tsv` command with `RESTORE=1` in place of `RESTORE=0`. Keep the spec, output path, runtime image, and revision. Direct training uses the original configuration and `--resume /absolute/path/to/run`. Recovery restores optimizer and schedule state at a completed update and starts new episodes. Keep recovered or retried allocations separate from scaling repetitions.

## Monitor and report

~~~bash
squeue -u "$USER"
sacct -j "$JOB_ID" --format=JobID,State,Elapsed,AllocCPUS,AllocTRES,MaxRSS
tail -f "outputs/hpc_matrix/core/hpc-ppo-$JOB_ID.log"
bash scripts/hpc/runtime.sh python scripts/hpc/summarize_ppo_matrix.py \
  "$PWD/outputs/hpc_matrix/core/jobs.tsv" --figures
bash scripts/hpc/runtime.sh python scripts/hpc/summarize_ppo_matrix.py \
  "$PWD/outputs/hpc_matrix/backbone/jobs.tsv" --figures
~~~

See `runs/*/attempts/` for node probes, Ray logs, timings, utilization samples, and failure details. The summarizer writes CSV, JSON, and PNG reports. Strong speedup is `T1/Tp`, strong efficiency is `T1/(p*Tp)`, and weak efficiency is `T1/Tp`. Ensemble throughput uses completed decisions over the allocation's trial makespan. Rates per CPU-hour and GPU-hour use allocated resources and allocation elapsed time. Statistics group independent allocations. Values from one allocation's trials are descriptive trial data. Scaling comparisons require matching hardware, software, seeds, and effective workloads, and exclude incomplete and recovered allocations.

Local development can exercise native CPU/CUDA and Ray. Slurm, multi-node transfer performance, multiple GPUs, and the course-scale runs require the target cluster. The optional NCCL check exercises communication independently of training.
