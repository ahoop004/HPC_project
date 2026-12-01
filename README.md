# MARL racing

Reinforcement learning experiments for racing.

Physics baseline for the F0–F2 geometry correction: `origin/multiNode` at
`7d65c76fadff9081ce59c4a42c7400b892adc92e`. Default dynamics remain
`combined_slip_st` v2 / MF6.1, RK4 with 0.001 s maximum substeps and a 0.05 s
simulation step (standalone simulator default: 0.01 s). Its chassis is 0.58 ×
0.31 m, with axles at +0.15875 / −0.17145 m; the legacy preset keeps its
0.32 × 0.225 m footprint and v1 dynamics. Run provenance records the independent
`vehicle_geometry_collision` behavior version (2); dynamics/configs are unchanged.

## Local PPO and MAPPO

Run these commands from the repository in the project’s Python environment.
Add `--set execution.params.device=cpu` for CPU learning, or
`--set execution.params.device=cuda` for GPU learning. Add `--resolve-config`
to inspect a scenario and its overrides before training.

```bash
# Solo PPO pretraining
python run.py --scenario scenarios/ppo_lap_completion_pretrain.yaml \
  --output-dir outputs/pretrain

# PPO full fine-tuning on the transfer map set
python run.py --scenario scenarios/ppo_lap_completion_transfer.yaml \
  --checkpoint outputs/pretrain/best.pt --output-dir outputs/transfer

# MAPPO from scratch
python run.py --scenario scenarios/mappo_2v2_completion_scratch.yaml \
  --output-dir outputs/mappo_scratch

# MAPPO transfer with per-agent LoRA
python run.py --scenario scenarios/mappo_2v2_completion_lora.yaml \
  --pretrained-actor outputs/pretrain/best.pt --output-dir outputs/mappo_lora
```

Use `ppo_lap_completion_transfer_3lap.yaml` for the three-lap transfer preset.
Use `mappo_2v2_completion_pretrained.yaml` or
`mappo_2v2_completion_pretrained_shared.yaml` with `--pretrained-actor` to
fine-tune independent actors or a shared actor. The historical PPO baseline
uses `ppo_historical_reproduction.yaml` and stops after 12.288M decisions on
the original 120M-decision learning-rate schedule.

Use `--resume RUN_DIR` to continue from `latest.pt`. For checkpoint evaluation,
pass `--eval --eval-protocol final --checkpoint RUN_DIR` with the training
scenario and its task overrides. Evaluation prefers `best.pt` and falls back
to `final.pt` for completed runs without a selection checkpoint. The selection
and final protocols use the scenario’s configured maps and seeds.

### Matched hierarchical composition controls

CL-B is the learned K5 categorical control. The matched K20 control is
`scripts/sweeps/hierarchical_categorical_k20.yaml` and requests 38 CPUs and one GPU.

For a nonlearned composition baseline, use the composition scenario and omit
`--checkpoint`. The evaluator loads the pinned adapter bank.

```bash
python run.py --scenario scenarios/ppo_hierarchical_composition.yaml \
  --eval --eval-protocol selection --output-dir outputs/composition_uniform_k20 \
  --set composition_schedule=k20 --set hierarchical.selector.type=uniform_all
```

Use `uniform_specialists` for equal specialist weights with a zero base coefficient.
Use `random_composition` with any H2 `composition_distribution` preset to sample
from its initial distribution. For `fixed_composition`, name every skill with
`--set '++hierarchical.selector.coefficients={base:1,straight:0,sweeper:0,hairpin:0,chicane:0,s_curve:0}'`.
This example drives the base alone under the default Dirichlet preset. Independent
positive and signed presets require a zero base slot. Select fixed weights using
the selection protocol, then use the chosen weights for final evaluation.

For learned H2 inference, use the checkpoint's training scenario, composition
distribution, and decision interval. This example uses a Dirichlet K20 checkpoint.

```bash
python run.py --scenario scenarios/ppo_hierarchical_composition.yaml \
  --eval --eval-protocol selection --checkpoint "$H2_CHECKPOINT" \
  --output-dir outputs/h2_mc8_selection --set composition_schedule=k20 \
  --set hierarchical.composition.inference_strategy=monte_carlo \
  --set hierarchical.composition.inference_samples=8
```

Under `hierarchical.composition`, use `inference_strategy=representative` (the
default), `stochastic`, or `monte_carlo`. For Monte Carlo use
`inference_samples=8`, `32`, or `128`. For representative inference try
`inference_top_k=1` or `2`. For logistic-normal checkpoints try
`inference_temperature=0.5` or `2.0`. Give each run its own output directory. Use
selection maps to choose settings and `--eval-protocol final` for the chosen
settings or planned final comparisons.

```bash
PYTHONPATH=src python -m hierarchical.reporting outputs/h2_*_selection/evaluation_report.json \
  --output outputs/h2_inference_comparison
```

On a Ray allocation that fits the selected sweep, append
`--training-seeds 42,43,44` to replicate its configuration. For example, use
`hierarchical_continual_b.yaml` for H1 K5 or `hierarchical_composition_b.yaml`
for H2 K20. Use `hierarchical_categorical_k20.yaml` for the matched H1 K20
control. The default experiment IDs are suffixed with the seed list. Repeat the
same seed list when restoring. Add more comma-separated seeds to expand the set.

```bash
python scripts/ray_tune_trials.py --sweep-spec scripts/sweeps/hierarchical_composition_b.yaml \
  --training-seeds 42,43,44 --trial-timeout 0
PYTHONPATH=src python -m hierarchical.reporting --multi-seed \
  outputs/ray_tune_hierarchical-composition-b-seeds-42-43-44/results.json \
  --output outputs/h2_seed_summary
```

Pass Ray `results.json` files to include trial outcomes in the report, or pass
native `continual_results.json` files directly. The summary uses one observation
per completed training seed and keeps the individual seed values in a separate CSV.

### H3 action-space composition

Use `--action-mixture` with an existing H2 sweep to run its matched H3 arm.
H3 gets its own `hierarchical-action-mixture-*` experiment IDs, output directories,
and W&B group. Repeat the flag and any `--training-seeds` when restoring.

| Distribution | K5 sweep suffix | K20 sweep suffix |
| --- | --- | --- |
| Dirichlet | `a` (H3-A) | `b` (H3-B) |
| Logistic-normal | `c` (H3-C) | `d` (H3-D) |
| Positive Gaussian | `e` (H3-E) | `f` (H3-F) |
| Signed Gaussian | `g` (H3-G) | `h` (H3-H) |

```bash
python scripts/ray_tune_trials.py --sweep-spec scripts/sweeps/hierarchical_composition_a.yaml \
  --action-mixture --trial-timeout 0
python scripts/ray_tune_trials.py --sweep-spec scripts/sweeps/hierarchical_composition_b.yaml \
  --action-mixture --trial-timeout 0 --training-seeds 42,43,44
```

For checkpoint or baseline evaluation, add `--set hierarchical.composition.backend=action_mixture`
to the corresponding command above and choose an H3 output directory. For a
checkpoint, match its distribution and interval. The following examples
evaluate a learned logistic-normal K20 checkpoint and a Dirichlet K5 baseline.

```bash
python run.py --scenario scenarios/ppo_hierarchical_composition.yaml \
  --eval --eval-protocol selection --checkpoint "$H3_CHECKPOINT" \
  --output-dir outputs/h3_logistic_k20_selection --set composition_schedule=k20 \
  --set composition_distribution=logistic_normal --set hierarchical.composition.backend=action_mixture
python run.py --scenario scenarios/ppo_hierarchical_composition.yaml \
  --eval --eval-protocol selection --output-dir outputs/h3_uniform_k5_selection \
  --set composition_schedule=k5 --set hierarchical.composition.backend=action_mixture \
  --set hierarchical.selector.type=uniform_all
```

H3 evaluates each active policy at the current LL observation. Dense convex
or residual coefficients typically require six policy evaluations per LL
decision. Convex composition evaluates only policies with nonzero coefficients.
Residual action composition evaluates the base plus specialists with nonzero
coefficients. The individual policies use more bank tensor storage than H2's
shared base and LoRA factors. Clipping fraction counts LL decisions where either
control is clipped. Mean pre-clipping excess averages the largest component
overshoot per decision, including zeros. Layer influence sampling uses the shared
residual backend.

### H4 layer-wise LoRA composition

Add `--layerwise` to an H2 sweep to run its matched H4 arm.
Use suffixes `a` and `b` for Dirichlet, `c` and `d` for logistic-normal, `e` and
`f` for positive Gaussian, or `g` and `h` for signed Gaussian. The first suffix
in each pair uses K5 and the second uses K20. Outputs and W&B runs use the
`hierarchical-layerwise` prefix.
Repeat `--layerwise` and the same `--training-seeds` when restoring.

```bash
python scripts/ray_tune_trials.py --sweep-spec scripts/sweeps/hierarchical_composition_a.yaml \
  --layerwise --trial-timeout 0
python scripts/ray_tune_trials.py --sweep-spec scripts/sweeps/hierarchical_composition_b.yaml \
  --layerwise --trial-timeout 0 --training-seeds 42,43,44
```

The default granularity is `global`. For H4 evaluation, set
`++hierarchical.composition.granularity=layerwise` and use the checkpoint's
distribution and decision interval. All inference options above apply per layer
where relevant, including top-k selection and logistic-normal temperature.
Layer-wise Dirichlet uses a separate simplex for each adapted layer.

```bash
python run.py --scenario scenarios/ppo_hierarchical_composition.yaml \
  --eval --eval-protocol selection --checkpoint "$H4_CHECKPOINT" \
  --output-dir outputs/h4_dirichlet_k20_selection --set composition_schedule=k20 \
  --set composition_distribution=dirichlet --set '++hierarchical.composition.granularity=layerwise'
python run.py --scenario scenarios/ppo_hierarchical_composition.yaml \
  --eval --eval-protocol selection --output-dir outputs/h4_uniform_k5_selection \
  --set composition_distribution=dirichlet --set '++hierarchical.composition.granularity=layerwise' \
  --set hierarchical.selector.type=uniform_all
```

Uniform and fixed controls broadcast skill weights across layers. A fixed
control can also map each adapted layer name to a complete skill-weight map
under `hierarchical.selector.coefficients`. Random controls draw independently
for each layer. For layer-wise runs, the dwell feature tracks changes in the
skill with the highest mean absolute coefficient across layers, with ties
resolved in manifest order. Reports show dominant routing for each layer and
measure disagreement as the mean pairwise L1 distance between layer coefficient vectors.

### H5 learned decision intervals

Use `--adaptive-duration` with any H2 composition sweep, or combine it with
`--action-mixture` for adaptive H3 or `--layerwise` for adaptive H4. For
categorical routing, use `hierarchical_categorical_k20.yaml` or the K5
`hierarchical_continual_b.yaml` control. Each run inherits its control's
collection and PPO batching schedule and chooses a macro duration from
`[1,5,10,20,40]` in low-level decisions. Experiment IDs and W&B groups
distinguish the routing architecture. Repeat the flags and any training
seed list when restoring.

```bash
python scripts/ray_tune_trials.py --sweep-spec scripts/sweeps/hierarchical_composition_d.yaml \
  --adaptive-duration --trial-timeout 0 --training-seeds 42,43,44

python run.py --scenario scenarios/ppo_hierarchical_composition.yaml \
  --eval --eval-protocol selection --checkpoint "$H5_CHECKPOINT" \
  --output-dir outputs/h5_d_selection --set composition_schedule=k20 \
  --set composition_distribution=logistic_normal --set '++hierarchical.duration_mode=learned'
```

For adaptive H3 and H4 checkpoints, also select the matching backend or
granularity. For the categorical K20 checkpoint, use
`scenarios/ppo_hierarchical_continual_k20.yaml` with
`++hierarchical.duration_mode=learned`. Use the checkpoint's ordered
`hierarchical.duration_choices` list when it differs from the default.
Representative and Monte Carlo composition inference use the duration mode.
Stochastic inference samples the routing action and duration. Categorical
routing supports representative and stochastic inference. Top-k applies to
continuous coefficients, and temperature applies to logistic-normal. Training and
reports use executed low-level decisions for budgets, rewards and discounts.
The duration histograms count macro decisions. Execution and geometry
utilization count actual low-level decisions attributed to the requested choice.

### H6a high-level decision cost

Set `--decision-cost` on a matched hierarchical sweep. A nonzero value gets
its own experiment ID, output root and W&B group. The flag combines with
`--adaptive-duration`, `--action-mixture`, `--layerwise` and `--training-seeds`
where supported by the base sweep. Repeat the same flags on restoration. A
cost of zero uses the original experiment ID. Costs such as `0.0001`,
`0.0005` and `0.001` are provisional trial values.

```bash
python scripts/ray_tune_trials.py --sweep-spec scripts/sweeps/hierarchical_composition_d.yaml \
  --decision-cost 0.0005 --training-seeds 42,43,44 --trial-timeout 0
python scripts/ray_tune_trials.py --sweep-spec scripts/sweeps/hierarchical_composition_d.yaml \
  --adaptive-duration --decision-cost 0.0005 --training-seeds 42,43,44 --trial-timeout 0

python run.py --scenario "$H6_RUN/resolved_config.yaml" \
  --eval --eval-protocol selection --checkpoint "$H6_RUN" \
  --output-dir outputs/h6_d_selection --set '++checkpoint.resume=null'
```

Use the native training output directory for `H6_RUN`. Its resolved
configuration carries the architecture and evaluation protocol for either
duration mode. Standalone evaluation inherits the checkpoint's cost when a
scenario leaves it unspecified. Set
`++hierarchical.regularization.decision_cost=0.0005` through `--set` to specify
the objective directly in a native run. Use physical racing metrics and raw
LL returns for comparisons across costs. Reserve the final protocol for
evaluation after selecting the cost.

Each executed macro subtracts the cost once from its internally discounted
LL reward sum. The cost is discounted globally by the number of LL decisions
before the macro. The existing `return_macro_discounted_sum` and both raw LL
returns continue to measure racing rewards. The `return_macro_regularized_sum`
matches the reward summed by `episode/reward`, `training_return` and standalone
`mean_episode_reward`. Reports include positive cumulative cost, globally
discounted cost, cost per LL decision, and the globally discounted regularized
return. Decision rates per metre use positive forward centerline progress.
The same LL budget can produce different numbers of HL samples and PPO updates.

### H6b composition coefficient regularization

Set `--temporal-cost`, `--sparsity-cost`, or `--magnitude-cost` on a matched
learned continuous sweep. They default to zero and can be combined with each
other and with `--decision-cost`. Native runs accept the same weights under
`hierarchical.regularization`. The example weights below are illustrative.

```bash
python scripts/ray_tune_trials.py --sweep-spec scripts/sweeps/hierarchical_composition_d.yaml \
  --action-mixture --sparsity-cost 0.0005 --trial-timeout 0

python scripts/ray_tune_trials.py --sweep-spec scripts/sweeps/hierarchical_composition_d.yaml \
  --adaptive-duration --layerwise --training-seeds 42,43 --trial-timeout 0 \
  --decision-cost 0.0005 --temporal-cost 0.0005 --magnitude-cost 0.001
```

Temporal cost applies at macro start using the L1 change in executed
coefficients, including the base slot. It starts at zero after each reset.
Convex sparsity uses `1 - sum(c**2)` including the base. Independent-positive
and signed sparsity use the mean absolute specialist coefficient. These soft
incentives can encourage concentration or smaller coefficients. Magnitude uses
the mean squared specialist coefficient and measures coefficient size.
Layer-wise penalties average the per-layer values.

Sparsity and magnitude accrue across the actual LL decisions in the macro.
Each term is discounted within the macro and then globally from macro start.
Episode diagnostics under `regularization/` report unweighted penalty means,
undiscounted costs, internally discounted macro costs, globally discounted
costs and undiscounted cost per LL decision. H6a decision-cost fields retain
their original accounting. Use the H6a evaluation command with the H6b run
directory. Each unspecified evaluation weight inherits from the checkpoint,
and the report records the checkpoint's original training objective.

### H6c routing and duration entropy

`--routing-entropy-coef` and `--duration-entropy-coef` set the PPO entropy
weights independently. An omitted weight inherits `ent_coef`. An explicit
zero disables that bonus. Duration overrides require learned duration.
`--normalize-layer-entropy` divides the routing entropy used in the bonus by
the number of adapted layers. Native runs accept these settings under
`hierarchical.regularization`.

```bash
python scripts/ray_tune_trials.py --sweep-spec scripts/sweeps/hierarchical_categorical_k20.yaml \
  --adaptive-duration --routing-entropy-coef 0 --duration-entropy-coef 0.02 --trial-timeout 0

python scripts/ray_tune_trials.py --sweep-spec scripts/sweeps/hierarchical_composition_d.yaml \
  --adaptive-duration --layerwise --normalize-layer-entropy --training-seeds 42,43 \
  --routing-entropy-coef 0.015 --duration-entropy-coef 0 --trial-timeout 0
```

The example weights are illustrative. The entropy flags combine with the
existing reward cost flags and compatible routing options. Repeat the same
flags on restoration. `train/optimizer_entropy/` reports the entropy terms
and bonuses from the PPO minibatches. `train/entropy` retains raw policy
entropy, including duration for adaptive policies. Restore checks the
effective entropy objective. The H6a standalone evaluation command works
with the H6c run directory and preserves the training objective in checkpoint
provenance.

## Circle PPO pretraining for 20,000 episodes on HPC

`scenarios/ppo_circle_pretrain_20k.yaml` keeps the usual circle-track task,
network, PPO settings, 64 workers × 8 environments, CUDA learning, CPU collection,
and W&B logging. Its budget is 20,000 completed training episodes instead of
120M decisions. The linear learning-rate schedule follows the episode budget.
Parallel collection can finish a few additional episodes in its final batch.

Submit from the repository on the HPC login node:

```bash
sbatch --chdir="$PWD" scripts/hpc/ppo_circle_pretrain_20k.sbatch
```

The job uses the existing reserved partition, QoS, node, and container environment
from the other PPO launchers. Override Slurm resources at submission if required
by the cluster. Checkpoints and logs are saved in
`pretrained_models/circle_ppo_seed42_20k/`. On successful completion, the selected
`best.pt` is atomically copied to `pretrained_models/mlp_base_ppo_seed42_best.pt`.
The run's `final.pt` and resumable `latest.pt` remain in its directory.
The archived race and physics episode logs are available in Git at commit
`d7f5484`. To restore the historical logs for a resumed run, use
`git restore --source=d7f5484 -- pretrained_models/circle_ppo_seed42_20k/{race_metrics,physics_episodes}.jsonl`.

To recover the same run after a walltime limit or interruption:

```bash
RESUME=1 sbatch --export=ALL --chdir="$PWD" scripts/hpc/ppo_circle_pretrain_20k.sbatch
```

`REPO_DIR`, `ENV_PATH`, `CRUN`, and `RUN_DIR` may be overridden in the submission
environment. A fresh submission refuses to overwrite an existing run directory.

## Ray Tune sweeps

Run from a clean, reviewed checkout with Ray 2.60.1 (`ray[tune,default]`) in the
project’s Python environment. Add `--preflight-only` to validate the sweep on
CPU without starting Ray or training. A local cluster starts automatically. Set
`RAY_ADDRESS` to connect to an existing cluster with the same checkout,
environment, and shared output paths on its workers.

```bash
# Local CPU-only smoke sweep
CUDA_VISIBLE_DEVICES='' python scripts/ray_tune_trials.py \
  --sweep-spec scripts/sweeps/architectures_cpu_smoke.yaml

# Local GPU sweep (use 0 for one GPU, or 0,1 for two)
CUDA_VISIBLE_DEVICES=0,1 python scripts/ray_tune_trials.py \
  --sweep-spec scripts/sweeps/ppo_lr_smoke.yaml
```

Submit one Slurm task per node and set the CPUs available to each Ray node
with `--cpus-per-task`. Use a per-node GPU request such as `--gres=gpu:2`, or
omit the GPU request for a CPU-only sweep. These Wahab examples use the same
sweep as the local GPU example. Choose the partition, account and matching QoS
at submission. Set `VENV` for a shared Python environment and `CRUN` when using a
container wrapper. The launcher detects the existing Wahab wrapper when present.

```bash
# One node, two GPUs on the reserved partition
sbatch --partition=reserved-q1wang --account=q1wang --qos=q1wang --time=01:00:00 \
  --nodes=1 --ntasks-per-node=1 --cpus-per-task=16 --gres=gpu:2 \
  scripts/hpc/ray_tune.sbatch --sweep-spec scripts/sweeps/ppo_lr_smoke.yaml

# Two nodes, one GPU per node on the public partition
sbatch --partition=gpu --account=q1wang --qos=normal --time=01:00:00 \
  --nodes=2 --ntasks-per-node=1 --cpus-per-task=8 --gres=gpu:1 \
  scripts/hpc/ray_tune.sbatch --sweep-spec scripts/sweeps/ppo_lr_smoke.yaml
```

Tune schedules each trial on one node, up to the sweep’s `max_concurrent_trials`.
For the GPU example, one GPU runs trials sequentially and two GPUs can run two
trials at once when each has six CPUs available. Use `--trial-timeout 0` for
long runs that need to disable the per-attempt timeout. Slurm nodes must have
matching usable CPU and GPU counts. `attempts/<job-id>/allocation.tsv` records the
discovered layout and `gpu_*.csv` captures GPU utilization where available.
The profiling matrix requires its specified layouts.

To recover an interrupted sweep, repeat the command with `--restore`, the same
sweep and experiment ID, the original checkout revision, and the original
absolute output root (`--root` if customized). For Slurm, the `sbatch` resource
options can change as long as one node can fit a trial and any fixed layout is
satisfied. Resume uses the frozen trial configurations, checkpoints, and W&B IDs.

## PPO → MAPPO pipeline

Create the pipeline once from a clean checkout. Creation freezes the PPO and
MAPPO sweeps and verifies the PPO configuration. These commands use the project’s
Python environment from the repository.

```bash
PIPELINE="$PWD/outputs/ppo_mappo_pipeline/matched-run"
python scripts/ppo_mappo_pipeline.py --create --pipeline-id matched-run --root "$PIPELINE"

# Run locally or against an existing Ray cluster selected with RAY_ADDRESS.
python scripts/ppo_mappo_pipeline.py --run --root "$PIPELINE" --stage ppo
python scripts/ppo_mappo_pipeline.py --run --root "$PIPELINE" --stage mappo
```

Omit `--stage` to run all remaining stages locally. PPO needs 20 CPUs and one
GPU per trial. MAPPO needs 10 CPUs and one GPU per trial, and can run up to four
trials concurrently. Four trials on one node need at least 40 usable CPUs and
four GPUs. On one GPU, MAPPO runs its six trials in sequence. Each stage checks
its upstream artifacts before running.

For a Slurm dependency chain, set the resource options independently for each
stage. Use `--dry-run` in place of `--submit` to preview. Add `--stage ppo` or
`--stage mappo` to submit just that stage after its dependencies are verified.
On Wahab, run the same Python command through the project container, for example
`crun.python3 -p "$HOME/envs/marl-race" python3 scripts/ppo_mappo_pipeline.py --dry-run`.

```bash
python scripts/ppo_mappo_pipeline.py --submit --root "$PIPELINE" \
  --sbatch-option ppo=--partition=reserved-q1wang --sbatch-option ppo=--account=q1wang \
  --sbatch-option ppo=--qos=q1wang --sbatch-option ppo=--cpus-per-task=24 \
  --sbatch-option mappo=--partition=gpu --sbatch-option mappo=--account=q1wang \
  --sbatch-option mappo=--qos=normal --sbatch-option mappo=--nodes=2 \
  --sbatch-option mappo=--cpus-per-task=24 --sbatch-option mappo=--gres=gpu:2

# After terminal failure, resume just MAPPO on one GPU.
python scripts/ppo_mappo_pipeline.py --submit --resume "$PIPELINE" --stage mappo \
  --sbatch-option mappo=--partition=gpu --sbatch-option mappo=--account=q1wang \
  --sbatch-option mappo=--qos=normal --sbatch-option mappo=--time=08:00:00

# After training and any previous evaluation jobs have exited, run finals locally.
python scripts/ppo_mappo_pipeline.py --run --stage team --root "$PIPELINE" --eval-device cpu
python scripts/ppo_mappo_pipeline.py --run --stage solo --root "$PIPELINE" --eval-device cpu
```

For local recovery, repeat the original `--run` command with the same root.
For a Slurm chain recovery, omit `--stage` and supply options for the remaining
stages. Final evaluation defaults to a visible CUDA device or CPU and uses the frozen
checkpoints, seeds, and protocols on either device.

The root, checkout revision, scientific settings, sources, trial identities,
and W&B IDs stay fixed. Partition, account, QoS, nodes, available CPUs and GPUs,
walltime, and effective concurrency can change between compatible attempts.
Keep the frozen absolute paths accessible on every host. Historical version 1
manifests require their original revision and fixed Slurm layout.

`summary.json` links per-attempt resource records, including Slurm
`allocation.tsv` and `allocation_timing.tsv`. Cumulative trainer time, Slurm
allocation and batch wall time, and queue delay are reported separately where available.

## Independent single-node GPU experiments

Scenarios own budgets, task choices, and ordered `launch.work_items` (output names
mapped to Hydra override lists). `configs/` owns reusable algorithm, adaptation,
reward, checkpoint, and execution profiles. Slurm alone owns hardware allocation.
Use `scripts/hpc/experiment.sbatch` to start the independent work items
defined by the scenario.

`scenarios/ppo_lora_families.yaml` retains **30,000 episodes** per family,
with no-progress termination disabled. Continual learning defaults
to the pilot profile with independent full-fine-tuning and LoRA conditions;
`PROFILE=full` selects the full scenario budget. Stage transitions, evaluations,
and metrics remain owned by `src/training/continual.py`.

The `single_node_gpu` profile reserves four affinity CPUs per learner and
defaults to four environments per worker. It chooses the largest worker count
that fits CPU affinity and divides the scenario’s PPO batches exactly. Set
`WORKERS`, `ENVS_PER_WORKER`, or `RESERVED_CPUS` to specify the layout.

Examples from the repository on Wahab (submission examples only):

```bash
# Four GPUs, 64 CPUs: straight then s_curve on rank 0; one family on each other rank.
REPO_DIR="$PWD" sbatch --ntasks=4 --cpus-per-task=16 --gpus-per-task=1 \
  scripts/hpc/experiment.sbatch

# Five GPUs, 160 CPUs: one concurrent independent family per task.
REPO_DIR="$PWD" sbatch --ntasks=5 --cpus-per-task=32 --gpus-per-task=1 \
  scripts/hpc/experiment.sbatch

# Two independent continual pilot conditions, each with one GPU and 16 CPUs.
REPO_DIR="$PWD" SCENARIO=scenarios/ppo_continual.yaml PROFILE=pilot sbatch --ntasks=2 --cpus-per-task=16 \
  scripts/hpc/experiment.sbatch

# Resume with fewer GPU tasks; keep enough CPUs/task for each frozen collector.
REPO_DIR="$PWD" RUN_ROOT="$PWD/outputs/ORIGINAL_RUN" RESUME=1 \
  sbatch --ntasks=2 --cpus-per-task=32 scripts/hpc/experiment.sbatch

# Generic launcher, including scratch PPO pretraining without checkpoint export.
REPO_DIR="$PWD" SCENARIO=scenarios/ppo_circle_pretrain_20k.yaml \
  sbatch --ntasks=1 --cpus-per-task=16 scripts/hpc/experiment.sbatch \
  --set execution=single_node_gpu
```

The launcher assigns work items in rank order and freezes every resolved
configuration, source hash, and W&B identity in `launch_manifest.yaml`.
`RESUME=1` reuses the original root and resumes unfinished items from
`latest.pt`, or from the frozen source if an item has no checkpoint.
Ensure the allocation fits each frozen collector. Roots created before the
manifest format need the original scenario and each item’s `launch_config.yaml`.
If the training revision cannot be verified, review compatibility before using
`--allow-code-change`.

Inspect the local assignment with
`python scripts/launch_experiment.py --scenario scenarios/ppo_lora_families.yaml --root /tmp/example --plan`.
`--prepare-only` freezes a real run root without training. Pass repeatable
`--set` flags after the batch script name to override settings on a fresh run.

## Solo PPO adaptation on generated maps

`scenarios/ppo_generated_lora.yaml` trains one shared actor-head adapter against
an immutable PPO base. Hidden linear layers receive low-rank residuals; the
base head and driving encoder stay frozen. The local critic is initialized from
the source and fully trained. Exploration (`log_std`) is trainable by default;
set `adaptation.lora.train_log_std=false` to freeze it. Rank and alpha default to 4.
The existing MAPPO per-agent LoRA preset remains separate.

```bash
# One independent adapter run for each map family, using the same base checkpoint.
for family in straight sweeper hairpin chicane s_curve; do
  python run.py --scenario scenarios/ppo_generated_lora.yaml \
    --checkpoint /absolute/path/to/pretrained/best.pt \
    --set maps=generated_${family} \
    --output-dir outputs/ppo_lora_${family}
done

# Full fine-tuning control across all generated training maps.
python run.py --scenario scenarios/ppo_generated_finetune.yaml \
  --checkpoint /absolute/path/to/pretrained/best.pt \
  --output-dir outputs/ppo_generated_finetune
```

`maps=generated` retains the frozen 40/8/12 train/validation/test split.
Each family preset uses four training maps, one validation map, and one test
map. Training cycles round-robin through training maps; checkpoint selection
uses validation maps. Match the map preset, seeds, budget, and task settings
between adaptation methods. Scenarios default to 4,096,000 decisions, constant
learning rate 0.0001, five target laps, and W&B disabled. These are starting
settings, not tuned budgets.

For background checkpoint selection in a new PPO family run, add the following
flags after `scripts/hpc/experiment.sbatch` or to the `run.py` command.

```bash
--set evaluation.enabled=true --set experiment.async_evaluation=true
```

Each learner uses one background process to evaluate a fixed checkpoint
while training continues. One extra snapshot can wait in the queue. A full queue
pauses training at the next scheduled evaluation until a slot opens. Results are
applied in policy order, and normal shutdown drains the queue. Recovery restores
pending snapshots from `latest.pt`. `best.pt` contains the evaluated weights and
`final.pt` contains the final learner state. The local evaluation journal and CSV
record results against the steps of the evaluated policy.

Policy inference defaults to CPU. Add `--set experiment.async_evaluation_device=cuda:0`
to use the GPU assigned to each task by the standard Slurm launcher. With direct
`run.py` launches that expose multiple GPUs to the process, set
`execution.params.device=cuda:0` for the learner and `experiment.async_evaluation_device=cuda:1`
for evaluation on the second visible GPU. The simulator runs on CPU in either case.

On Wahab, `scripts/hpc/experiment_cpu.sbatch` assigns one PPO family per node in
`main`. Each task requests 32 CPUs and runs 24 collectors with four environments
each, one single-threaded learner, and one single-threaded CPU evaluator. Check
the partition and your account association on the login node before choosing
any account, QoS, memory or time overrides.

```bash
scontrol -o show partition main
sinfo -N -p main -o '%N %c %m %t'
sacctmgr -n -P show assoc where user="$USER" format=Account,Partition,QOS,DefaultQOS
sbatch --test-only scripts/hpc/experiment_cpu.sbatch
REPO_DIR="$PWD" PREFLIGHT_ONLY=1 sbatch scripts/hpc/experiment_cpu.sbatch
REPO_DIR="$PWD" sbatch scripts/hpc/experiment_cpu.sbatch
REPO_DIR="$PWD" RESUME=1 RUN_ROOT="$PWD/outputs/ppo_lora_families_JOBID" \
  sbatch scripts/hpc/experiment_cpu.sbatch
```

The allocation preflight checks the shared run directory, source SHA-256, map
assets, CPU affinity and family assignment on every node. Production retains the
30,000-episode budget and the existing validation interval. A work item completes
after training reaches its budget and its validation-selected `best.pt` passes
verification.

To compare 16 and 24 workers on Wahab, run three PPO updates for the straight
family with each layout. Each submission gets a separate run directory.

```bash
for workers in 16 24; do
  REPO_DIR="$PWD" WORKERS="$workers" sbatch --nodes=1 --ntasks=1 scripts/hpc/experiment_cpu.sbatch \
    --set experiment.total_steps=202752 --set evaluation.every_steps=67584 \
    --set experiment.measure_stages=true --set wandb.enabled=false \
    --set '~launch.work_items.sweeper' --set '~launch.work_items.hairpin' \
    --set '~launch.work_items.chicane' --set '~launch.work_items.s_curve'
done
```

Saved LoRA checkpoints include the base actor, adapters, critic, and source
identity. Evaluation reconstructs the adapter from checkpoint metadata; the
original source file is not needed to evaluate or resume. Automatic switching
between family adapters and adapter-only exports are not implemented.

```bash
python run.py --scenario scenarios/ppo_generated_lora.yaml \
  --set maps=generated_straight --resume outputs/ppo_lora_straight

python run.py --scenario scenarios/ppo_generated_lora.yaml \
  --set maps=generated_straight --eval --eval-protocol final \
  --checkpoint outputs/ppo_lora_straight \
  --output-dir outputs/ppo_lora_straight_test
```

## Controller rendering and profiling

The MAPPO completion and serial profiling presets use hybrid PP/FTG opponents.
Select Racing MPC with `--set controllers=racing_mpc`. Use the same controller
and overrides across comparison arms.

```bash
python run.py --scenario scenarios/render/hybrid_pp_ftg.yaml
python run.py --scenario scenarios/render/racing_mpc.yaml

PYTHONPATH=src PYGLET_HEADLESS=true python -m application.benchmark_controllers \
  --controllers hybrid_pp_ftg racing_mpc --maps circle_map --seeds 42 \
  --cases solo traffic --max-steps 256 --max-speed 5 --output outputs/controller_throughput.json
```

The controller benchmark reports completion, collisions, and per-controller
and environment timings. For matched comparisons, use the same maps, seeds,
speed limits, and warm-up. The 256-decision example measures throughput.
Earlier quality and timing results are recorded in the Git history of this README.

For a CPU/CUDA throughput comparison, run each device sequentially with detailed
stage and controller timing disabled. These commands use matching settings within
each pair: seed 42, one CPU thread, and 16,384 environment decisions. MAPPO uses
two learners and the shared hybrid opponents. Use fresh output directories for
each repetition.

```bash
for device in cpu cuda; do
  python3 run.py --scenario scenarios/ppo_serial_profile.yaml \
    --set execution.params.device="$device" \
    --set execution.experiment.measure_stages=false \
    --seed 42 --torch-threads 1 --total-steps 16384 \
    --output-dir "outputs/profiling/ppo_${device}_throughput" --quiet
done

for device in cpu cuda; do
  python3 run.py --scenario scenarios/mappo_hybrid_serial_profile.yaml \
    --set execution.params.device="$device" \
    --set execution.experiment.measure_stages=false \
    --set experiment.measure_hybrid=false \
    --seed 42 --torch-threads 1 --total-steps 16384 \
    --output-dir "outputs/profiling/mappo_hybrid_${device}_throughput" --quiet
done

python3 scripts/compare_profile_runs.py \
  --pair PPO outputs/profiling/ppo_cpu_throughput outputs/profiling/ppo_cuda_throughput \
  --pair MAPPO_hybrid outputs/profiling/mappo_hybrid_cpu_throughput outputs/profiling/mappo_hybrid_cuda_throughput \
  --output outputs/profiling/throughput_comparison
```

`compare_profile_runs.py` checks matching workloads and actual devices. It
reads `run_summary.json`, `update_metrics.csv`, and `config_snapshot.json`
and writes paired throughput and workload comparisons as CSV and JSON.

For detailed hybrid timing, run `scenarios/mappo_hybrid_serial_profile.yaml`.
For detailed MPC timing, use the serial MAPPO preset with the MPC controller.

```bash
python run.py --scenario scenarios/mappo_serial_profile.yaml \
  --set controllers=racing_mpc --set experiment.measure_mpc=true \
  --set execution.experiment.measure_stages=true \
  --output-dir outputs/mappo_mpc_profile
```

`run_summary.json` and `update_metrics.csv` record stage and controller timing.
Keep workloads, devices, and warm-up settings fixed when measuring profiler
overhead. See the [P1](reports/physics_p1.md) and [P2](reports/physics_p2.md)
reports for physics and collection benchmarks and reproduction commands.

## HPC benchmarks

Slurm starts one Ray node per allocated host. Tune places independent trials on
those nodes. Each trial owns a native PPO or MAPPO learner and its TorchRL
collectors. A CUDA trial uses one GPU. Serial PPO runs collection and learning
in one trainer process on one CPU thread, with CPU collection in both device
arms. Multi-node strong scaling measures a fixed ensemble of six seeded
trials. Weak scaling adds one trial per node with nested seeds. The six-node
measurement serves both series.

### Build and verify the image

Build from the reviewed commit that will launch the jobs. The image pins
CPython 3.13.5, PyTorch 2.14.1+cu126 (CUDA 12.6), TorchRL 0.14.1,
TensorDict 0.14.3 and Ray 2.60.1 with Tune/dashboard. The installed dependency
inventory is in `/opt/marl/inventory/`.

```bash
REV=$(git rev-parse HEAD)
IMAGE="marl-race:$REV"
ARTIFACTS="$PWD/outputs/containers"
mkdir -p "$ARTIFACTS"
git archive "$REV" Dockerfile .dockerignore README.md LICENSE run.py configs scenarios scripts src |
  docker buildx build --platform linux/amd64 --build-arg "REVISION=$REV" --load -t "$IMAGE" -
docker image inspect --format '{{.Id}} {{.Architecture}} {{index .Config.Labels "org.opencontainers.image.revision"}}' "$IMAGE"
docker save -o "$ARTIFACTS/marl-race-$REV.tar" "$IMAGE"
sha256sum "$ARTIFACTS/marl-race-$REV.tar"
apptainer build "$ARTIFACTS/marl-race-$REV.sif" "docker-archive://$ARTIFACTS/marl-race-$REV.tar"
export MARL_SIF="$ARTIFACTS/marl-race-$REV.sif"
sha256sum "$MARL_SIF" > "$MARL_SIF.sha256"
sha256sum -c "$MARL_SIF.sha256"
export MARL_CONTAINER_DIGEST="sha256:$(cut -d' ' -f1 "$MARL_SIF.sha256")"
apptainer exec "$MARL_SIF" cat /opt/marl/.marl-revision
```

For a registry image use its recorded `repository@sha256:…` manifest reference
with `apptainer build IMAGE.sif docker://repository@sha256:…`. The local
Docker image ID is a config digest. Archive and SIF checksums verify those
specific files. Reproducibility is defined by the pinned build inputs.

Bind `maps`, `maps_generated` and `pretrained_models` read-only at their
matching paths under `/opt/marl`. Bind `outputs` read-write for checkpoints,
matrix specs, results and W&B runs. `runtime.sh` also binds the host paths so
frozen absolute paths remain valid across nodes. Set `MARL_SHARED_ROOTS` to a
colon-separated list of extra absolute shared directories containing specs,
inputs or results. Native and CRUN use the checkout's data directories.
Apptainer accepts `MARL_MAPS`, `MARL_GENERATED_MAPS` and `MARL_PRETRAINED` to
select alternative host mounts. Use real map data and existing checkpoint
files if the checkout uses Git LFS. Use `--source` for a checkpoint outside the default checkout path.

```bash
mkdir -p outputs
mounts=(--mount "type=bind,src=$PWD/maps,dst=/opt/marl/maps,readonly"
        --mount "type=bind,src=$PWD/outputs,dst=/opt/marl/outputs")
docker run --rm --read-only --user "$(id -u):$(id -g)" --shm-size=2g --tmpfs /tmp:exec,mode=1777 \
  "${mounts[@]}" "$IMAGE" python run.py --scenario scenarios/ppo_serial_profile.yaml \
  --total-steps 512 --no-wandb --output-dir outputs/docker-cpu-smoke
docker run --rm --gpus all --read-only --user "$(id -u):$(id -g)" --shm-size=2g --tmpfs /tmp:exec,mode=1777 \
  "${mounts[@]}" "$IMAGE" python -c 'import torch; print(torch.cuda.get_device_name(0))'

MARL_RUNTIME=native VENV="$PWD/.venv" bash scripts/hpc/runtime.sh python run.py --help
MARL_RUNTIME=crun CRUN=/cm/shared/containers/python3/2025.1-py312/crun.python3 \
  VENV="$HOME/envs/marl-race" bash scripts/hpc/runtime.sh python run.py --help
MARL_RUNTIME=apptainer bash scripts/hpc/runtime.sh python run.py --help
```

Apptainer uses the allocation's NVIDIA devices and host driver via `--nv`.
For an interactive GPU check outside Slurm, set `MARL_APPTAINER_NV=1` and
`CUDA_VISIBLE_DEVICES` to the assigned GPU. Ray, Numba, Torch and W&B caches
use private node-local `MARL_SCRATCH` (defaults to a short job-specific path
under `/tmp`). Persistent W&B data stays with each benchmark trial. Set
`--wandb-mode offline` and later run
`find outputs/hpc_profile_matrix -type d -name 'offline-run-*' -exec wandb sync {} +`.

### Verify a Slurm allocation

Set the site flags for the selected cluster. On Wahab, `main` was observed
for CPU jobs, `gpu` for homogeneous GPU jobs, and `reserved-q1wang` for
larger single-node layouts. Check current eligibility with
`sinfo -o '%P %a %D %c %m %G'` and use the appropriate account and QoS.

```bash
export MARL_RUNTIME=apptainer
SITE=(--cpu-partition main --gpu-partition gpu --single-partition reserved-q1wang
      --account q1wang --gpu-qos normal --single-qos q1wang --mem 48G)
bash scripts/hpc/runtime.sh python scripts/hpc/validate_cluster.py --local "$PWD/outputs/hardware-local.json"
MARL_VALIDATE_ONLY=1 MARL_VALIDATION_ROOT="$PWD/outputs/cluster-validation" \
  MARL_HOMOGENEOUS_GPUS=1 MARL_RAY_TRANSFERS=5 MARL_RAY_OBJECT_MIB=512 \
  sbatch --partition=gpu --account=q1wang --qos=normal --mem=16G --time=00:20:00 \
  --nodes=2 --ntasks=2 --ntasks-per-node=1 --cpus-per-task=8 --gres=gpu:1 scripts/hpc/ray_tune.sbatch
```

For CPU-only validation use a CPU partition and omit `--gres`. The launcher
validates the scheduler and cgroup memory limits and available `/dev/shm`
before Ray starts. Use `MARL_RAY_OBJECT_MIB` and `MARL_RAY_SYSTEM_MIB` to tune
the object-store allocation and system reserve. Keep spare shared memory
for TorchRL collectors. Ray spills to node-local scratch. Set
`MARL_RAY_PORT_BASE` and `MARL_RAY_WORKER_PORTS` for a suitable cluster port
range when necessary. Per-node JSON, allocation TSV, transfer CSV/JSON and
usage samples are in each run's `attempts/<jobid>/`. Transfers time fresh
objects between explicitly placed Ray nodes, including task dispatch and
verification. For optional local NCCL testing, run a site-provided
`all_reduce_perf -b 8M -e 256M -f 2 -g 2` within a two-GPU Slurm step.

### Preflight and run the suites

`--dry-run` validates all selected native configurations. `--plan-only`
generates the manifest and specs without importing the training stack.
Only `--submit` enqueues jobs. Use distinct tags for each command.

```bash
for suite in smoke core full; do
  bash scripts/hpc/submit_ppo_matrix.sh --suite "$suite" --dry-run --tag "$suite-preflight" "${SITE[@]}"
done

# Submit each level when ready.
bash scripts/hpc/submit_ppo_matrix.sh --suite smoke --submit --tag smoke-run --walltime 00:30:00 "${SITE[@]}"
bash scripts/hpc/submit_ppo_matrix.sh --suite core  --submit --tag core-run  "${SITE[@]}"
bash scripts/hpc/submit_ppo_matrix.sh --suite full  --submit --tag full-run  "${SITE[@]}"

# Run strong and weak scaling alone, with six seeds and a shared six-node point.
bash scripts/hpc/submit_ppo_matrix.sh --suite core --mode strong --mode weak \
  --nodes 1,2,3,6 --tag ppo-scaling --submit "${SITE[@]}"
```

Start with the cluster and smoke checks, then collect the core results.
Use `--independent-jobs` if site policy allows allocations to queue
independently. Core compares serial CPU/CUDA, collectors, strong and weak
scaling, pretrained 2v2 MAPPO and PPO LoRA versus full fine-tuning. The
paired CPU/CUDA arms request the same host class and the CPU learner uses
zero GPUs. `--learner cpu` selects CPU-only allocations. Full adds environment
density, 1/2/4-GPU trial concurrency, transfer tests, runtime overhead and
three repetitions. Use `--mode`, `--profile`, `--steps`, `--repetitions`,
`--seeds`, `--cpus-per-node`, `--workers` and the other options in `--help`
to fit site limits. Keep `--profiling light` for throughput. Run a separate
`--profiling stages` or `--profiling cuda-sync` allocation for GAE,
optimization, synchronization, transfer and environment/controller timing.

### Monitor, recover and aggregate

```bash
MANIFEST="$PWD/outputs/hpc_profile_matrix/core-run/jobs.tsv"
ids=$(awk -F '\t' 'NR>1 && $3 ~ /^[0-9]+$/ {print $3}' "$MANIFEST" | paste -sd, -)
squeue --jobs "$ids"
sacct -X -j "$ids" --format=JobID,State,Elapsed,AllocCPUS,AllocTRES,ExitCode
tail -F ray-tune-JOBID.log
python3 scripts/hpc/summarize_ppo_matrix.py "$MANIFEST" --figures
```

For Ray recovery, rerun the failed row's `sbatch` command in `jobs.tsv` from
the same reviewed checkout and SIF with the same `--root` and spec. Set
`RESTORE=1` (or append `--restore`) and omit any old dependency. A smoke
recovery exercise can use the native trainer's update boundary to save and
resume a short CPU run without interrupting a Slurm job manually.

```bash
RECOVERY="$PWD/outputs/recovery-smoke"
common=(run.py --scenario scenarios/ppo_serial_profile.yaml --no-wandb --total-steps 1024
  --set algorithm.params.n_steps=512 --set algorithm.params.frames_per_batch=256
  --set algorithm.params.batch_size=128 --set checkpoint.every_steps=512 --output-dir "$RECOVERY")
bash scripts/hpc/runtime.sh python "${common[@]}" --set ++experiment.stop_after_steps=512
test -s "$RECOVERY/latest.pt"
bash scripts/hpc/runtime.sh python "${common[@]}" --resume "$RECOVERY"
test -s "$RECOVERY/final.pt"
```

The summarizer writes allocation, trial and repetition tables, JSON and
optional PNG figures. Allocations are the independent units for uncertainty.
It reports queue time, allocation wall time, Tune ensemble makespan and
native steady-state time separately. Workload and GPU identity mismatches
remain visible, and recovered runs are excluded from scaling. W&B must use
the same logging mode across each comparison. Container overhead requires
matching software and hardware, and unavailable environments remain in
the manifest with their reason. GPU capability, SIF execution, multi-node
validation and cluster throughput must be verified on the target systems.
