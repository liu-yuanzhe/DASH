# DASH

DASH refines multiple denoising positions in parallel and advances a sliding
window using a cumulative estimate of their contribution to action-output error.
This release provides **Efficient-WAM full prediction on RoboTwin 2.0**, with
clean and randomized evaluation over the complete 50-task list.

The default configuration is `p=5`, five GPUs, a contribution budget of `1.0`,
and the native 10-step joint video/action schedule. It generates eight future
video frames in latent space and a 16-step, 14-dimensional action chunk.
The video expert uses BF16; the action expert and solver states use FP32.
No training or modification of checkpoint parameters is required.

The Python package is named `dash_wam` to avoid shadowing Plotly's `dash`, which
is imported by RoboTwin's Open3D dependency. The project name remains DASH.

## Requirements

- Linux, Python 3.10, NVIDIA GPUs, a working CUDA driver and Vulkan renderer.
- The runtime stack used for development is PyTorch 2.7.1/CUDA 12.6,
  FlashAttention 2.8.3, SAPIEN 3.0.0b1, and Warp 1.8.1.
- Five L40S-class GPUs are the reference deployment. Each worker holds a model
  replica; rank 0 additionally holds the condition encoders and simulator.
- Building FlashAttention/cuRobo requires a compatible CUDA toolkit and compiler.
  The installation scripts do not install system drivers or system packages.

External Efficient-WAM and RoboTwin source trees, weights, simulator assets,
calibration data, and evaluation outputs remain outside the tracked source.

## 1. Configure paths

Run commands from this repository:

```bash
cp configs/paths.example.yaml configs/paths.yaml
```

Edit `configs/paths.yaml`. Relative paths are resolved against the DASH repository
root, independent of the simulator's working directory. Existing installations
can be used by supplying their absolute paths. Use `DASH_PATHS=/path/to/paths.yaml`
to select another path configuration.

If an environment is already installed, set its interpreter explicitly:

```bash
export PYTHON_BIN=/absolute/path/to/environment/bin/python
```

An optional `warp_root` selects an isolated Warp installation; otherwise Warp is
imported from the selected environment. The code never imports another research
repository to obtain DASH functionality.

## 2. Install the environment and external dependencies

Skip the corresponding steps when reusing an installed environment and assets.

```bash
bash scripts/setup_environment.sh
export PYTHON_BIN="$PWD/.venv/bin/python"
bash scripts/setup_dependencies.sh
bash scripts/download_weights.sh
bash scripts/preflight.sh
```

`setup_environment.sh` creates `.venv` by default. Set `DASH_ENV` to choose another
location and `PYTHON_BOOTSTRAP` to choose a Python 3.10 interpreter. A compatible
prebuilt FlashAttention wheel may be supplied through `FLASH_ATTN_WHEEL`.

`setup_dependencies.sh` obtains the external source repositories, installs cuRobo
if missing, applies the SAPIEN/MPLib compatibility changes documented by RoboTwin,
and downloads missing simulator assets. Existing source trees are reused without
checking out another revision. New installations use these revisions:

| Dependency | Revision |
| --- | --- |
| Efficient-WAM | `5851bae882fa95dff80c0d142fe7eb7c3fd7a37a` |
| RoboTwin | `c3ddfa8b97d5519efa828b075999bd0006778e5e` |
| cuRobo | `0a50de1ba72db304195d59d9d0b1ed269696047f` (v0.7.7) |

The RoboTwin revision uses the `task_config/` interface expected by this release.
Changing external versions requires checking their APIs and numerical behavior.
See the [RoboTwin installation instructions](https://robotwin-platform.github.io/doc/usage/robotwin-install.html)
for system/Vulkan requirements.

The model download selects the **full-resolution** stage-3 checkpoint and action
statistics from [Efficient-WAM RoboTwin](https://huggingface.co/jiajun0613/Efficient-WAM_RoboTwin).
It also downloads the Wan2.2 VAE, T5 encoder, tokenizer and architecture config.
Teacher DiT weights are unnecessary because the complete exported stage-3 state
is loaded strictly. RT/multiscale checkpoints are rejected.

## 3. Prepare and calibrate

```bash
GPU_ID=0 bash scripts/prepare_calibration.sh
GPU_ID=0 bash scripts/calibrate.sh
```

The first command captures initial observations from expert-feasible scenes for
the tasks and independent scene seeds in `configs/calibration.yaml`. It preserves
head/left/right RGB images, physical joint state, the instruction and scene seed.
All evaluation tasks remain in the evaluation list. Calibration observations
are separated by episode seed, rather than by removing their tasks from evaluation.
The evaluator rejects any exact task/configuration/scene-seed overlap.

The second command follows sequential trajectories and probes video and action
separately, using initial-anchor extrapolation displacements and random directions
of modality norm `0.05`. It takes an entrywise maximum over observations and probes,
then multiplies by `2.0`. Video differences use future-latent RMS; action differences
use the maximum norm in normalized action coordinates. The observed video latent
is fixed. The estimated sensitivities are empirical, not certified bounds.

Calibration is saved with checkpoint/configuration identities, input checksums,
probe records and schedule. Both evaluation modes reuse the same calibration
file. Compatible existing calibration files are reused; incompatible files are
rejected rather than silently overwritten. To recalibrate with another setup,
choose new manifest and sensitivity paths in the path configuration.

`epsilon_action=1.0` is an absolute contribution budget in the sampler's
normalized-action units, not a physical joint-angle tolerance or a guarantee of
closed-loop success.

## 4. Evaluate all tasks

Use available GPUs. The launcher checks for occupied devices before starting.
GPUs cooperate on each action chunk; they do not run independent task replicas.

Clean:

```bash
GPU_IDS=0,1,2,3,4 \
WINDOW_SIZE=5 EPSILON_ACTION=1.0 \
bash scripts/eval_clean.sh
```

Randomized:

```bash
GPU_IDS=0,1,2,3,4 \
WINDOW_SIZE=5 EPSILON_ACTION=1.0 \
bash scripts/eval_randomized.sh
```

Run these commands sequentially when sharing the same GPUs. Each mode defaults
to **all 50 tasks and 100 episodes per task**, as specified in its configuration.
`EPISODES` and `SEED` can override episode count and seed; the full task list is
retained. These overrides are recorded in the run protocol.

The evaluator checks expert feasibility before admitting each seed, then executes
predicted joint-position commands until success or the task's simulator step limit.
Completed failures count toward SR. Unstable or expert-infeasible initial scenes
advance to the next seed and are recorded. Unexpected runtime errors stop the run;
they are not silently removed from the denominator. Scene retries are bounded.
Instructions are generated from the corresponding expert episode information,
with a deterministic language-selection seed.

Output directories are unique by default. To choose a directory:

```bash
GPU_IDS=0,1,2,3,4 OUTPUT_DIR="$PWD/outputs/clean_run" \
bash scripts/eval_clean.sh
```

Resume with the same settings, source code, dependencies, and GPU mapping:

```bash
GPU_IDS=0,1,2,3,4 OUTPUT_DIR="$PWD/outputs/clean_run" RESUME=1 \
bash scripts/eval_clean.sh
```

Each completed episode is committed atomically. A partial episode is replayed;
completed episodes are not counted twice. Incompatible resume configurations are
rejected. The process holds an output lock to prevent concurrent writers.

## Outputs and timing

- `protocol.json`: resolved evaluation/inference settings and reproducibility metadata.
- `status.json`: running, complete or failed status.
- `<task>/episode_XXXX.json`: success, seed, instruction, rejected seeds and all query records.
- `per_task.csv`: task SR, query count and mean solver/policy latency.
- `summary.json` / `summary.md`: completion, overall SR, task-macro SR and mean latency.

SR is computed from completed episodes, including failures. The task-macro SR is
the mean of per-task SRs; at completion with equal episode counts it equals overall
SR. Partial summaries are explicitly incomplete.

**Solver latency** includes condition broadcast, state cloning, model calls,
updates, contribution scoring and required GPU communication. **Policy latency**
also includes image/state preprocessing, condition encoding, noise initialization,
action denormalization and CPU return. Timing boundaries synchronize CUDA.
Simulator rendering/action execution, startup warmup, model loading, offline
calibration and result-file I/O are excluded from both metrics. Latencies are
weighted by the number of queries, including queries from unsuccessful episodes.

Text features are cached only while the instruction is unchanged, and the cache
is cleared between episodes. Video conditioning is recomputed for each observation.
The model's asymmetric denoising, early-stop and feature-cache accelerators are
disabled. Future video is generated in latent space; video decoding is unnecessary
for action execution and is not included in latency.

## Source organization

`dash_wam/sampler.py`, `calibration.py`, `numerics.py`, and `distributed.py` implement
the sampler. `dash_wam/models/efficient_wam.py` adapts the external model without
editing its checkpoint. `dash_wam/robotwin/` supplies control and result handling.
`tools/` and `scripts/` provide installation, validation, calibration and evaluation
entrypoints. No paper ablation or visualization workflows are included.

## External projects

This implementation imports [Efficient-WAM](https://github.com/jiajun613/Efficient-WAM),
[RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin), and their dependencies
from external installations. Their source distributions retain their original
licenses and notices. Checkpoint use is governed by its upstream model repository.
