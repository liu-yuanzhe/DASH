# Accelerating World Action Models at Test Time via Parallel Sampling

## RoboTwin setup

Use Linux with Python 3.10, NVIDIA GPUs, a compatible CUDA toolkit, and a working
Vulkan renderer. The [environment setup script](scripts/setup_environment.sh)
creates `.venv` and installs DASH with PyTorch 2.7.1 (CUDA 12.6 build) and
FlashAttention 2.8.3 by default. Run the following from the repository root.

```bash
cp -n configs/paths.example.yaml configs/paths.yaml
bash scripts/setup_environment.sh
bash scripts/setup_dependencies.sh
bash scripts/download_weights.sh
bash scripts/preflight.sh
```

If you already have an environment or assets, set `PYTHON_BIN` to your Python
interpreter and point `configs/paths.yaml` to your existing assets. Skip the
corresponding installation and download steps.

## RoboTwin evaluation

Prepare the sensitivity calibration once, then run the clean and randomized
evaluations on RoboTwin 2.0.[^models] Replace the GPU IDs with available devices.

```bash
GPU_ID=0 bash scripts/prepare_calibration.sh
GPU_ID=0 bash scripts/calibrate.sh

GPU_IDS=0,1,2,3,4 bash scripts/eval_clean.sh
GPU_IDS=0,1,2,3,4 bash scripts/eval_randomized.sh
```

Each mode defaults to 100 episodes per task. Results are saved under
`outputs/`, with success rates and solver and policy latencies in `summary.md`
and per-task results in `per_task.csv`.

[^models]: This release provides reproduction scripts for Efficient-WAM. We plan to support additional models in future releases.

## LIBERO-Plus

Activate an environment with [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus),
its simulator assets, and your policy adapter installed. The launcher uses
`PYTHON_BIN` if set and otherwise runs `python` from the active environment.
The evaluator reads all 10,030 classified variants across four suites and seven
perturbation categories. It runs one episode per variant from initial state 0.

```bash
bash scripts/eval_libero_plus.sh --catalog-only
bash scripts/eval_libero_plus.sh --policy my_adapter:load_policy --output outputs/libero_plus_run
```

Replace `my_adapter:load_policy` with an importable no-argument factory. Its
policy implements `reset()` and `predict(obs, instruction)`. Return a dictionary
with `actions` (a ready-to-execute CPU array of shape `[H, 7]`) and optionally
synchronized `solver_ms`. For policies with history, the optional `observe(obs)`
receives the initial observation after settling and each observation after an
executed action, including the last. At query time the latest observation has
already been delivered to the callback.

The output directory contains `episodes.jsonl` and `summary.json`. Each category
SR averages the four suite SRs equally. Avg SR averages the seven categories
equally. Mean policy latency measures `predict` through CPU action availability,
including the first query and excluding simulator steps and `observe` callbacks.
Mean solver latency is reported when the adapter supplies it for every query.
