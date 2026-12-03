"""Evaluate an external policy on the complete LIBERO-Plus perturbation catalog."""
import argparse
import contextlib
import importlib
import io
import json
import random
import time
from collections import Counter
from pathlib import Path
from statistics import mean

import numpy as np

HORIZONS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
CATEGORIES = ("Camera Viewpoints", "Robot Initial States", "Language Instructions",
              "Light Conditions", "Background Textures", "Sensor Noise", "Objects Layout")


def catalog():
    from libero.libero import benchmark

    labels = json.loads(Path(benchmark.__file__).with_name("task_classification.json").read_text())
    entries = []
    for name in HORIZONS:
        with contextlib.redirect_stdout(io.StringIO()):
            suite = benchmark.get_benchmark_dict()[name]()
        categories = {row["name"]: row["category"] for row in labels[name]}
        if (len(categories) != len(labels[name]) or len(categories) != suite.get_num_tasks()
                or set(categories) != set(suite.get_task_names())
                or set(categories.values()) != set(CATEGORIES)):
            raise ValueError(f"Inconsistent LIBERO-Plus classification for {name}")
        for index, task_name in enumerate(suite.get_task_names()):
            entries.append((name, suite, index, task_name, categories[task_name]))
    if len(entries) != 10030:
        raise ValueError(f"Expected the full LIBERO-Plus catalog, found {len(entries)} variants")
    return entries


def initial_state(suite, index):
    import codecs
    import torch

    # Official initial-state archives contain NumPy arrays.
    safe_globals = getattr(torch.serialization, "safe_globals", None)
    if safe_globals is None:
        return suite.get_task_init_states(index)[0]
    allowed = [np.core.multiarray._reconstruct, np.ndarray, np.dtype, codecs.encode,
               type(np.dtype(np.float32)), type(np.dtype(np.float64))]
    if np.core.multiarray._reconstruct.__module__ != "numpy.core.multiarray":
        allowed.append((np.core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"))
    with safe_globals(allowed):
        return suite.get_task_init_states(index)[0]


def rollout(policy, suite, index, horizon, seed):
    import torch
    from libero.libero.envs import OffScreenRenderEnv

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    instruction = suite.get_task(index).language
    initial = initial_state(suite, index)
    env = OffScreenRenderEnv(bddl_file_name=suite.get_task_bddl_file_path(index),
                             camera_heights=256, camera_widths=256)
    try:
        env.seed(0)
        env.reset()
        obs = env.set_init_state(initial)
        for _ in range(10):
            obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
        policy.reset()
        observe = getattr(policy, "observe", None)
        if observe is not None:
            observe(obs)
        policy_ms, solver_ms = [], []
        steps = 0
        while steps < horizon:
            start = time.perf_counter()
            result = policy.predict(obs, instruction)
            actions = np.asarray(result["actions"])
            elapsed = (time.perf_counter() - start) * 1000
            if actions.ndim != 2 or actions.shape[1] != 7 or not len(actions) or not np.isfinite(actions).all():
                raise ValueError("Policy must return a finite CPU action chunk of shape [H, 7]")
            policy_ms.append(elapsed)
            if result.get("solver_ms") is not None:
                value = float(result["solver_ms"])
                if not np.isfinite(value) or value < 0:
                    raise ValueError("Invalid solver_ms")
                solver_ms.append(value)
            for action in actions[:horizon-steps]:
                obs, _, done, _ = env.step(action.tolist())
                steps += 1
                if observe is not None:
                    observe(obs)
                if done:
                    return bool(env.check_success()), policy_ms, solver_ms
        return bool(env.check_success()), policy_ms, solver_ms
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog-only", action="store_true")
    parser.add_argument("--policy", help="Importable module:factory returning a policy")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int, default=195)
    args = parser.parse_args()
    if not args.catalog_only and not (args.policy and args.output):
        parser.error("Evaluation requires --policy and --output")
    entries = catalog()
    print(f"{len(entries)} variants: {dict(Counter(row[4] for row in entries))}", flush=True)
    if args.catalog_only:
        return
    module, separator, factory = args.policy.partition(":")
    if not separator or not module or not factory.isidentifier():
        parser.error("--policy must be an importable module:factory")
    policy = getattr(importlib.import_module(module), factory)()
    args.output.mkdir(parents=True, exist_ok=False)
    counts, successes = Counter(), Counter()
    query_count = measured_solvers = 0
    policy_total = solver_total = 0.0
    with (args.output / "episodes.jsonl").open("x") as log:
        for position, (name, suite, index, task, category) in enumerate(entries, 1):
            seed = args.seed + list(HORIZONS).index(name) * 100000 + index
            ok, policy_ms, solver_ms = rollout(policy, suite, index, HORIZONS[name], seed)
            record = dict(suite=name, index=index, task=task, category=category, seed=seed,
                          success=ok, policy_ms=policy_ms, solver_ms=solver_ms)
            print(json.dumps(record), file=log, flush=True)
            counts[name, category] += 1
            successes[name, category] += int(ok)
            query_count += len(policy_ms)
            measured_solvers += len(solver_ms)
            policy_total += sum(policy_ms)
            solver_total += sum(solver_ms)
            print(f"[{position}/{len(entries)}] {name}/{index}: success={ok}", flush=True)
    rates = {c: mean(100 * successes[s, c] / counts[s, c] for s in HORIZONS) for c in CATEGORIES}
    summary = dict(variants=len(entries), category_sr_percent=rates, avg_sr_percent=mean(rates.values()),
                   policy=args.policy, seed=args.seed, queries=query_count, avg_policy_ms=policy_total/query_count,
                   solver_queries=measured_solvers,
                   avg_solver_ms=solver_total/query_count if measured_solvers == query_count else None)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
