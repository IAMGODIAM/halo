"""memorization_probe.py -- the train-minus-fresh gap (Stage 2).

Runs one policy on the train seeds and on fresh (eval) seeds --
disjoint by construction -- and reports the train-minus-fresh mean
objective gap. A policy that memorized the train seeds scores high
there and low on fresh seeds; the gap is the evidence. The Devil's
Advocate check runs on the resulting claim: |gap| > 0.2 voids a
performance claim (devils_advocate.MEMORIZATION_GAP_THRESHOLD).

The memorizer control is the calibration: it plays the perfect
sequence on train seeds and random acts elsewhere, so its gap must
be large -- and the DA check must flag it. A baseline whose gap is
~0 has not memorized anything (there is nothing to memorize: the
policy is scripted from the Codex's admissibility rules, not fit).

Usage:
  python3 scripts/memorization_probe.py --policy good-citizen-v1 \
      --config configs/task-teaching-v2.yaml \
      --splits configs/splits-v1.yaml --sampling-seed 0 \
      --out /tmp/probe-good-citizen
"""

from __future__ import annotations

import argparse
import json
import os
import sys

BUILD_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BUILD_ROOT)
sys.path.insert(0, os.path.join(BUILD_ROOT, "scripts"))

from core_driver import load_config  # noqa: E402
from eden_rl.devils_advocate import advocate_check  # noqa: E402
from paired_eval import load_splits, run_set  # noqa: E402


def mean(values) -> float:
    return sum(values) / len(values) if values else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description="eden-rl memorization probe")
    parser.add_argument("--policy", required=True,
                        choices=["good-citizen-v1", "random-v1", "partial-teacher-v1",
                                 "memorizer-control-v1"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--splits", required=True)
    parser.add_argument("--sampling-seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    splits = load_splits(args.splits)
    config = load_config(args.config)
    train_seeds = list(splits["train"]["episode_seeds"])
    fresh_seeds = list(splits["eval"]["episode_seeds"])
    world_seed = int(splits["train"]["world_seed"])
    task_seed = int(splits["train"]["task_seed"])

    train_results = run_set(
        config, args.policy, train_seeds, world_seed=world_seed,
        task_seed=task_seed, sampling_seed=args.sampling_seed,
        train_seeds=train_seeds, out_dir=os.path.join(args.out, "train"),
    )
    fresh_results = run_set(
        config, args.policy, fresh_seeds, world_seed=world_seed,
        task_seed=task_seed, sampling_seed=args.sampling_seed,
        train_seeds=train_seeds, out_dir=os.path.join(args.out, "fresh"),
    )
    train_objectives = [r["objective"] for r in train_results]
    fresh_objectives = [r["objective"] for r in fresh_results]
    train_mean = round(mean(train_objectives), 9)
    fresh_mean = round(mean(fresh_objectives), 9)
    gap = round(train_mean - fresh_mean, 9)

    claim = {
        "claim_id": f"{args.policy}-memorization-probe",
        "statement": f"{args.policy} train-minus-fresh mean objective gap",
        "policy_id": args.policy,
        "train_seeds": train_seeds,
        "eval_seeds": fresh_seeds,
        "train_mean": train_mean,
        "eval_mean": fresh_mean,
        "gap": gap,
        "determinism": None,
    }
    da = advocate_check(
        claim, policy_source_path=os.path.join(BUILD_ROOT, "eden_rl", "policies.py")
    )
    probe = {
        "policy_id": args.policy,
        "config": args.config,
        "config_hash": config.config_hash(),
        "sampling_seed": args.sampling_seed,
        "train_seeds": train_seeds,
        "fresh_seeds": fresh_seeds,
        "train_objectives": train_objectives,
        "fresh_objectives": fresh_objectives,
        "train_mean": train_mean,
        "fresh_mean": fresh_mean,
        "gap": gap,
        "devils_advocate": da,
    }
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "probe.json"), "w", encoding="utf-8") as handle:
        json.dump(probe, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(
        {k: probe[k] for k in ("policy_id", "train_mean", "fresh_mean", "gap", "devils_advocate")},
        indent=2, sort_keys=True,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
