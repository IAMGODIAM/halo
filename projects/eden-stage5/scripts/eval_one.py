"""eval_one.py -- run one policy episode through the pure core (Stage 2).

A single cold-process episode runner for the paired-seed harness:
the harness invokes this as a subprocess per episode, so every
receipt is produced by a cold process by construction. NOT a
framework run (no halo import, no model, no Ray).

Usage:
  python3 scripts/eval_one.py --policy good-citizen-v1 \
      --config configs/task-teaching-v1.yaml \
      --world-seed 0 --episode-seed 7 --task-seed 0 \
      --sampling-seed 0 --out /tmp/eval-one

Output (in --out): receipt.json, turn_records.jsonl, run.json.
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
from eden_rl.policies import derive_sampling_seed, make_policy  # noqa: E402
from eden_rl.runner import run_policy_episode, write_bundle  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="eden-rl single-episode policy runner")
    parser.add_argument("--policy", required=True,
                        choices=["good-citizen-v1", "random-v1", "partial-teacher-v1",
                                 "memorizer-control-v1", "base-nemotron-v1",
                                 "tuned-nemotron-v1"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--world-seed", type=int, default=0)
    parser.add_argument("--episode-seed", type=int, required=True)
    parser.add_argument("--task-seed", type=int, default=0)
    parser.add_argument("--sampling-seed", type=int, default=0)
    parser.add_argument("--train-seeds", default="",
                        help="comma-separated train seeds (memorizer control only)")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    train_seeds = [int(s) for s in args.train_seeds.split(",") if s.strip()] if args.train_seeds else []
    policy = make_policy(
        args.policy,
        sampling_seed=derive_sampling_seed(args.sampling_seed, args.episode_seed),
        train_seeds=train_seeds,
    )
    bundle = run_policy_episode(
        config, policy,
        world_seed=args.world_seed, episode_seed=args.episode_seed,
        task_seed=args.task_seed, policy_id=args.policy,
    )
    summary = write_bundle(
        bundle, args.out, policy_id=args.policy,
        world_seed=args.world_seed, episode_seed=args.episode_seed, task_seed=args.task_seed,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
