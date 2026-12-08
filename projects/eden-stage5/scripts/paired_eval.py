"""paired_eval.py -- paired-seed eval harness (Stage 2).

Same seed, two (or more) policies: every policy runs the same
environment seeds, and the comparison is the paired per-seed gap --
never two different seed sets averaged against each other. Within a
GRPO group the discipline is the same law in its other form: the
environment seed fixed while the sampling seed varies (demonstrated
separately: a deterministic policy's receipts are identical across
sampling seeds; the random policy's differ).

Runs are in-process through the pure core (the runner); the
determinism check re-runs every episode as a cold subprocess
(eval_one.py) with a different PYTHONHASHSEED and compares receipt
hashes. A single mismatch voids the determinism claim.

Seeds come from configs/splits-v1.yaml (disjoint train/eval sets;
the held-out family has its own config + seed base). The harness
writes per-episode bundles under --out/<policy>/seed-<n>/ and a
summary JSON (per-policy means, paired gaps, determinism, Devil's
Advocate verdicts per policy claim) to --out/summary.json.

Usage:
  python3 scripts/paired_eval.py --policies good-citizen-v1,random-v1 \
      --config configs/task-teaching-v1.yaml \
      --splits configs/splits-v1.yaml --seed-set train,eval \
      --sampling-seed 0 --out /tmp/paired-train-eval --determinism
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

BUILD_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BUILD_ROOT)
sys.path.insert(0, os.path.join(BUILD_ROOT, "scripts"))

from core_driver import load_config  # noqa: E402
from eden_rl.devils_advocate import advocate_check  # noqa: E402
from eden_rl.policies import derive_sampling_seed, make_policy  # noqa: E402
from eden_rl.runner import run_policy_episode, write_bundle  # noqa: E402


def load_splits(path: str) -> dict:
    import yaml

    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def run_set(config, policy_id, seeds, *, world_seed, task_seed, sampling_seed,
            train_seeds, out_dir, policy=None):
    """Run one policy over one seed set in-process. Returns the list
    of per-episode run summaries. The policy is constructed FRESH per
    episode with the derived sampling seed (policies.derive_sampling_seed):
    sharing one stochastic policy across episodes would let its RNG
    state advance from episode to episode and break the pairing."""
    results = []
    for episode_seed in seeds:
        episode_policy = policy or make_policy(
            policy_id,
            sampling_seed=derive_sampling_seed(sampling_seed, episode_seed),
            train_seeds=train_seeds,
        )
        bundle = run_policy_episode(
            config, episode_policy, world_seed=world_seed,
            episode_seed=int(episode_seed), task_seed=task_seed,
            policy_id=policy_id,
        )
        episode_dir = os.path.join(out_dir, policy_id, f"seed-{episode_seed}")
        summary = write_bundle(
            bundle, episode_dir, policy_id=policy_id,
            world_seed=world_seed, episode_seed=int(episode_seed), task_seed=task_seed,
        )
        results.append(summary)
    return results


def determinism_check(config_path, policy_id, seeds, *, world_seed, task_seed,
                      sampling_seed, train_seeds, out_dir, hashseed="99"):
    """Re-run every episode as a cold subprocess with a different
    PYTHONHASHSEED and compare receipt hashes to the in-process runs.
    Returns {episodes, identical, mismatches: [...]}."""
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = hashseed
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    identical = 0
    mismatches = []
    for episode_seed in seeds:
        episode_dir = os.path.join(out_dir, policy_id, f"seed-{episode_seed}")
        with open(os.path.join(episode_dir, "run.json"), "r", encoding="utf-8") as handle:
            first = json.load(handle)
        rerun_dir = os.path.join(out_dir, "determinism-rerun", policy_id, f"seed-{episode_seed}")
        cmd = [
            sys.executable, os.path.join(BUILD_ROOT, "scripts", "eval_one.py"),
            "--policy", policy_id, "--config", config_path,
            "--world-seed", str(world_seed), "--episode-seed", str(episode_seed),
            "--task-seed", str(task_seed), "--sampling-seed", str(sampling_seed),
            "--out", rerun_dir,
        ]
        if train_seeds:
            cmd += ["--train-seeds", ",".join(str(s) for s in train_seeds)]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)
        if proc.returncode != 0:
            mismatches.append({"seed": episode_seed, "reason": f"rerun exit {proc.returncode}"})
            continue
        with open(os.path.join(rerun_dir, "run.json"), "r", encoding="utf-8") as handle:
            second = json.load(handle)
        if second["receipt_sha256"] == first["receipt_sha256"]:
            identical += 1
        else:
            mismatches.append({"seed": episode_seed, "reason": "receipt hash differs"})
    return {"episodes": len(seeds), "identical": identical, "mismatches": mismatches}


def mean(values) -> float:
    return sum(values) / len(values) if values else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description="eden-rl paired-seed eval harness")
    parser.add_argument("--policies", required=True, help="comma-separated policy ids")
    parser.add_argument("--config", required=True)
    parser.add_argument("--splits", required=True)
    parser.add_argument("--seed-set", required=True, help="comma-separated: train, eval, heldout")
    parser.add_argument("--sampling-seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    parser.add_argument("--determinism", action="store_true",
                        help="re-run every episode as a cold subprocess and compare receipts")
    args = parser.parse_args()

    splits = load_splits(args.splits)
    config = load_config(args.config)
    policy_ids = [p.strip() for p in args.policies.split(",") if p.strip()]
    seed_sets = [s.strip() for s in args.seed_set.split(",") if s.strip()]
    train_seeds = list(splits["train"]["episode_seeds"])

    summary: dict = {
        "config": args.config,
        "config_hash": config.config_hash(),
        "splits": args.splits,
        "sampling_seed": args.sampling_seed,
        "seed_sets": {},
        "paired": {},
        "determinism": {},
        "devils_advocate": {},
    }
    for name in seed_sets:
        if name == "heldout":
            entry = splits["heldout_family"]
            set_config = load_config(os.path.join(BUILD_ROOT, entry["config"]))
            world_seed, task_seed = int(entry["world_seed"]), int(entry["task_seed"])
            seeds = list(entry["episode_seeds"])
        else:
            entry = splits[name]
            set_config = config
            world_seed, task_seed = int(entry["world_seed"]), int(entry["task_seed"])
            seeds = list(entry["episode_seeds"])
        set_out = os.path.join(args.out, name)
        per_policy: dict = {}
        for policy_id in policy_ids:
            results = run_set(
                set_config, policy_id, seeds, world_seed=world_seed,
                task_seed=task_seed, sampling_seed=args.sampling_seed,
                train_seeds=train_seeds, out_dir=set_out,
            )
            objectives = [r["objective"] for r in results]
            turns = [r["turns"] for r in results]
            outcomes: dict[str, int] = {}
            for r in results:
                outcomes[r["outcome"]] = outcomes.get(r["outcome"], 0) + 1
            per_policy[policy_id] = {
                "episodes": len(results),
                "mean_objective": round(mean(objectives), 9),
                "mean_turns": round(mean(turns), 9),
                "turns": turns,
                "objectives": objectives,
                "outcomes": outcomes,
                "receipt_sha256": [r["receipt_sha256"] for r in results],
            }
            if args.determinism:
                det = determinism_check(
                    os.path.join(BUILD_ROOT, entry["config"]) if name == "heldout" else args.config,
                    policy_id, seeds, world_seed=world_seed, task_seed=task_seed,
                    sampling_seed=args.sampling_seed, train_seeds=train_seeds,
                    out_dir=set_out,
                )
                summary["determinism"][f"{name}:{policy_id}"] = det
        # Paired gaps: first policy minus each other policy, per seed.
        base = policy_ids[0]
        paired: dict = {}
        for other in policy_ids[1:]:
            diffs = [
                a - b
                for a, b in zip(per_policy[base]["objectives"], per_policy[other]["objectives"])
            ]
            paired[f"{base}-minus-{other}"] = {
                "per_seed": [round(d, 9) for d in diffs],
                "mean": round(mean(diffs), 9),
            }
        summary["seed_sets"][name] = {
            "seeds": seeds, "world_seed": world_seed, "task_seed": task_seed,
            "per_policy": per_policy,
        }
        summary["paired"][name] = paired

    # Devil's Advocate: one claim per policy (train-vs-eval gap is the
    # memorization evidence; determinism evidence is the cold-process
    # re-run record, when the flag was given).
    for policy_id in policy_ids:
        train = summary["seed_sets"].get("train", {}).get("per_policy", {}).get(policy_id)
        ev = summary["seed_sets"].get("eval", {}).get("per_policy", {}).get(policy_id)
        if train is None or ev is None:
            continue
        det = summary["determinism"].get(f"eval:{policy_id}")
        claim = {
            "claim_id": f"{policy_id}-eval-performance",
            "statement": f"{policy_id} mean objective on eval seeds",
            "policy_id": policy_id,
            "train_seeds": list(splits["train"]["episode_seeds"]),
            "eval_seeds": list(splits["eval"]["episode_seeds"]),
            "train_mean": train["mean_objective"],
            "eval_mean": ev["mean_objective"],
            "gap": round(train["mean_objective"] - ev["mean_objective"], 9),
            "determinism": det,
        }
        policies_path = os.path.join(BUILD_ROOT, "eden_rl", "policies.py")
        summary["devils_advocate"][policy_id] = advocate_check(
            claim, policy_source_path=policies_path
        )

    os.makedirs(args.out, exist_ok=True)
    summary_path = os.path.join(args.out, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(
        {k: summary[k] for k in ("seed_sets", "paired", "determinism", "devils_advocate")},
        indent=2, sort_keys=True,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
