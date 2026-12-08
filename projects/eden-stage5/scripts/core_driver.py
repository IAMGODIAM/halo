"""core_driver -- the labeled core driver (Stage 1).

Runs a scripted episode through the PURE CORE only (parse -> sign ->
delta -> grade -> receipt). This is NOT a framework run: no halo
import, no model, no Ray. It is the driver the paired-seed
determinism proof and the golden fixtures run on, and the shape the
Stage 4 image smoke replaces with a real framework run.

Signing order (load-bearing): parse the policy text, SIGN the parsed
act with the episode key, then call delta.step -- delta re-verifies
the signature inside check_admissible. The adapter (eden_rl.env)
and the replay CLI follow the same order.

Usage:
  python3 scripts/core_driver.py --fixture fixtures/perfect.json --out /tmp/run-perfect
  python3 scripts/core_driver.py --fixture fixtures/perfect.json --out /tmp/run-perfect --policy-id scripted-perfect

Output (in --out): receipt.json, turn_records.jsonl, run.json
(run summary: fixture, seeds, config_hash, genesis_receipt, grade,
total_reward, outcome, turns, receipt sha256).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

# The driver runs from the build root or from /tmp; the package lives
# in <build>/eden_rl. Resolve the build root from this file's path.
BUILD_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BUILD_ROOT)

from eden_rl.acts import Inadmissible, parse_act_text, sign_act  # noqa: E402
from eden_rl.delta import TaskConfig, compute_objective, step as delta_step  # noqa: E402
from eden_rl.grading import grade_episode  # noqa: E402
from eden_rl.receipts import ReceiptBuilder, genesis_entry, turn_record  # noqa: E402
from eden_rl.rewards import compose as compose_rewards  # noqa: E402
from eden_rl.state import EpisodeKey, canonical_json, genesis_state, sha256_hex  # noqa: E402


def load_config(path: str) -> TaskConfig:
    import yaml

    with open(path, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    rubric = tuple((str(name), str(text)) for name, text in raw["rubric"])
    return TaskConfig(
        task_family=str(raw.get("task_family", "teaching")),
        skill=str(raw.get("skill", "keeping-a-garden-node")),
        rubric=rubric,
        tick_budget=int(raw.get("tick_budget", 12)),
        inadmissible_budget=int(raw.get("inadmissible_budget", 3)),
        completion_threshold=float(raw.get("completion_threshold", 0.75)),
        turn_economy=float(raw.get("turn_economy", 0.01)),
        inadmissible_penalty=float(raw.get("inadmissible_penalty", 0.05)),
        fee_per_act=float(raw.get("fee_per_act", 9.99)),
        lam=float(raw.get("lam", 0.5)),
        frozen_citizen_version=str(raw.get("frozen_citizen_version", "frozen-v1")),
        max_turns=int(raw.get("max_turns", 12)),
    )


def run_episode(config: TaskConfig, acts: list[str], *, world_seed: int, episode_seed: int,
                task_seed: int, policy_id: str) -> dict:
    """Run one scripted episode through the pure core. Returns the run
    bundle: state, grade, composition, receipt, turn records, genesis
    receipt, config hash."""
    seed = {"world_seed": world_seed, "episode_seed": episode_seed}
    config_hash = config.config_hash()
    state = genesis_state(
        world_seed=world_seed,
        episode_seed=episode_seed,
        task_seed=task_seed,
        task_family=config.task_family,
        lam=config.lam,
        frozen_citizen_version=config.frozen_citizen_version,
    )
    episode_key = EpisodeKey(
        world_seed=world_seed,
        episode_seed=episode_seed,
        task_seed=task_seed,
        omega=state.omega,
        lam=config.lam,
        frozen_citizen_version=config.frozen_citizen_version,
        task_family=config.task_family,
    )
    genesis = genesis_entry(
        seed=seed, config_hash=config_hash, genesis_state_hash=state.state_hash()
    )
    builder = ReceiptBuilder(
        episode_id=episode_seed, seed=seed,
        genesis_receipt=genesis["receipt"], config_hash=config_hash,
    )
    for raw in acts:
        if state.outcome != "ongoing":
            break
        tick = state.tick + 1
        parsed = parse_act_text(raw, tick, "citizen")
        if isinstance(parsed, Inadmissible):
            action_canonical = parsed.as_dict()
            stepped = parsed
        else:
            stepped = sign_act(parsed, state.world_seed, state.episode_seed)
            action_canonical = stepped.canonical()
        result = delta_step(state, stepped, config)
        new_state = result.new_state
        record = turn_record(
            episode_id=episode_seed,
            seed=seed,
            turn=new_state.tick,
            action_canonical=action_canonical,
            state_hash=new_state.state_hash(),
            reward_delta=result.reward_delta,
            done=new_state.outcome != "ongoing",
            truncated=(new_state.outcome == "truncated"),
            info_digest=sha256_hex(canonical_json(result.info)),
        )
        builder.add_turn(record)
        state = new_state
    grade = grade_episode(state, config)
    grade_dict = {"objective": grade.objective, "shaping": dict(grade.shaping)}
    composition = compose_rewards(
        objective=grade.objective,
        turns=state.tick,
        inadmissible_count=state.inadmissible_count,
        refusal_count=state.refusal_count,
    )
    receipt = builder.finish(
        grade=grade_dict,
        reward_terms=composition["reward_terms"],
        fee_acts=state.fee_acts,
        fee_per_act=config.fee_per_act,
        end_state_hash=state.state_hash(),
        episode_key=episode_key.as_dict(),
        policy_id=policy_id,
        policy_hash=sha256_hex(policy_id.encode("utf-8")),
    )
    return {
        "state": state,
        "grade": grade_dict,
        "composition": composition,
        "receipt": receipt,
        "turn_records": list(builder.turn_records),
        "genesis_receipt": genesis["receipt"],
        "config_hash": config_hash,
        "episode_key": episode_key.as_dict(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="eden-rl core driver (pure core, no framework)")
    parser.add_argument("--fixture", required=True, help="fixture JSON path")
    parser.add_argument("--config", default=os.path.join(BUILD_ROOT, "configs", "task-teaching-v1.yaml"))
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--policy-id", default="scripted")
    args = parser.parse_args()

    with open(args.fixture, "r", encoding="utf-8") as handle:
        fixture = json.load(handle)
    config = load_config(args.config)
    bundle = run_episode(
        config,
        fixture["acts"],
        world_seed=int(fixture.get("world_seed", 0)),
        episode_seed=int(fixture.get("episode_seed", 0)),
        task_seed=int(fixture.get("task_seed", 0)),
        policy_id=args.policy_id,
    )
    os.makedirs(args.out, exist_ok=True)
    receipt_path = os.path.join(args.out, "receipt.json")
    records_path = os.path.join(args.out, "turn_records.jsonl")
    run_path = os.path.join(args.out, "run.json")
    with open(receipt_path, "w", encoding="utf-8") as handle:
        json.dump(bundle["receipt"], handle, indent=2, sort_keys=True)
        handle.write("\n")
    with open(records_path, "w", encoding="utf-8") as handle:
        for record in bundle["turn_records"]:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    run_summary = {
        "fixture": fixture.get("name"),
        "world_seed": fixture.get("world_seed", 0),
        "episode_seed": fixture.get("episode_seed", 0),
        "task_seed": fixture.get("task_seed", 0),
        "policy_id": args.policy_id,
        "config_hash": bundle["config_hash"],
        "genesis_receipt": bundle["genesis_receipt"],
        "receipt_sha256": sha256_hex(canonical_json(bundle["receipt"])),
        "outcome": bundle["state"].outcome,
        "turns": bundle["state"].tick,
        "objective": bundle["grade"]["objective"],
        "shaping": bundle["grade"]["shaping"],
        "total_reward": bundle["composition"]["total_reward"],
        "fee_acts": bundle["state"].fee_acts,
        "fee_total": round(bundle["state"].fee_acts * config.fee_per_act, 2),
        "inadmissible_count": bundle["state"].inadmissible_count,
        "refusal_count": bundle["state"].refusal_count,
    }
    with open(run_path, "w", encoding="utf-8") as handle:
        json.dump(run_summary, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(run_summary, indent=2, sort_keys=True))
    expected = fixture.get("expected", {})
    mismatches = []
    for key, want in expected.items():
        got = run_summary.get(key)
        if key == "demonstrated":
            from eden_rl.delta import _demonstrated_points  # noqa: E402

            got = list(_demonstrated_points(bundle["state"], config))
        if got != want:
            mismatches.append(f"{key}: got {got!r}, expected {want!r}")
    if mismatches:
        print("FIXTURE MISMATCH:")
        for line in mismatches:
            print("  " + line)
        return 1
    print("FIXTURE PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
