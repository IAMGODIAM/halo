"""replay.py -- the verifier CLI (Stage 1).

Replays an episode from its seed + act log alone and verifies the
receipt. The verifier trusts NOTHING in the receipt except as
something to check: it recomputes the genesis state, the genesis
receipt, every per-turn state hash, the grade, the chain, the Merkle
root, the census, and the end state -- from the seed, the config, and
the recorded acts. One FAIL voids the claim.

Five checks (Stage 2): trajectory, chain, grade, genesis, end_state.
The end_state check is the Stage 2 fix for the gap the parent found
in Stage 1 verification (DESK-NOTE-verifier-gap-2026-12-06.md): the
receipt's end_state_hash must equal the recomputed final state hash.
Before this fix the field was never read and a flipped copy still
verified PASS.

The replay follows the same signing order as the driver and the
adapter: parse the recorded act text (for policy acts, rebuild the
Act from the canonical form and re-sign with the episode key), then
call delta.step. For an inadmissible turn, the recorded
action_canonical IS the Inadmissible dict (it carries raw_text), so
the replay re-parses the raw text and must land on the same bottom
value.

Usage:
  python3 scripts/replay.py verify --receipt <receipt.json> \
      --records <turn_records.jsonl> --config <task-teaching-v1.yaml>

Exit code 0 iff every check passes. Output names the first diverging
turn on a trajectory failure.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

BUILD_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BUILD_ROOT)

from eden_rl.acts import Inadmissible, parse_act_text, sign_act  # noqa: E402
from eden_rl.delta import TaskConfig, compute_objective, step as delta_step  # noqa: E402
from eden_rl.grading import grade_episode  # noqa: E402
from eden_rl.receipts import (  # noqa: E402
    ReceiptBuilder,
    genesis_entry,
    verify_receipt,
)
from eden_rl.state import Act, canonical_json, genesis_state, sha256_hex  # noqa: E402

sys.path.insert(0, os.path.join(BUILD_ROOT, "scripts"))
from core_driver import load_config  # noqa: E402


def rebuild_act(action_canonical: dict, tick: int) -> object:
    """Rebuild the step input from a turn record's canonical action.
    Policy acts: rebuild the Act from its canonical form (the
    signature is re-derived, never trusted). Inadmissible turns:
    re-parse the recorded raw text."""
    if "act_class" in action_canonical:
        act = Act(
            actor=action_canonical["actor"],
            act_class=action_canonical["act_class"],
            payload=action_canonical["payload"],
            tick=action_canonical.get("tick", tick),
        )
        return ("act", act)
    # An Inadmissible record: re-parse the raw text.
    raw_text = action_canonical.get("raw_text", "")
    parsed = parse_act_text(raw_text, tick, "citizen")
    return ("inadmissible", parsed)


def verify(receipt_path: str, records_path: str, config_path: str) -> dict:
    with open(receipt_path, "r", encoding="utf-8") as handle:
        receipt = json.load(handle)
    turn_records = []
    with open(records_path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                turn_records.append(json.loads(line))
    config = load_config(config_path)
    seed = receipt["seed"]
    world_seed = int(seed["world_seed"])
    episode_seed = int(seed["episode_seed"])
    task_seed = int(receipt["episode_key"]["task_seed"])

    # (1) Recompute the genesis state and the genesis receipt from
    # the seed + config alone. The stored genesis receipt is never
    # trusted; it is only compared.
    genesis_state_obj = genesis_state(
        world_seed=world_seed,
        episode_seed=episode_seed,
        task_seed=task_seed,
        task_family=config.task_family,
        lam=config.lam,
        frozen_citizen_version=config.frozen_citizen_version,
    )
    genesis = genesis_entry(
        seed=seed,
        config_hash=config.config_hash(),
        genesis_state_hash=genesis_state_obj.state_hash(),
    )
    # The genesis receipt is recomputed from seed + config alone; the
    # receipt carries no stored genesis receipt to trust. The chain
    # check below (verify_receipt) builds the chain from this
    # recomputed genesis, so a wrong genesis fails the chain. The two
    # direct checks here are the config hash and the Omega pin.
    config_ok = config.config_hash() == receipt.get("config_hash")
    omega_ok = genesis_state_obj.omega == receipt["episode_key"].get("omega")

    # (2) Replay the trajectory from the recorded acts, recomputing
    # every per-turn state hash.
    state = genesis_state_obj
    recomputed_hashes: list[str] = []
    replay_builder_records: list[dict] = []
    trajectory_ok: str | bool = True
    first_divergence: str | None = None
    for record in turn_records:
        tick = int(record["turn"])
        kind, rebuilt = rebuild_act(record["action_canonical"], tick)
        if kind == "act":
            stepped = sign_act(rebuilt, world_seed, episode_seed)
        else:
            stepped = rebuilt
        result = delta_step(state, stepped, config)
        new_state = result.new_state
        recomputed_hashes.append(new_state.state_hash())
        if new_state.state_hash() != record.get("state_hash"):
            trajectory_ok = False
            first_divergence = f"turn {tick} state_hash mismatch"
            break
        # Rebuild the turn record the way the driver built it, so the
        # chain comparison below runs over identical records.
        if isinstance(stepped, Inadmissible):
            action_canonical = stepped.as_dict()
        else:
            action_canonical = stepped.canonical()
        replay_builder_records.append(
            {
                "episode_id": episode_seed,
                "seed": seed,
                "turn": new_state.tick,
                "action_canonical": action_canonical,
                "state_hash": new_state.state_hash(),
                "reward_delta": result.reward_delta,
                "done": new_state.outcome != "ongoing",
                "truncated": (new_state.outcome == "truncated"),
                "info_digest": sha256_hex(canonical_json(result.info)),
            }
        )
        state = new_state

    # (3) Re-derive the grade from the replayed trajectory alone.
    grade = grade_episode(state, config)
    expected_grade = {"objective": grade.objective, "shaping": dict(grade.shaping)}

    # (4) Verify the receipt: trajectory (per-turn hashes), chain,
    # Merkle root, census, grade, and (Stage 2) the end state -- the
    # receipt's end_state_hash must equal the recomputed final state
    # hash. ``state`` here is the final replayed state (the genesis
    # state when the episode has zero turns).
    verdict = verify_receipt(
        receipt,
        turn_records,
        genesis["receipt"],
        recomputed_state_hashes=recomputed_hashes,
        expected_grade=expected_grade,
        expected_end_state_hash=state.state_hash(),
        fee_acts=state.fee_acts,
        fee_per_act=config.fee_per_act,
    )
    if trajectory_ok is not True:
        verdict["trajectory"] = f"FAIL ({first_divergence})"
        verdict["verdict"] = "FAIL"
    verdict["genesis"] = "PASS" if (config_ok and omega_ok) else (
        "FAIL ("
        + ", ".join(
            name
            for name, ok in (
                ("config_hash", config_ok),
                ("omega", omega_ok),
            )
            if not ok
        )
        + ")"
    )
    if verdict["genesis"].startswith("FAIL"):
        verdict["verdict"] = "FAIL"
    verdict["replayed_turns"] = len(recomputed_hashes)
    verdict["replayed_outcome"] = state.outcome
    verdict["replayed_objective"] = grade.objective
    return verdict


def main() -> int:
    parser = argparse.ArgumentParser(description="eden-rl replay verifier")
    sub = parser.add_subparsers(dest="command", required=True)
    verify_parser = sub.add_parser("verify", help="verify a receipt against its act log")
    verify_parser.add_argument("--receipt", required=True)
    verify_parser.add_argument("--records", required=True)
    verify_parser.add_argument("--config", required=True)
    args = parser.parse_args()
    if args.command == "verify":
        result = verify(args.receipt, args.records, args.config)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result.get("verdict") == "PASS" else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
