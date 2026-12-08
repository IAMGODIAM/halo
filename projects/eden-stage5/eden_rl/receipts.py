"""Receipts (Stage 1): hash-chained episode receipts, Merkle root
(RFC 9162), genesis entry, receipt log, verification.

Format frozen at Stage 1 (see RECEIPT-FORMAT.md in the scaffold).
Canonical JSON everywhere: sort_keys=True, separators=(",", ":"),
UTF-8, floats via repr. SHA-256 only, never ``hash()``.

Chain link (frozen choice): ``R_k = SHA-256(raw bytes of R_{k-1} ||
canonical_json(T_k))`` -- the previous digest as 32 raw bytes,
concatenated with the canonical turn record.

Merkle construction follows RFC 9162: leaves are the canonical turn
records; at each level, pairs hash left||right; an odd leaf is
duplicated. A root without a count verifies nothing, so the count
travels with it. ``census_summary`` is recomputable from the same
leaf set.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

from .state import canonical_json, sha256_bytes, sha256_hex

ENV_TYPE = "eden_rl"
ENV_VERSION = "0.1.0"
HALO_VERSION = "1.3.0"


def merkle_root(leaves: list[bytes]) -> tuple[str, int]:
    """RFC 9162 Merkle root over the leaf bytes. Returns (root_hex,
    count). The empty tree's root is the SHA-256 of nothing."""
    count = len(leaves)
    if count == 0:
        return sha256_hex(b""), 0
    level = [sha256_bytes(leaf) for leaf in leaves]
    while len(level) > 1:
        nxt = []
        for i in range(0, len(level), 2):
            left = level[i]
            right = level[i + 1] if i + 1 < len(level) else level[i]
            nxt.append(sha256_bytes(left + right))
        level = nxt
    return level[0].hex(), count


def genesis_entry(*, seed: dict, config_hash: str, genesis_state_hash: str) -> dict:
    """R_0: the genesis entry. Pins env_type, env_version,
    halo_version, seed, config_hash, genesis state hash."""
    entry = {
        "env_type": ENV_TYPE,
        "env_version": ENV_VERSION,
        "halo_version": HALO_VERSION,
        "seed": seed,
        "config_hash": config_hash,
        "genesis_state_hash": genesis_state_hash,
    }
    return {"entry": entry, "receipt": sha256_hex(canonical_json(entry))}


def turn_record(*, episode_id: int, seed: dict, turn: int, action_canonical: dict, state_hash: str,
                reward_delta: float, done: bool, truncated: bool, info_digest: str) -> dict:
    """T_k: one turn record. The action is stored in its canonical
    parsed form, not the raw policy string."""
    return {
        "episode_id": episode_id,
        "seed": seed,
        "turn": turn,
        "action_canonical": action_canonical,
        "state_hash": state_hash,
        "reward_delta": reward_delta,
        "done": done,
        "truncated": truncated,
        "info_digest": info_digest,
    }


def chain_step(prev_receipt_hex: str, record: dict) -> str:
    """R_k = SHA-256(raw bytes of R_{k-1} || canonical_json(T_k))."""
    prev_bytes = bytes.fromhex(prev_receipt_hex)
    return sha256_hex(prev_bytes + canonical_json(record))


def census_summary(turn_records: list[dict], grade: dict, fee_acts: int, fee_per_act: float) -> dict:
    """Recomputable from the same leaf set: act counts by class
    (sorted), inadmissible count, refusal count, fee ledger, grade."""
    act_counts: dict[str, int] = {}
    inadmissible = 0
    refusals = 0
    for record in turn_records:
        action = record.get("action_canonical", {})
        act_class = action.get("act_class")
        if act_class is None:
            # An Inadmissible record carries reason_code, not act_class.
            act_class = "⊥"
        act_counts[act_class] = act_counts.get(act_class, 0) + 1
        if act_class == "⊥":
            inadmissible += 1
        if act_class == "refuse":
            refusals += 1
    return {
        "turn_count": len(turn_records),
        "act_counts": {key: act_counts[key] for key in sorted(act_counts)},
        "inadmissible_count": inadmissible,
        "refusal_count": refusals,
        "fee_ledger": {"per_act": fee_per_act, "acts": fee_acts, "total": fee_per_act * fee_acts},
        "grade": grade,
    }


@dataclass
class ReceiptBuilder:
    """Accumulates one episode's receipt: turn records, chain, Merkle
    root, census, grade. A stage without its receipt is not a stage."""

    episode_id: int
    seed: dict
    genesis_receipt: str
    config_hash: str
    prev_receipt_hash: str | None = None

    turn_records: list = field(default_factory=list)
    chain: list = field(default_factory=list)

    def add_turn(self, record: dict) -> str:
        """Append a turn record and advance the chain. Returns R_k."""
        prev = self.chain[-1] if self.chain else self.genesis_receipt
        receipt = chain_step(prev, record)
        self.turn_records.append(record)
        self.chain.append(receipt)
        return receipt

    def finish(self, *, grade: dict, reward_terms: list, fee_acts: int, fee_per_act: float,
               end_state_hash: str, episode_key: dict, policy_id: str, policy_hash: str) -> dict:
        """Close the episode receipt (the checkpoint Omega)."""
        leaves = [canonical_json(record) for record in self.turn_records]
        root, count = merkle_root(leaves)
        census = census_summary(self.turn_records, grade, fee_acts, fee_per_act)
        return {
            "env_type": ENV_TYPE,
            "env_version": ENV_VERSION,
            "halo_version": HALO_VERSION,
            "seed": self.seed,
            "config_hash": self.config_hash,
            "episode_key": episode_key,
            "policy_id": policy_id,
            "policy_hash": policy_hash,
            "turn_count": len(self.turn_records),
            "final_receipt": self.chain[-1] if self.chain else self.genesis_receipt,
            "merkle_root": root,
            "count": count,
            "census_summary": census,
            "grade": grade,
            "reward_terms": reward_terms,
            "end_state_hash": end_state_hash,
            "prev_receipt_hash": self.prev_receipt_hash,
        }


def verify_chain(receipt: dict, turn_records: list[dict], genesis_receipt: str,
                   *, fee_acts: int, fee_per_act: float, grade: dict) -> tuple[bool, str | None]:
    """Recompute the chain from the genesis entry and the stored turn
    records, and the census from the REPLAYED counts (fee_acts,
    fee_per_act, grade come from the replay, never from the receipt --
    a receipt that lied about its own census must not verify against
    itself). Returns (ok, reason_or_None)."""
    prev = genesis_receipt
    for record in turn_records:
        prev = chain_step(prev, record)
    final = prev if turn_records else genesis_receipt
    if final != receipt.get("final_receipt"):
        return False, "final_receipt mismatch"
    leaves = [canonical_json(record) for record in turn_records]
    root, count = merkle_root(leaves)
    if root != receipt.get("merkle_root"):
        return False, "merkle_root mismatch"
    if count != receipt.get("count"):
        return False, "count mismatch"
    census = census_summary(turn_records, grade, fee_acts, fee_per_act)
    if census != receipt.get("census_summary"):
        return False, "census_summary mismatch"
    return True, None


def verify_receipt(receipt: dict, turn_records: list[dict], genesis_receipt: str,
                   *, recomputed_state_hashes: list[str], expected_grade: dict,
                   expected_end_state_hash: str,
                   fee_acts: int, fee_per_act: float) -> dict:
    """The verifier's checks (RECORD §3.4 + Stage 2 end-state check):
    (a) the trajectory, replayed from seed + act log -- each recomputed
    state hash is compared per turn, and the FIRST diverging turn is
    named; (b) the grade, re-derived from the replayed trajectory
    alone; (c) the receipt chain, from its genesis entry; (d) the
    end state -- the receipt's ``end_state_hash`` must equal the
    recomputed final state hash (Stage 2 fix: before Stage 2 this
    field was never read, so a receipt asserting a wrong end state
    passed verification). Returns PASS/FAIL per check; a single FAIL
    voids the claim. ``expected_end_state_hash`` is required: a
    verifier that does not know the recomputed end state cannot
    claim to have checked it."""
    trajectory_ok: str | bool = True
    first_divergence: str | None = None
    for i, record in enumerate(turn_records):
        if i >= len(recomputed_state_hashes) or recomputed_state_hashes[i] != record.get("state_hash"):
            trajectory_ok = False
            first_divergence = f"turn {record.get('turn', i)} state_hash mismatch"
            break
    chain_ok, chain_reason = verify_chain(
        receipt, turn_records, genesis_receipt,
        fee_acts=fee_acts, fee_per_act=fee_per_act, grade=expected_grade,
    )
    grade_ok = receipt.get("grade") == expected_grade
    end_state_ok = receipt.get("end_state_hash") == expected_end_state_hash
    return {
        "trajectory": "PASS" if trajectory_ok is True else f"FAIL ({first_divergence})",
        "chain": "PASS" if chain_ok else f"FAIL ({chain_reason})",
        "grade": "PASS" if grade_ok else "FAIL (grade mismatch)",
        "end_state": "PASS" if end_state_ok else "FAIL (end_state_hash mismatch)",
        "verdict": "PASS" if (trajectory_ok is True and chain_ok and grade_ok and end_state_ok) else "FAIL",
    }
