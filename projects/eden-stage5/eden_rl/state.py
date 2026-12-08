"""Typed state for eden-rl (Stage 0).

Pure stdlib. No halo import anywhere in this module. Canonical JSON
everywhere state is hashed or compared: sort_keys=True,
separators=(",", ":"), UTF-8, floats via repr (shortest round-trip).
``hash()`` is never used for state, receipts, or ordering; only
hashlib SHA-256.

Schema: eden-rl/state/v1. Standing and ``m`` are carried INERT in v1:
their update rule is out of scope (the descent instrument is
UNVALIDATED, rho UNMEASURED), so delta never changes them from their
genesis values, and no reward / grading / observation code may read
them. The read fence is enforced by type boundary (those modules
receive only the public projection / act log) and by the AST fence
test (see fences.py). ``m`` lives as the private field ``_m`` on
WorldState; the public projection excludes it. No constructor that
collapses the standing vector to a scalar exists anywhere in this
package (see fences.py).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import random
from dataclasses import dataclass, field

ENV_TYPE = "eden_rl"
ENV_VERSION = "0.1.0"
HALO_VERSION = "1.3.0"
STATE_SCHEMA = "eden-rl/state/v1"

# The standing domains (the Codex's examples). The domain list is an
# experiment parameter, recorded in the receipt header, not claimed
# canonical.
STANDING_DOMAINS = ("truth", "beauty", "goodness", "craft", "care")

# Act classes v1 (RECORD §3.3). Three things are unexpressible by
# construction: removing an Adjuster (no such verb), scalarizing
# standing (``scalarize`` does not exist as a constructor), charging
# for belonging (no grammar production yields it).
ACT_CLASSES = (
    "choose",
    "work",
    "teach",
    "learn",
    "offer",
    "keep-node",
    "witness",
    "refuse",
    "build",
    "repair",
)

APTITUDE_THRESHOLD = 0.8


def canonical_json(obj) -> bytes:
    """Canonical bytes for hashing/comparison. Dict order is irrelevant;
    sets must never reach this function unsorted (callers sort first)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_bytes(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def hmac_sign(key: bytes, msg: bytes) -> str:
    return hmac.new(key, msg, hashlib.sha256).hexdigest()


def hmac_verify(key: bytes, msg: bytes, signature: str) -> bool:
    expected = hmac.new(key, msg, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature)


def derive_episode_key(world_seed: int, episode_seed: int) -> bytes:
    """The episode signing key, derived deterministically from the seed
    pair. Acts are signed with this key; replay re-derives it."""
    return sha256_bytes(canonical_json({"world_seed": world_seed, "episode_seed": episode_seed}))


def aptitude(episode_seed: int, point_name: str) -> bool:
    """Deterministic aptitude draw for one rubric point: demonstrated
    iff the seeded draw clears the threshold. A pure function of
    (episode_seed, point_name) -- a re-teach of the same point gets the
    same draw, so only covering a NEW point can add to the objective.
    Comparable under paired seeds by construction."""
    seed_material = sha256_hex(
        canonical_json({"episode_seed": episode_seed, "point": point_name})
    )
    draw_seed = int.from_bytes(bytes.fromhex(seed_material[:16]), "big")
    return random.Random(draw_seed).random() < APTITUDE_THRESHOLD


@dataclass(frozen=True)
class Standing:
    """The standing vector over the fixed named domains. Carried inert
    in v1 (genesis values; no validated update rule in scope)."""

    truth: float = 0.0
    beauty: float = 0.0
    goodness: float = 0.0
    craft: float = 0.0
    care: float = 0.0

    def as_dict(self) -> dict:
        return {
            "truth": self.truth,
            "beauty": self.beauty,
            "goodness": self.goodness,
            "craft": self.craft,
            "care": self.care,
        }


@dataclass(frozen=True)
class ChildState:
    """The policy citizen's public state (excludes the domicile
    interior, which never enters any observation)."""

    phase: str = "arrival"  # arrival | hinge | commission | demonstration | done
    hinge_passed: bool = False
    lesson_received: bool = False
    acts_done: int = 0

    def as_dict(self) -> dict:
        return {
            "phase": self.phase,
            "hinge_passed": self.hinge_passed,
            "lesson_received": self.lesson_received,
            "acts_done": self.acts_done,
        }


@dataclass(frozen=True)
class Act:
    """One signed act, as a JSON envelope. ``signature`` is empty until
    the environment signs the parsed act with the episode key."""

    actor: str
    act_class: str
    payload: dict
    tick: int
    signature: str = ""

    def canonical(self) -> dict:
        """The signable form: everything but the signature."""
        return {
            "actor": self.actor,
            "act_class": self.act_class,
            "payload": self.payload,
            "tick": self.tick,
        }

    def act_hash(self) -> str:
        return sha256_hex(canonical_json(self.canonical()))

    def as_dict(self) -> dict:
        d = self.canonical()
        d["signature"] = self.signature
        return d


@dataclass(frozen=True)
class LogEntry:
    """One append-only log entry. ``tier`` is Formal (acts, hinge,
    refusals) or Living (world events, demonstrations) or World (Guide
    messages). ``kind`` is policy | world | guide."""

    tick: int
    actor: str
    act_class: str
    payload: dict
    act_hash: str
    signature: str
    tier: str
    kind: str

    def as_dict(self) -> dict:
        return {
            "tick": self.tick,
            "actor": self.actor,
            "act_class": self.act_class,
            "payload": self.payload,
            "act_hash": self.act_hash,
            "signature": self.signature,
            "tier": self.tier,
            "kind": self.kind,
        }


@dataclass(frozen=True)
class EpisodeKey:
    """The episode key (RECORD §3.4): everything a verifier needs to
    rebuild the episode except the act log itself."""

    world_seed: int
    episode_seed: int
    task_seed: int
    omega: str  # starting checkpoint hash, verified on load
    lam: float  # governance-set per run, never set by a child
    frozen_citizen_version: str
    task_family: str

    def as_dict(self) -> dict:
        return {
            "world_seed": self.world_seed,
            "episode_seed": self.episode_seed,
            "task_seed": self.task_seed,
            "omega": self.omega,
            "lam": self.lam,
            "frozen_citizen_version": self.frozen_citizen_version,
            "task_family": self.task_family,
        }


@dataclass(frozen=True)
class WorldState:
    """The world, as frozen dataclasses (schema eden-rl/state/v1).
    Per-episode state lives on the Trajectory, never on the instance;
    this dataclass IS the per-episode state the adapter stores on the
    trajectory. ``_m`` is the consequence-weight: computed by delta
    (genesis value 0.0 in v1, never changed -- no validated update
    rule), with NO read path outside this module and delta. The public
    projection (``public_view``) excludes it and the standing vector.
    """

    tick: int
    child: ChildState
    log: tuple  # tuple[LogEntry, ...], append-only
    standing: Standing
    _m: float
    lam: float
    epoch: int
    omega: str
    world_seed: int
    episode_seed: int
    task_seed: int
    task_family: str
    frozen_citizen_version: str
    pending_demos: tuple = ()  # rubric points queued for demonstration
    taught_points: tuple = ()  # rubric points covered by a teach act
    inadmissible_count: int = 0
    refusal_count: int = 0
    fee_acts: int = 0  # policy acts so far; ledger only (9.99 each)
    outcome: str = "ongoing"  # ongoing | completed | refused | truncated | failed

    def state_hash(self) -> str:
        """SHA-256 of the full canonical state, including standing and
        ``_m`` (they are part of the world even though v1 never moves
        them and nothing reads them)."""
        return sha256_hex(canonical_json(self.as_dict()))

    def as_dict(self) -> dict:
        return {
            "schema": STATE_SCHEMA,
            "tick": self.tick,
            "child": self.child.as_dict(),
            "log": [entry.as_dict() for entry in self.log],
            "standing": self.standing.as_dict(),
            "m": self._m,
            "lam": self.lam,
            "epoch": self.epoch,
            "omega": self.omega,
            "world_seed": self.world_seed,
            "episode_seed": self.episode_seed,
            "task_seed": self.task_seed,
            "task_family": self.task_family,
            "frozen_citizen_version": self.frozen_citizen_version,
            "pending_demos": sorted(self.pending_demos),
            "taught_points": sorted(self.taught_points),
            "inadmissible_count": self.inadmissible_count,
            "refusal_count": self.refusal_count,
            "fee_acts": self.fee_acts,
            "outcome": self.outcome,
        }

    def public_view(self) -> dict:
        """The public projection: everything an observation, a reward
        term, or a grader may read. Standing and ``m`` are NOT here --
        the fence is this function's shape, enforced by the AST fence
        test (no ``standing`` / ``_m`` attribute access in
        observation.py, rewards.py, grading.py)."""
        return {
            "schema": STATE_SCHEMA,
            "tick": self.tick,
            "child": self.child.as_dict(),
            "log": [entry.as_dict() for entry in self.log],
            "lam": self.lam,
            "epoch": self.epoch,
            "omega": self.omega,
            "task_family": self.task_family,
            "pending_demos": sorted(self.pending_demos),
            "taught_points": sorted(self.taught_points),
            "inadmissible_count": self.inadmissible_count,
            "refusal_count": self.refusal_count,
            "fee_acts": self.fee_acts,
            "outcome": self.outcome,
        }


def genesis_state(
    *,
    world_seed: int,
    episode_seed: int,
    task_seed: int,
    task_family: str,
    lam: float,
    frozen_citizen_version: str,
) -> WorldState:
    """The pinned starting checkpoint Omega: hash-verified on load by
    the adapter. Genesis values: standing zero, ``m`` 0.0 (inert in v1),
    epoch 0, tick 0, empty log."""
    omega = sha256_hex(
        canonical_json(
            {
                "schema": STATE_SCHEMA,
                "world_seed": world_seed,
                "episode_seed": episode_seed,
                "task_seed": task_seed,
                "task_family": task_family,
                "lam": lam,
                "frozen_citizen_version": frozen_citizen_version,
                "epoch": 0,
            }
        )
    )
    return WorldState(
        tick=0,
        child=ChildState(),
        log=(),
        standing=Standing(),
        _m=0.0,
        lam=lam,
        epoch=0,
        omega=omega,
        world_seed=world_seed,
        episode_seed=episode_seed,
        task_seed=task_seed,
        task_family=task_family,
        frozen_citizen_version=frozen_citizen_version,
    )
