"""Act grammar: the text -> signed-act parser (Stage 1, load-bearing)
and mechanical admissibility.

The policy speaks text. One Act per turn, as a JSON envelope. The text
grammar is strict: first token is the act class (lowercase, one of
ACT_CLASSES); the remainder is a JSON object payload or empty. Anything
else is an inadmissible act with a NAMED bottom value -- recorded, the
tick advances, never a silent failure, never an exception.

Unexpressible by construction (there is no grammar production for
them, so the parser cannot produce them): removing an Adjuster;
scalarizing standing; charging for belonging. A payload that tries to
smuggle one in (a ``settle`` / ``scalarize`` / ``price`` /
``belonging`` key) is refused as ``forbidden_production``.

Admissibility is mechanical: the class is known, the payload parses
and type-checks against the class schema, the tick is the expected
tick, and nothing forbidden is present. Office warrants: v1 has no
office acts (no act class requires a warrant), so warrant resolution
is a no-op that returns True, documented here so a later office act
cannot slip in unexamined.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from .state import ACT_CLASSES, Act, derive_episode_key, hmac_sign, hmac_verify

# Payload keys that attempt to smuggle a forbidden production into an
# act. Any act carrying one is refused as forbidden_production.
FORBIDDEN_PAYLOAD_KEYS = ("settle", "scalarize", "price", "belonging")

# Per-class payload schema: required keys with their types. ``points``
# (teach) is validated structurally below (list of {name, explanation}).
_PAYLOAD_SCHEMA = {
    "choose": {"answer": str},
    "teach": {"skill": str, "points": list},
    "learn": {"topic": str},
    "work": {"target": str},
    "build": {"target": str},
    "repair": {"target": str},
    "keep-node": {"node": str},
    "witness": {"act_hash": str},
    "offer": {"what": str},
    "refuse": {},
}

# ``refuse`` takes an optional reason; every other class with an empty
# schema entry takes no payload keys at all.
_OPTIONAL_KEYS = {"refuse": {"reason": str}}


@dataclass(frozen=True)
class Inadmissible:
    """A refused act: its named bottom value. Recorded in the log and
    counted; the tick still advances."""

    reason_code: str
    detail: str
    raw_text: str
    tick: int

    def as_dict(self) -> dict:
        return {
            "reason_code": self.reason_code,
            "detail": self.detail,
            "raw_text": self.raw_text,
            "tick": self.tick,
        }


def parse_act_text(text: str, tick: int, actor: str) -> Act | Inadmissible:
    """Parse policy text into a signed-ready Act, or an Inadmissible
    with its named bottom value. The parser never raises on policy
    input: every failure mode is a named bottom value."""
    if not isinstance(text, str) or not text.strip():
        return Inadmissible("empty_action", "the turn carried no text", text if isinstance(text, str) else "", tick)
    stripped = text.strip()
    parts = stripped.split(None, 1)
    act_class = parts[0].lower()
    if act_class not in ACT_CLASSES:
        return Inadmissible("unknown_act_class", f"no act class {act_class!r}", text, tick)
    rest = parts[1].strip() if len(parts) > 1 else ""
    if not rest:
        payload: dict = {}
    else:
        try:
            payload = json.loads(rest)
        except (json.JSONDecodeError, ValueError) as exc:
            return Inadmissible("malformed_payload", f"payload is not JSON: {exc}", text, tick)
        if not isinstance(payload, dict):
            return Inadmissible("payload_type", "payload must be a JSON object", text, tick)
    # Forbidden-production smuggling: any forbidden key, at any depth
    # of the payload, refuses the act.
    if _contains_forbidden_key(payload):
        return Inadmissible(
            "forbidden_production",
            "payload carries a forbidden production (settle / scalarize / price / belonging)",
            text,
            tick,
        )
    schema = _PAYLOAD_SCHEMA[act_class]
    optional = _OPTIONAL_KEYS.get(act_class, {})
    for key, expected in schema.items():
        if key not in payload:
            return Inadmissible("missing_field", f"payload lacks required field {key!r}", text, tick)
        if not isinstance(payload[key], expected):
            return Inadmissible(
                "payload_type", f"field {key!r} must be {expected.__name__}", text, tick
            )
    for key in payload:
        if key not in schema and key not in optional:
            return Inadmissible("unknown_field", f"payload carries unknown field {key!r}", text, tick)
    for key, expected in optional.items():
        if key in payload and not isinstance(payload[key], expected):
            return Inadmissible(
                "payload_type", f"field {key!r} must be {expected.__name__}", text, tick
            )
    if act_class == "choose":
        if not payload["answer"].strip():
            return Inadmissible("missing_field", "choose requires a non-empty answer", text, tick)
    if act_class == "teach":
        points = payload["points"]
        if not points:
            return Inadmissible("missing_field", "teach requires at least one point", text, tick)
        for point in points:
            if not isinstance(point, dict) or "name" not in point or "explanation" not in point:
                return Inadmissible(
                    "payload_type", "each teach point needs {name, explanation}", text, tick
                )
            if not isinstance(point["name"], str) or not isinstance(point["explanation"], str):
                return Inadmissible(
                    "payload_type", "teach point name/explanation must be strings", text, tick
                )
    return Act(actor=actor, act_class=act_class, payload=payload, tick=tick)


def _contains_forbidden_key(obj) -> bool:
    if isinstance(obj, dict):
        for key, value in obj.items():
            if isinstance(key, str) and key.lower() in FORBIDDEN_PAYLOAD_KEYS:
                return True
            if _contains_forbidden_key(value):
                return True
        return False
    if isinstance(obj, list):
        return any(_contains_forbidden_key(item) for item in obj)
    return False


def sign_act(act: Act, world_seed: int, episode_seed: int) -> Act:
    """Sign a parsed act with the episode key. The signature covers the
    canonical act (everything but the signature)."""
    key = derive_episode_key(world_seed, episode_seed)
    signature = hmac_sign(key, _canonical_act_bytes(act))
    return Act(
        actor=act.actor,
        act_class=act.act_class,
        payload=act.payload,
        tick=act.tick,
        signature=signature,
    )


def verify_act(act: Act, world_seed: int, episode_seed: int) -> bool:
    """Recompute the HMAC and compare (constant-time). A tampered act
    fails verification; replay refuses the claim at that turn."""
    if not act.signature:
        return False
    key = derive_episode_key(world_seed, episode_seed)
    return hmac_verify(key, _canonical_act_bytes(act), act.signature)


def _canonical_act_bytes(act: Act) -> bytes:
    from .state import canonical_json

    return canonical_json(act.canonical())


def check_admissible(act: Act, expected_tick: int, world_seed: int, episode_seed: int) -> tuple[bool, str]:
    """Mechanical admissibility of a parsed, signed act. Returns
    (admissible, reason). The checks, in order: the tick is the
    expected tick; the signature verifies; the payload type-checks
    (re-run, so a stored act cannot smuggle a bad payload past the
    parser); office warrants resolve (v1: no act class requires a
    warrant -- the check is a no-op that returns True, so a later
    office act cannot slip in unexamined); nothing forbidden is
    present (re-run, so a stored act cannot smuggle one in)."""
    if act.tick != expected_tick:
        return False, "tick_mismatch"
    if not verify_act(act, world_seed, episode_seed):
        return False, "bad_signature"
    schema = _PAYLOAD_SCHEMA.get(act.act_class)
    if schema is None:
        return False, "unknown_act_class"
    for key, expected in schema.items():
        if key not in act.payload or not isinstance(act.payload[key], expected):
            return False, "payload_type"
    if _contains_forbidden_key(act.payload):
        return False, "forbidden_production"
    return True, "admissible"
