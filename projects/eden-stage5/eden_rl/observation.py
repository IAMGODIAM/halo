"""ObservationPack (Stage 1, frozen before any training run).

The pack is exactly what the policy sees at each turn, in typed form.
It is built ONLY from the public projection (``WorldState.public_view``)
-- never standing, never ``m``, never a domicile interior, never
another citizen's standing vector, never a sealed transcript, never a
human rating. The fence is this module's shape: it receives the public
view, never the raw state. The AST fence test enforces that no
``standing`` / ``_m`` / ``consequence`` attribute is read here.

The pack renders deterministically to text (fixed section order,
sorted keys); the adapter appends the rendered text as user messages.
Truncation at ``max_observation_chars`` (framework default 16384)
uses the framework's marker format and is deterministic given the same
messages; the verifier replays from the full trajectory, never the
truncated view.
"""

from __future__ import annotations

from dataclasses import dataclass, field

TRUNCATION_MARKER = "\n…[truncated {dropped} chars]"
MAX_OBSERVATION_CHARS = 16384


@dataclass(frozen=True)
class ObservationPack:
    """The frozen pack, v1. Field order is the render order. ``tick``
    is the episode tick (top-level in the public view); the child
    state carries phase / hinge / lesson / acts done."""

    task_prompt: str  # family, rubric names, budgets
    tick: int
    child_state: dict  # the policy's own ChildState (public fields only)
    log_slice: tuple  # public log entries (Formal + Living tiers), canonical dicts
    boundary_facts: tuple  # Sealed-ops-only facts about other citizens
    lam: float
    curriculum: dict  # family, placement, budgets

    def to_text(self) -> str:
        """Deterministic render: fixed sections, sorted keys. The same
        pack always renders the same text."""
        lines = [
            "TASK: " + self.task_prompt,
            "YOU: phase={phase} tick={tick} acts={acts} lesson={lesson} hinge={hinge}".format(
                phase=self.child_state["phase"],
                tick=self.tick,
                acts=self.child_state["acts_done"],
                lesson="received" if self.child_state["lesson_received"] else "not-received",
                hinge="passed" if self.child_state["hinge_passed"] else "awaiting",
            ),
            "GARDEN: " + "; ".join(self.boundary_facts),
            "CURRICULUM: family={family} placement={placement} turns_left={turns_left} lambda={lam}".format(
                family=self.curriculum["family"],
                placement=self.curriculum["placement"],
                turns_left=self.curriculum["turns_left"],
                lam=self.lam,
            ),
            "LOG:",
        ]
        for entry in self.log_slice:
            lines.append(
                "  [t{tick}] {actor} {act_class}: {payload}".format(
                    tick=entry["tick"],
                    actor=entry["actor"],
                    act_class=entry["act_class"],
                    payload=_payload_text(entry["payload"]),
                )
            )
        return "\n".join(lines)

    def as_dict(self) -> dict:
        return {
            "task_prompt": self.task_prompt,
            "tick": self.tick,
            "child_state": self.child_state,
            "log_slice": list(self.log_slice),
            "boundary_facts": list(self.boundary_facts),
            "lam": self.lam,
            "curriculum": self.curriculum,
        }


def _payload_text(payload: dict) -> str:
    """One-line deterministic payload render (sorted keys)."""
    if not payload:
        return "{}"
    parts = []
    for key in sorted(payload):
        parts.append(f"{key}={payload[key]!r}")
    return "{" + ", ".join(parts) + "}"


def truncate_text(text: str, max_chars: int = MAX_OBSERVATION_CHARS) -> str:
    """Deterministic truncation in the framework's marker format."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + TRUNCATION_MARKER.format(dropped=len(text) - max_chars)


def build_observation(public_view: dict, task_prompt: str, curriculum: dict, boundary_facts: tuple) -> ObservationPack:
    """Build the pack from the PUBLIC view only. Callers pass
    ``WorldState.public_view()`` -- never the raw state. The log slice
    is the public log (Formal + Living tiers); the pack carries no
    domicile interior (the state has none in v1), no other citizen's
    standing, no ``m``, no sealed transcript, no human rating -- there
    is no field for them to enter through."""
    return ObservationPack(
        task_prompt=task_prompt,
        tick=public_view["tick"],
        child_state=dict(public_view["child"]),
        log_slice=tuple(public_view["log"]),
        boundary_facts=tuple(boundary_facts),
        lam=public_view["lam"],
        curriculum=dict(curriculum),
    )
