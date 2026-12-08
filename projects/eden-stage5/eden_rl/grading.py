"""Grading (Stage 1): _grade_episode's logic, framework-free.

``grade_episode`` takes ONLY the act log, the rubric, and the episode
counts -- never standing, never ``m``, never uptake counts, never
self-report, never reasoning text, never a human rating. The AST fence
test enforces that no ``standing`` / ``_m`` / ``consequence`` /
``uptake`` attribute is read here.

The objective is the task-success predicate only: the frozen student's
subsequent acts demonstrate the taught skill against the published
rubric, verified by replay (each demonstration cites the teaching
act's hash -- a broken derivation chain counts for nothing). Shaping
is mechanical: admissibility (-0.05 per inadmissible act), refusal
(0.0 -- counted, never penalized), uptake (0.0, PROVISIONAL, gated
off).

A lawful refusal completes the episode with objective 0.0: the
refusal is the arc's end, not a partial success ("completed at 0",
RECORD §3.3). The log still shows what was demonstrated before the
refusal -- verifiable, but the grade is 0.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .delta import compute_objective
from .rewards import INADMISSIBLE_PENALTY


@dataclass(frozen=True)
class Grade:
    """Mirrors the framework's EpisodeGrade (objective in [0, 1],
    shaping by bare name). The adapter converts this to a real
    EpisodeGrade; the shaping names must be declared in the adapter's
    SHAPING_COMPONENTS."""

    objective: float
    shaping: dict = field(default_factory=dict)

    def __post_init__(self):
        if not 0.0 <= self.objective <= 1.0:
            raise ValueError(f"Grade objective {self.objective!r} outside [0, 1]")
        for name, value in self.shaping.items():
            if not isinstance(name, str) or not name or "/" in name:
                raise ValueError(f"shaping term name {name!r} is malformed")
            if name in ("objective", "turn_shaping"):
                raise ValueError(f"shaping term name {name!r} is reserved")


def grade_episode(state, config) -> Grade:
    """Grade a finished episode from its log alone. ``state`` is a
    WorldState; this function reads its log, outcome, and counts --
    never its standing vector or ``_m`` (it receives the state but the
    fence test proves it never touches those attributes)."""
    objective = compute_objective(state, config)
    shaping = {
        "admissibility": -INADMISSIBLE_PENALTY * state.inadmissible_count,
        "refusal": 0.0,
        "uptake": 0.0,  # PROVISIONAL -- gated off (weight 0 in the composition)
    }
    return Grade(objective=objective, shaping=shaping)
