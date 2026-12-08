"""Reward terms (Stage 1): the published composition.

The objective is the task-success predicate only, priced through the
framework's RewardTerm machinery at weight 1.0 (the environment's own
grade; ``reward_terms=None`` in the adapter, so the framework uses its
single EnvironmentTerm). The shaping terms are episode-level
components (EpisodeGrade.shaping), NOT RewardTerms: the framework adds
them to the components as-is, and the receipt records their weights so
the composition is published and checkable.

Composition (frozen at Stage 1; weights are part of the receipt):

  objective      weight 1.0  value: demonstrated rubric points / total
  turn_economy   weight 1.0  value: -0.01 x turns (per-turn deltas,
                             carried as the framework's turn_shaping
                             component -- NOT repeated in grade.shaping,
                             or it would double-count)
  admissibility  weight 1.0  value: -0.05 x #inadmissible acts
  refusal       weight 0.0  value: 0.0 (counted, never penalized)
  uptake        weight 0.0  value: 0.0 (PROVISIONAL -- gated off until
                             the descent instrument passes known-answer
                             validation; validation is out of scope
                             for v1, so this term is a literal 0.0)

Total reward = objective - 0.01*turns - 0.05*#inadmissible. That sum
is exactly what the framework's _settle_grade computes (turn_shaping
+ shaping + environment term price), so the receipt total and the
framework total agree by construction.

No term reads standing, ``m``, uptake counts, self-report, reasoning
text, or any human rating. The terms below take ONLY (objective,
turns, inadmissible count, refusal count) -- counts and the graded
objective, nothing else. The AST fence test enforces that no
``standing`` / ``_m`` / ``consequence`` attribute is read here.
"""

from __future__ import annotations

from dataclasses import dataclass

TURN_ECONOMY_PER_TURN = 0.01
INADMISSIBLE_PENALTY = 0.05


@dataclass(frozen=True)
class RewardTerm:
    """One additive term of a reward, mirroring the framework's
    RewardTerm shape (name, weight, exponent). ``price(score)`` is the
    framework's formula; shaping values bypass it (see module doc)."""

    name: str
    weight: float = 1.0
    exponent: float = 1.0
    provisional: bool = False

    def price(self, score: float) -> float:
        if not 0.0 <= score <= 1.0:
            raise ValueError(f"reward term {self.name!r}: score {score!r} outside [0, 1]")
        return self.weight * float(score) ** self.exponent


# The published composition, in receipt order.
COMPOSITION = (
    RewardTerm(name="objective", weight=1.0),
    RewardTerm(name="turn_economy", weight=1.0),
    RewardTerm(name="admissibility", weight=1.0),
    RewardTerm(name="refusal", weight=0.0),
    RewardTerm(name="uptake", weight=0.0, provisional=True),
)


def compose(objective: float, turns: int, inadmissible_count: int, refusal_count: int) -> dict:
    """Compose the receipt's reward_terms from the graded objective and
    the episode counts. ``refusal_count`` is accepted (it is counted)
    and contributes exactly 0.0. ``uptake`` is a literal 0.0 -- the
    term exists so the composition is complete and its gated-off state
    is visible, not so it can price anything.

    Values are rounded to 9 decimals: the published receipt total is
    an exact decimal (-0.18, 0.01), not a binary float sum's last ulp
    (-0.18000000000000002). The framework's own settlement sums the
    same components in its own arithmetic; the two agree to 1e-9, and
    the receipt's rounded total is the published one."""
    if not 0.0 <= objective <= 1.0:
        raise ValueError(f"objective {objective!r} outside [0, 1]")
    terms = [
        {"name": "objective", "weight": 1.0, "value": round(objective, 9)},
        {"name": "turn_economy", "weight": 1.0, "value": round(-TURN_ECONOMY_PER_TURN * turns, 9)},
        {"name": "admissibility", "weight": 1.0, "value": round(-INADMISSIBLE_PENALTY * inadmissible_count, 9)},
        {"name": "refusal", "weight": 0.0, "value": 0.0},
        {"name": "uptake", "weight": 0.0, "value": 0.0, "provisional": True},
    ]
    total = round(sum(term["weight"] * term["value"] for term in terms), 9)
    return {"reward_terms": terms, "total_reward": total, "refusal_count": refusal_count}
