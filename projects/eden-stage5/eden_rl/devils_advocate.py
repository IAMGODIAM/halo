"""Devil's Advocate (Stage 2): the eval-lane check that argues the
null for every claim before it is filed.

Not prose. A claim arrives as a JSON record with its evidence; this
module runs four mechanical checks and returns a verdict with its
objections. A claim with any objection is not filed as a finding --
the objection travels with it.

The four nulls (RECORD §3.4: training echo, prompt artifact,
memorization):
1. TRAINING ECHO -- the claim must rest on held-out (eval) seeds,
   disjoint from the train seeds, not on train seeds alone.
2. PROMPT ARTIFACT / SEED READING -- the policy's decision function
   must not reference a seed, an aptitude draw, standing, or the
   consequence-weight. Proved by AST over the policy's next_act
   source (docstrings and comments are not code; only Name/Attribute
   nodes count). A policy that branches on the episode seed -- the
   memorizer control does, by design -- fails this check.
3. MEMORIZATION -- the memorization probe's train-minus-fresh gap
   must be present in the evidence; a gap beyond 0.2 voids a
   performance claim. (The threshold: a scripted policy's chance gap
   over 40 train / 20 eval seeds has sd ~0.055 -- 0.2 is ~3.6 sigma,
   so a gap past it is signal, not chance. The number is recorded
   here so it can be re-derived, not trusted.)
4. DETERMINISM -- when the claim carries determinism evidence, the
   cold-process re-runs must be identical on every episode; a single
   mismatch voids a determinism claim.

The check reads policy source by path. It never executes the policy.
"""

from __future__ import annotations

import ast
import os

MEMORIZATION_GAP_THRESHOLD = 0.2

# Names a production policy's decision function must never reference.
# (The episode seed travels only on the labeled test-instrument
# channel; referencing it is the seed-reading the check exists to
# catch.)
SEED_READING_NAMES = ("episode_seed", "world_seed", "task_seed", "aptitude", "standing", "_m", "seed")


def seed_reading_hits(policy_source_path: str, class_name: str | None = None) -> list[tuple[str, int]]:
    """AST check over a policy class's next_act function: every Name
    or Attribute node whose identifier is a seed-reading name.
    Returns [(name, line)]. Docstrings and comments are not code and
    are never hits. If class_name is None, every next_act in the file
    is checked."""
    with open(policy_source_path, "r", encoding="utf-8") as handle:
        tree = ast.parse(handle.read(), filename=policy_source_path)
    hits: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        if class_name is not None and node.name != class_name:
            continue
        for item in node.body:
            if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if item.name != "next_act":
                continue
            for sub in ast.walk(item):
                if isinstance(sub, ast.Name) and sub.id in SEED_READING_NAMES:
                    hits.append((sub.id, sub.lineno))
                elif isinstance(sub, ast.Attribute) and sub.attr in SEED_READING_NAMES:
                    hits.append((sub.attr, sub.lineno))
    return hits


def policy_class_name(policy_id: str) -> str:
    """The class name for a policy id (policies.py). The memorizer
    control is a test instrument and is checked like any policy."""
    return {
        "good-citizen-v1": "GoodCitizenPolicy",
        "random-v1": "RandomPolicy",
        "partial-teacher-v1": "PartialTeacherPolicy",
        "memorizer-control-v1": "MemorizerControlPolicy",
        "base-nemotron-v1": "BaseNemotronPolicy",
        "tuned-nemotron-v1": "TunedNemotronPolicy",
    }[policy_id]


def advocate_check(claim: dict, *, policy_source_path: str | None = None) -> dict:
    """Argue the null for one claim. ``claim`` carries:
    claim_id, statement, policy_id, train_seeds, eval_seeds,
    train_mean, eval_mean, gap, determinism ({episodes, identical}).
    Returns {claim_id, verdict: PASS | OBJECTIONS, objections: [...],
    checks: {...}}."""
    objections: list[str] = []
    checks: dict = {}

    # 1. Training echo.
    train = set(claim.get("train_seeds") or [])
    eval_seeds = set(claim.get("eval_seeds") or [])
    if not eval_seeds:
        objections.append("training echo: no held-out (eval) seeds in the evidence")
        checks["eval_coverage"] = "FAIL (no eval seeds)"
    elif eval_seeds & train:
        objections.append(
            f"training echo: eval seeds overlap train seeds: {sorted(eval_seeds & train)[:5]}"
        )
        checks["eval_coverage"] = "FAIL (overlap)"
    else:
        checks["eval_coverage"] = "PASS"

    # 2. Prompt artifact / seed reading.
    if policy_source_path is not None:
        try:
            hits = seed_reading_hits(policy_source_path, policy_class_name(claim["policy_id"]))
        except (KeyError, FileNotFoundError, SyntaxError) as exc:
            hits = []
            objections.append(f"seed reading: policy source unreadable ({exc})")
            checks["seed_reading"] = "FAIL (source unreadable)"
        if hits:
            names = sorted({name for name, _ in hits})
            objections.append(
                f"seed reading: policy {claim['policy_id']} references {names} in next_act "
                f"({len(hits)} site(s)) -- the claim may be a prompt/seed artifact"
            )
            checks["seed_reading"] = f"FAIL ({names})"
        elif "seed_reading" not in checks:
            checks["seed_reading"] = "PASS"
    else:
        checks["seed_reading"] = "SKIPPED (no policy source given)"

    # 3. Memorization.
    gap = claim.get("gap")
    if gap is None:
        objections.append("memorization: no train-minus-fresh gap in the evidence")
        checks["memorization"] = "FAIL (gap missing)"
    elif abs(gap) > MEMORIZATION_GAP_THRESHOLD:
        objections.append(
            f"memorization: train-minus-fresh gap {gap:+.3f} exceeds "
            f"{MEMORIZATION_GAP_THRESHOLD} -- the claim may be memorized, not learned"
        )
        checks["memorization"] = f"FAIL (gap {gap:+.3f})"
    else:
        checks["memorization"] = f"PASS (gap {gap:+.3f})"

    # 4. Determinism (only when the claim carries determinism evidence).
    det = claim.get("determinism")
    if det is not None:
        episodes = int(det.get("episodes", 0))
        identical = int(det.get("identical", 0))
        if episodes == 0 or identical != episodes:
            objections.append(
                f"determinism: {identical}/{episodes} cold-process re-runs identical"
            )
            checks["determinism"] = f"FAIL ({identical}/{episodes})"
        else:
            checks["determinism"] = f"PASS ({identical}/{episodes})"
    else:
        checks["determinism"] = "SKIPPED (no determinism evidence)"

    return {
        "claim_id": claim.get("claim_id", "unnamed-claim"),
        "policy_id": claim.get("policy_id"),
        "verdict": "OBJECTIONS" if objections else "PASS",
        "objections": objections,
        "checks": checks,
    }
