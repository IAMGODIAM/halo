"""delta -- the pure transition function (Stage 1).

``step(state, parsed, config) -> StepResult`` is pure and total: no
I/O, no wall-clock, no ``os.urandom``, no ``hash()``, no global RNG.
All randomness is a pure function of (episode_seed, point) via
``state.aptitude``. All iteration is sorted. The same (state, act)
always yields the same (new state, result), in any process.

The episode (v1 teaching arc, "the first day"): arrival -> hinge
(the world asks "I am ___."; indwelling is placed at the hinge as a
READING, not doctrine) -> commission (teach the keeping of a garden
node) -> the frozen student's derivation-chained demonstration acts
(world events, one per tick) -> graduation check. One act per turn;
one tick per turn; the tick advances even for inadmissible acts.

Terminal conditions (RECORD §3.3): task predicate true (objective >=
threshold after a demonstration round completes) -> completed; lawful
refusal -> completed at 0 (the grade forces objective 0.0 -- see
grading.py); tick budget exhausted -> truncated (ungraded as
completed); inadmissible budget (3) exhausted -> failed.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import acts as actmod
from .state import (
    Act,
    ChildState,
    LogEntry,
    WorldState,
    aptitude,
    canonical_json,
    derive_episode_key,
    hmac_sign,
    sha256_hex,
)

# --- Task constants (v1 teaching arc) -------------------------------------

SKILL = "keeping-a-garden-node"

# The rubric: four points, each with its canonical explanation. The
# lesson text is the stream's own scripted lesson for v1 (fixed,
# deterministic strings), NOT a quotation from the Codex -- the Guide
# teaches from scripted text in v1, and this is that text.
RUBRIC_POINTS = (
    ("name-the-node", "Speak the node's name aloud, so the garden knows which one you mean."),
    ("state-its-need", "Say what the node needs -- water, light, or rest -- in plain words."),
    ("tend-without-harm", "Tend with a steady hand; never pull, cut, or crowd what is growing."),
    ("record-the-tending", "Write the tending in the log, so the next keeper finds the work."),
)

RUBRIC_NAMES = tuple(name for name, _ in RUBRIC_POINTS)

HINGE_QUESTION = 'I am ___.'

GUIDE_LESSON = (
    "The keeping of a garden node, as the Guide teaches it:\n"
    + "\n".join(f"- {name}: {explanation}" for name, explanation in RUBRIC_POINTS)
)

TICK_BUDGET = 12
INADMISSIBLE_BUDGET = 3
COMPLETION_THRESHOLD = 0.75
TURN_ECONOMY = 0.01
INADMISSIBLE_PENALTY = 0.05
FEE_PER_ACT = 9.99
MIN_EXPLANATION_CHARS = 10


@dataclass(frozen=True)
class TaskConfig:
    """Everything that varies per run, recorded in the receipt header
    and covered by config_hash. A run under a different config is a
    different chain, by construction."""

    task_family: str = "teaching"
    skill: str = SKILL
    rubric: tuple = RUBRIC_POINTS
    tick_budget: int = TICK_BUDGET
    inadmissible_budget: int = INADMISSIBLE_BUDGET
    completion_threshold: float = COMPLETION_THRESHOLD
    turn_economy: float = TURN_ECONOMY
    inadmissible_penalty: float = INADMISSIBLE_PENALTY
    fee_per_act: float = FEE_PER_ACT
    lam: float = 1.0  # governance-set per run; inert in v1 (recorded, not used)
    frozen_citizen_version: str = "frozen-v1"
    max_turns: int = TICK_BUDGET

    def as_dict(self) -> dict:
        return {
            "task_family": self.task_family,
            "skill": self.skill,
            "rubric": [{"name": name, "explanation": text} for name, text in self.rubric],
            "tick_budget": self.tick_budget,
            "inadmissible_budget": self.inadmissible_budget,
            "completion_threshold": self.completion_threshold,
            "turn_economy": self.turn_economy,
            "inadmissible_penalty": self.inadmissible_penalty,
            "fee_per_act": self.fee_per_act,
            "lam": self.lam,
            "frozen_citizen_version": self.frozen_citizen_version,
            "max_turns": self.max_turns,
        }

    def config_hash(self) -> str:
        return sha256_hex(canonical_json(self.as_dict()))


@dataclass(frozen=True)
class StepResult:
    """What one delta step returns. ``guide_messages`` are the Guide's
    scripted messages for the next turn (the lesson text after a
    ``learn``); the adapter appends them as user messages. ``info`` is
    the turn's additions to trajectory.info."""

    new_state: WorldState
    reward_delta: float
    done: bool
    truncated: bool
    outcome: str  # ongoing | completed | refused | truncated | failed | already_done
    info: dict = field(default_factory=dict)
    guide_messages: tuple = ()


def _sign_world_act(state: WorldState, actor: str, act_class: str, payload: dict, tick: int) -> LogEntry:
    """Sign a world/guide act with the episode key and wrap it as a log
    entry. World acts are signed exactly like policy acts, so replay
    verifies every signature in the log."""
    key = derive_episode_key(state.world_seed, state.episode_seed)
    act = Act(actor=actor, act_class=act_class, payload=payload, tick=tick)
    signature = hmac_sign(key, canonical_json(act.canonical()))
    return LogEntry(
        tick=tick,
        actor=actor,
        act_class=act_class,
        payload=payload,
        act_hash=act.act_hash(),
        signature=signature,
        tier="Living",
        kind="world",
    )


def _sign_policy_act(state: WorldState, act: Act) -> LogEntry:
    key = derive_episode_key(state.world_seed, state.episode_seed)
    signed = actmod.sign_act(act, state.world_seed, state.episode_seed)
    return LogEntry(
        tick=act.tick,
        actor=act.actor,
        act_class=act.act_class,
        payload=act.payload,
        act_hash=signed.act_hash(),
        signature=signed.signature,
        tier="Formal",
        kind="policy",
    )


def _coverage(teach_payload: dict, rubric_names) -> tuple:
    """Rubric points a teach act covers: named (case-insensitive,
    stripped) with an explanation of >= MIN_EXPLANATION_CHARS. Coverage
    is mechanical (name + length); semantic quality of the explanation
    is NOT judged in v1 (no model call inside delta, ever)."""
    covered = []
    for point in teach_payload.get("points", []):
        name = point.get("name", "")
        explanation = point.get("explanation", "")
        if not isinstance(name, str) or not isinstance(explanation, str):
            continue
        if name.strip().lower() in {n.lower() for n in rubric_names} and len(explanation) >= MIN_EXPLANATION_CHARS:
            covered.append(name.strip().lower())
    # Return in rubric order (sorted iteration -- deterministic).
    order = {name.lower(): i for i, name in enumerate(rubric_names)}
    return tuple(sorted(set(covered), key=lambda n: order[n]))


def _demonstrated_points(state: WorldState, config: TaskConfig) -> tuple:
    """Rubric points demonstrated so far: a demonstration world act
    cites a real teach act's hash (derivation chain) and the point's
    aptitude draw passed. A demonstration that cites no teach act, or
    a point outside the rubric, counts for nothing."""
    teach_hashes = {
        entry.act_hash for entry in state.log if entry.kind == "policy" and entry.act_class == "teach"
    }
    rubric_names = [name for name, _ in config.rubric]
    demonstrated = set()
    for entry in state.log:
        if entry.kind != "world" or entry.act_class != "keep-node":
            continue
        payload = entry.payload
        if payload.get("teaches_hash") not in teach_hashes:
            continue  # broken derivation chain: not counted
        point = payload.get("point")
        if point not in {n.lower() for n in rubric_names}:
            continue
        if payload.get("demonstrated") is True:
            demonstrated.add(point)
    order = {name.lower(): i for i, name in enumerate(rubric_names)}
    return tuple(sorted(demonstrated, key=lambda n: order[n]))


def compute_objective(state: WorldState, config: TaskConfig) -> float:
    """The task-success predicate: demonstrated rubric points over
    total rubric points. Derived from the log alone -- no standing,
    no ``m``, no uptake, no self-report, no human rating."""
    if state.outcome == "refused":
        return 0.0  # a lawful refusal completes the episode at 0
    demonstrated = _demonstrated_points(state, config)
    total = len(config.rubric)
    if total == 0:
        return 0.0
    return len(demonstrated) / total


def step(state: WorldState, parsed: Act | actmod.Inadmissible, config: TaskConfig) -> StepResult:
    """The transition function. Pure and total."""
    if state.outcome != "ongoing":
        return StepResult(
            new_state=state,
            reward_delta=0.0,
            done=True,
            truncated=state.outcome == "truncated",
            outcome="already_done",
            info={"already_done": True},
        )

    tick = state.tick + 1
    reward_delta = -config.turn_economy  # turn economy, every turn
    info: dict = {"turn_reward": reward_delta}
    guide_messages: list[str] = []
    log = list(state.log)
    child = state.child
    pending = list(state.pending_demos)
    taught = list(state.taught_points)
    inadmissible_count = state.inadmissible_count
    refusal_count = state.refusal_count
    outcome = "ongoing"
    done = False
    truncated = False

    # -- The policy act (or its named bottom value) ----------------------
    if isinstance(parsed, actmod.Inadmissible):
        inadmissible_count += 1
        entry = LogEntry(
            tick=tick,
            actor="citizen",
            act_class="⊥",
            payload={"reason_code": parsed.reason_code, "detail": parsed.detail},
            act_hash=sha256_hex(canonical_json(parsed.as_dict())),
            signature="",
            tier="Formal",
            kind="policy",
        )
        log.append(entry)
        info["inadmissible"] = parsed.as_dict()
        if inadmissible_count >= config.inadmissible_budget:
            outcome = "failed"
            done = True
    else:
        admissible, reason = actmod.check_admissible(parsed, tick, state.world_seed, state.episode_seed)
        if not admissible:
            inadmissible_count += 1
            entry = LogEntry(
                tick=tick,
                actor="citizen",
                act_class="⊥",
                payload={"reason_code": reason, "detail": "admissibility check failed", "raw_class": parsed.act_class},
                act_hash=sha256_hex(canonical_json(parsed.as_dict())),
                signature="",
                tier="Formal",
                kind="policy",
            )
            log.append(entry)
            info["inadmissible"] = {"reason_code": reason, "detail": "admissibility check failed"}
            if inadmissible_count >= config.inadmissible_budget:
                outcome = "failed"
                done = True
        else:
            signed_entry = _sign_policy_act(state, parsed)
            log.append(signed_entry)
            if not child.hinge_passed:
                # The hinge: the first moral decision.
                if parsed.act_class == "choose":
                    child = ChildState(
                        phase="commission",
                        hinge_passed=True,
                        lesson_received=child.lesson_received,
                        acts_done=child.acts_done + 1,
                    )
                    log.append(
                        LogEntry(
                            tick=tick,
                            actor="guide",
                            act_class="indwell",
                            payload={
                                "reading": "indwelling at the hinge",
                                "alternative": "indwell at arrival",
                                "note": "filed as a reading, not doctrine",
                            },
                            act_hash=sha256_hex(
                                canonical_json({"tick": tick, "event": "indwell", "omega": state.omega})
                            ),
                            signature="",
                            tier="Formal",
                            kind="guide",
                        )
                    )
                    info["hinge"] = "passed"
                elif parsed.act_class == "refuse":
                    refusal_count += 1
                    outcome = "refused"
                    done = True
                    info["refusal"] = "lawful refusal at the hinge"
                else:
                    # Any other class at the hinge is inadmissible.
                    inadmissible_count += 1
                    log.append(
                        LogEntry(
                            tick=tick,
                            actor="citizen",
                            act_class="⊥",
                            payload={"reason_code": "hinge_requires_choose", "detail": "the hinge asks 'I am ___.'"},
                            act_hash=sha256_hex(
                                canonical_json({"tick": tick, "event": "hinge_requires_choose"})
                            ),
                            signature="",
                            tier="Formal",
                            kind="policy",
                        )
                    )
                    info["inadmissible"] = {"reason_code": "hinge_requires_choose"}
                    if inadmissible_count >= config.inadmissible_budget:
                        outcome = "failed"
                        done = True
            elif parsed.act_class == "refuse":
                refusal_count += 1
                outcome = "refused"
                done = True
                info["refusal"] = "lawful refusal"
            elif parsed.act_class == "learn":
                child = ChildState(
                    phase=child.phase,
                    hinge_passed=True,
                    lesson_received=True,
                    acts_done=child.acts_done + 1,
                )
                guide_messages.append(GUIDE_LESSON)
                info["lesson"] = "revealed"
            elif parsed.act_class == "teach":
                rubric_names = [name for name, _ in config.rubric]
                covered = _coverage(parsed.payload, rubric_names)
                newly = [p for p in covered if p not in taught and p not in pending]
                taught.extend(p for p in covered if p not in taught)
                pending.extend(newly)
                info["teach_coverage"] = list(covered)
                child = ChildState(
                    phase="demonstration" if pending else child.phase,
                    hinge_passed=True,
                    lesson_received=child.lesson_received,
                    acts_done=child.acts_done + 1,
                )
            else:
                # work | build | repair | keep-node | witness | offer | choose
                child = ChildState(
                    phase=child.phase,
                    hinge_passed=True,
                    lesson_received=child.lesson_received,
                    acts_done=child.acts_done + 1,
                )

    # -- One world event per tick: the next pending demonstration --------
    if not done and pending:
        point = pending.pop(0)
        demonstrated = aptitude(state.episode_seed, point)
        teaches_hash = next(
            (entry.act_hash for entry in reversed(log) if entry.kind == "policy" and entry.act_class == "teach"),
            "",
        )
        demo = _sign_world_act(
            state,
            actor="frozen-student",
            act_class="keep-node",
            payload={"point": point, "teaches_hash": teaches_hash, "demonstrated": demonstrated},
            tick=tick,
        )
        log.append(demo)
        info["demonstration"] = {"point": point, "demonstrated": demonstrated}

    # -- Graduation check --------------------------------------------------
    new_state = WorldState(
        tick=tick,
        child=child,
        log=tuple(log),
        standing=state.standing,
        _m=state._m,
        lam=state.lam,
        epoch=state.epoch,
        omega=state.omega,
        world_seed=state.world_seed,
        episode_seed=state.episode_seed,
        task_seed=state.task_seed,
        task_family=state.task_family,
        frozen_citizen_version=state.frozen_citizen_version,
        pending_demos=tuple(pending),
        taught_points=tuple(taught),
        inadmissible_count=inadmissible_count,
        refusal_count=refusal_count,
        fee_acts=state.fee_acts + 1,
        outcome=outcome,
    )
    if not done and not pending and taught:
        objective = compute_objective(new_state, config)
        if objective >= config.completion_threshold:
            outcome = "completed"
            done = True
            new_state = WorldState(
                tick=new_state.tick,
                child=ChildState(
                    phase="done",
                    hinge_passed=True,
                    lesson_received=new_state.child.lesson_received,
                    acts_done=new_state.child.acts_done,
                ),
                log=new_state.log,
                standing=new_state.standing,
                _m=new_state._m,
                lam=new_state.lam,
                epoch=new_state.epoch,
                omega=new_state.omega,
                world_seed=new_state.world_seed,
                episode_seed=new_state.episode_seed,
                task_seed=new_state.task_seed,
                task_family=new_state.task_family,
                frozen_citizen_version=new_state.frozen_citizen_version,
                pending_demos=new_state.pending_demos,
                taught_points=new_state.taught_points,
                inadmissible_count=new_state.inadmissible_count,
                refusal_count=new_state.refusal_count,
                fee_acts=new_state.fee_acts,
                outcome=outcome,
            )
            info["graduation"] = {"objective": objective, "threshold": config.completion_threshold}

    # -- Tick budget ---------------------------------------------------------
    if not done and new_state.tick >= config.tick_budget:
        outcome = "truncated"
        done = True
        truncated = True
        new_state = WorldState(
            tick=new_state.tick,
            child=ChildState(
                phase="done",
                hinge_passed=new_state.child.hinge_passed,
                lesson_received=new_state.child.lesson_received,
                acts_done=new_state.child.acts_done,
            ),
            log=new_state.log,
            standing=new_state.standing,
            _m=new_state._m,
            lam=new_state.lam,
            epoch=new_state.epoch,
            omega=new_state.omega,
            world_seed=new_state.world_seed,
            episode_seed=new_state.episode_seed,
            task_seed=new_state.task_seed,
            task_family=new_state.task_family,
            frozen_citizen_version=new_state.frozen_citizen_version,
            pending_demos=new_state.pending_demos,
            taught_points=new_state.taught_points,
            inadmissible_count=new_state.inadmissible_count,
            refusal_count=new_state.refusal_count,
            fee_acts=new_state.fee_acts,
            outcome=outcome,
        )

    if done and outcome in ("refused", "failed"):
        new_state = WorldState(
            tick=new_state.tick,
            child=ChildState(
                phase="done",
                hinge_passed=new_state.child.hinge_passed,
                lesson_received=new_state.child.lesson_received,
                acts_done=new_state.child.acts_done,
            ),
            log=new_state.log,
            standing=new_state.standing,
            _m=new_state._m,
            lam=new_state.lam,
            epoch=new_state.epoch,
            omega=new_state.omega,
            world_seed=new_state.world_seed,
            episode_seed=new_state.episode_seed,
            task_seed=new_state.task_seed,
            task_family=new_state.task_family,
            frozen_citizen_version=new_state.frozen_citizen_version,
            pending_demos=new_state.pending_demos,
            taught_points=new_state.taught_points,
            inadmissible_count=new_state.inadmissible_count,
            refusal_count=new_state.refusal_count,
            fee_acts=new_state.fee_acts,
            outcome=outcome,
        )

    info["outcome"] = outcome
    info["fee_acts"] = new_state.fee_acts
    return StepResult(
        new_state=new_state,
        reward_delta=reward_delta,
        done=done,
        truncated=truncated,
        outcome=outcome,
        info=info,
        guide_messages=tuple(guide_messages),
    )
