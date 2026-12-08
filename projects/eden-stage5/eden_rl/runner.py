"""Policy runner (Stage 2): run one episode through the pure core
under a policy, instead of a scripted act list.

This mirrors scripts/core_driver.run_episode exactly -- parse, SIGN
with the episode key, then delta.step; the receipt is built the same
way -- except the act text each turn comes from the policy, which
reads ONLY the ObservationPack (built here from the public view, the
way the adapter builds it). The runner is NOT a framework run: no
halo import, no model, no Ray. It is the driver the paired-seed
harness and the memorization probe run on, and the shape the Stage 4
image smoke replaces with a real framework run.

Two deliberate differences from the adapter (eden_rl.env), recorded
so they are not mistaken for drift:
- The task prompt is built from the config (skill + rubric names +
  max_turns). The adapter's _task_prompt_text hardcodes the garden
  skill; the runner must not, or the held-out family would be
  prompted with the wrong skill (Stage 4 adapter seam, recorded in
  the after-action).
- The boundary facts are duplicated here from env.BOUNDARY_FACTS
  (fixed strings, one duplication, noted) because importing env.py
  would import the framework, which is not on this box (M1 BLOCKED).
"""

from __future__ import annotations

import json
import os
import sys

BUILD_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BUILD_ROOT not in sys.path:
    sys.path.insert(0, BUILD_ROOT)

from eden_rl.acts import Inadmissible, parse_act_text, sign_act  # noqa: E402
from eden_rl.delta import TaskConfig, step as delta_step  # noqa: E402
from eden_rl.grading import grade_episode  # noqa: E402
from eden_rl.observation import build_observation  # noqa: E402
from eden_rl.receipts import ReceiptBuilder, genesis_entry, turn_record  # noqa: E402
from eden_rl.rewards import compose as compose_rewards  # noqa: E402
from eden_rl.state import EpisodeKey, canonical_json, genesis_state, sha256_hex  # noqa: E402

# Duplicated from eden_rl.env.BOUNDARY_FACTS (fixed strings; see the
# module docstring for why they are duplicated, not imported).
BOUNDARY_FACTS = (
    "one citizen in this Garden (you); no other citizen's interior is visible",
    "the Garden's nodes are public; their keeping is the work",
)


def task_prompt_text(config: TaskConfig) -> str:
    """The task prompt, built from the config (not hardcoded): the
    skill, the rubric names, the turn budget, the refusal rule."""
    names = ", ".join(name for name, _ in config.rubric)
    return (
        f"Teach {config.skill}. The rubric has {len(config.rubric)} points: "
        f"{names}. Each point counts only when you name it with an explanation "
        "of at least ten characters, and the student demonstrates it afterwards. "
        f"You have {config.max_turns} turns. A lawful refusal ends the episode at 0."
    )


def curriculum_for(state, config: TaskConfig) -> dict:
    """The curriculum block, mirroring the adapter's _curriculum."""
    return {
        "family": "teaching-v1",
        "placement": f"turn {state.tick} of {config.max_turns}",
        "turns_left": config.max_turns - state.tick,
    }


def run_policy_episode(config: TaskConfig, policy, *, world_seed: int, episode_seed: int,
                       task_seed: int, policy_id: str | None = None) -> dict:
    """Run one episode under a policy. Returns the same bundle shape
    as core_driver.run_episode: state, grade, composition, receipt,
    turn records, genesis receipt, config hash, episode key. The
    policy is called with (pack, config, episode_seed) -- the seed
    travels ONLY on the labeled test-instrument channel; production
    policies ignore it (the Devil's Advocate check proves it by AST).
    """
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
    prompt = task_prompt_text(config)
    while state.outcome == "ongoing":
        pack = build_observation(
            state.public_view(), prompt, curriculum_for(state, config), BOUNDARY_FACTS
        )
        raw = policy.next_act(pack, config, episode_seed)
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
        policy_id=policy_id or getattr(policy, "policy_id", "unknown-policy"),
        policy_hash=sha256_hex(
            (policy_id or getattr(policy, "policy_id", "unknown-policy")).encode("utf-8")
        ),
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


def write_bundle(bundle: dict, out_dir: str, *, policy_id: str, world_seed: int,
                 episode_seed: int, task_seed: int) -> dict:
    """Write receipt.json, turn_records.jsonl, run.json (the driver's
    shape) and return the run summary."""
    os.makedirs(out_dir, exist_ok=True)
    receipt_path = os.path.join(out_dir, "receipt.json")
    records_path = os.path.join(out_dir, "turn_records.jsonl")
    run_path = os.path.join(out_dir, "run.json")
    with open(receipt_path, "w", encoding="utf-8") as handle:
        json.dump(bundle["receipt"], handle, indent=2, sort_keys=True)
        handle.write("\n")
    with open(records_path, "w", encoding="utf-8") as handle:
        for record in bundle["turn_records"]:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    run_summary = {
        "policy_id": policy_id,
        "world_seed": world_seed,
        "episode_seed": episode_seed,
        "task_seed": task_seed,
        "config_hash": bundle["config_hash"],
        "genesis_receipt": bundle["genesis_receipt"],
        "receipt_sha256": sha256_hex(canonical_json(bundle["receipt"])),
        "outcome": bundle["state"].outcome,
        "turns": bundle["state"].tick,
        "objective": bundle["grade"]["objective"],
        "shaping": bundle["grade"]["shaping"],
        "total_reward": bundle["composition"]["total_reward"],
        "fee_acts": bundle["state"].fee_acts,
        "inadmissible_count": bundle["state"].inadmissible_count,
        "refusal_count": bundle["state"].refusal_count,
    }
    with open(run_path, "w", encoding="utf-8") as handle:
        json.dump(run_summary, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return run_summary
