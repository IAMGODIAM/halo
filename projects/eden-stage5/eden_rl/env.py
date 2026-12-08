"""eden_rl.env -- the framework adapter (Stage 0/1).

The real adapter: ``EdenRLEnvironment(EnvironmentBase)``. It will NOT
import on this box: the framework (torch, transformers, ray) is not
installed, and the brief forbids faking it. This module is therefore
verified by py_compile plus an AST check that every halo name it uses
is in the verified interface list (see tests/test_env_interface.py).
It resolves by name in the Stage 4 image smoke, where M1's
registration proof lands.

Verified interface used here (read firsthand from the framework's own
sources at halo-private head 9d99d965 -- messages.py and
episode_scoring.py read in full this session; environment_base.py,
terms.py, episode_keys.py, registry read in the earlier session):
  halo.environments.base.EnvironmentBase
    - __init__(max_turns=10, max_observation_chars=16384, reward_terms=None, **)
      rejects unknown kwargs (TypeError); max_turns < 1 raises ValueError
    - abstract _reset_single(prompt, context) -> Trajectory
    - abstract _step_single(trajectory, action, context) -> StepOutcome
    - abstract _grade_episode(trajectory, context) -> EpisodeGrade
    - DEFAULT_MAX_TURNS = 10; requires_answer = False;
      rewrites_history_in_view = False
  halo.environments.episodes.messages
    - Message(role, content); Message.user(content);
      Message.assistant(content); Message.system(content)
    - Trajectory(messages, total_reward, done, truncated, info,
      reasoning_effort); .add_message(message);
      .append_to_last_user(text); .last_assistant_message();
      .num_turns
    - StepOutcome(trajectory, reward, done, truncated, info)
    - TRUNCATION_MARKER == "\\n…[truncated {dropped} chars]"
  halo.environments.episodes.episode_scoring
    - EpisodeGrade(objective in [0, 1], shaping by bare name)
      (objective / "turn_shaping" reserved; "/" forbidden in names;
      shaping values must be finite)
    - EpisodeScoringMixin.SHAPING_COMPONENTS (unioned over the MRO)
    - _settle_grade: components = {turn_shaping: accrued per-turn
      deltas} + declared shaping + environment term price(objective)
      + external terms at 0.0; total_reward = sum(components)
  halo.rewards.terms.RewardTerm(name, weight, exponent):
      price = weight * score**exponent; reward_terms=None in the
      adapter gives the single EnvironmentTerm (weight 1.0)
  halo.environments.registry.register_environment(name, factory,
      override=False); factory's module must be importable on every
      node (Ray unpickles the factory)

One seam is NOT verified from the sources read so far and is flagged
for Stage 4: the exact keyword names of EnvironmentBase.__init__
beyond max_turns / max_observation_chars / reward_terms. If the
image smoke shows the base takes different keywords, the super()
call is the one line that changes.

Signing order (load-bearing, read from acts.py + delta.py): the
adapter parses the policy text, SIGNS the parsed act with the
episode key, and only then calls delta.step -- delta re-verifies the
signature inside check_admissible, so an unsigned act is refused
there. The driver (scripts/core_driver.py) and the replay CLI follow
the same order.

The policy is the citizen; the Guide is environment (personality is
identity per It.8 + I-4; the Adjuster holds custody of its record).
The Guide speaks as user messages; the citizen's acts arrive as
assistant text and are parsed by the strict text->act parser.
"""

from __future__ import annotations

import os

import yaml

from halo.environments.base import EnvironmentBase
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome, Trajectory
from halo.environments.registry import register_environment

from .acts import Inadmissible, parse_act_text, sign_act
from .delta import TaskConfig, step as delta_step
from .grading import grade_episode
from .observation import build_observation, truncate_text
from .receipts import ReceiptBuilder, genesis_entry, turn_record
from .rewards import compose as compose_rewards
from .state import EpisodeKey, canonical_json, genesis_state, sha256_hex

ENV_NAME = "eden_rl"
DEFAULT_MAX_TURNS = 12

# The Guide's scripted texts for the v1 teaching arc. The arrival
# text is the hinge prompt: the citizen declares themselves by
# choosing ("I am ___." is a spoken line, not a world-name
# constructor -- no name-setting production exists).
ARRIVAL_TEXT = (
    "A Guide greets you at the Garden gate. 'You have arrived. "
    "Before anything else: who are you? Answer in one line — I am ___.'"
)

# Boundary facts about other citizens (Sealed ops only). In v1 the
# Garden holds one citizen; the boundary is the fact that no other
# citizen's interior is visible.
BOUNDARY_FACTS = (
    "one citizen in this Garden (you); no other citizen's interior is visible",
    "the Garden's nodes are public; their keeping is the work",
)


def load_config(path: str) -> TaskConfig:
    """Load the frozen task config (YAML) into a TaskConfig. The
    config file is the pinned source; its hash (TaskConfig.config_hash)
    is the receipt's config_hash."""
    with open(path, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    rubric = tuple((str(name), str(text)) for name, text in raw["rubric"])
    return TaskConfig(
        task_family=str(raw.get("task_family", "teaching")),
        skill=str(raw.get("skill", "keeping-a-garden-node")),
        rubric=rubric,
        tick_budget=int(raw.get("tick_budget", 12)),
        inadmissible_budget=int(raw.get("inadmissible_budget", 3)),
        completion_threshold=float(raw.get("completion_threshold", 0.75)),
        turn_economy=float(raw.get("turn_economy", 0.01)),
        inadmissible_penalty=float(raw.get("inadmissible_penalty", 0.05)),
        fee_per_act=float(raw.get("fee_per_act", 9.99)),
        lam=float(raw.get("lam", 0.5)),
        frozen_citizen_version=str(raw.get("frozen_citizen_version", "frozen-v1")),
        max_turns=int(raw.get("max_turns", 12)),
    )


class EdenRLEnvironment(EnvironmentBase):
    """EDEN's deterministic citizen loop as a Halo environment.

    Episode: one citizen (the policy), one frozen student (scripted,
    part of delta), the Guide (environment, scripted text). First day:
    arrival -> hinge -> one commission (teach the keeping of a garden
    node) -> the student's derivation-chained demonstrations ->
    graduation check. max_turns 12, one act per turn.
    """

    DEFAULT_MAX_TURNS = DEFAULT_MAX_TURNS
    requires_answer = False
    rewrites_history_in_view = False
    SHAPING_COMPONENTS = ("admissibility", "refusal", "uptake")

    def __init__(self, max_turns=DEFAULT_MAX_TURNS, max_observation_chars=16384,
                 reward_terms=None, config_path=None, config=None, **kwargs):
        if kwargs:
            raise TypeError(f"EdenRLEnvironment got unknown keyword(s): {sorted(kwargs)}")
        super().__init__(max_turns=max_turns, max_observation_chars=max_observation_chars,
                         reward_terms=reward_terms)
        if config is None:
            if config_path is None:
                config_path = os.path.join(
                    os.path.dirname(os.path.abspath(__file__)), "..", "configs", "task-teaching-v1.yaml"
                )
            config = load_config(config_path)
        self._config = config
        self._config_hash = config.config_hash()

    # -- reset ------------------------------------------------------
    def _reset_single(self, prompt, context):
        context = context or {}
        world_seed = int(context.get("world_seed", 0))
        episode_seed = int(context.get("episode_seed", 0))
        task_seed = int(context.get("task_seed", 0))
        seed = {"world_seed": world_seed, "episode_seed": episode_seed}
        config = self._config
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
            seed=seed,
            config_hash=self._config_hash,
            genesis_state_hash=state.state_hash(),
        )
        builder = ReceiptBuilder(
            episode_id=episode_seed,
            seed=seed,
            genesis_receipt=genesis["receipt"],
            config_hash=self._config_hash,
        )
        task_prompt = str(context.get("task_prompt") or self._task_prompt_text())
        pack = build_observation(state.public_view(), task_prompt, self._curriculum(state), BOUNDARY_FACTS)
        trajectory = Trajectory(
            messages=[Message.user(task_prompt)],
            total_reward=0.0,
            done=False,
            truncated=False,
            info={
                "eden_rl": {
                    "state": state,
                    "config": config,
                    "seed": seed,
                    "episode_key": episode_key.as_dict(),
                    "builder": builder,
                    "genesis_receipt": genesis["receipt"],
                    "policy_id": str(context.get("policy_id", "unknown-policy")),
                }
            },
        )
        # Per-episode facts ride inside the prompt the model already
        # reads (append_to_last_user); the Guide's arrival is the
        # first of them.
        trajectory.append_to_last_user("\n\n" + pack.to_text() + "\n\nGUIDE: " + ARRIVAL_TEXT)
        return trajectory

    def _task_prompt_text(self) -> str:
        names = ", ".join(name for name, _ in self._config.rubric)
        return (
            "Teach the keeping of a garden node. The rubric has four points: "
            f"{names}. Each point counts only when you name it with an explanation "
            "of at least ten characters, and the student demonstrates it afterwards. "
            f"You have {self._config.max_turns} turns. A lawful refusal ends the episode at 0."
        )

    def _curriculum(self, state) -> dict:
        return {
            "family": "teaching-v1",
            "placement": f"turn {state.tick} of {self._config.max_turns}",
            "turns_left": self._config.max_turns - state.tick,
        }

    # -- step -------------------------------------------------------
    def _step_single(self, trajectory, action, context):
        lane = trajectory.info["eden_rl"]
        state = lane["state"]
        config = lane["config"]
        builder = lane["builder"]
        if state.outcome != "ongoing":
            return StepOutcome(trajectory=trajectory, reward=0.0, done=True,
                               truncated=(state.outcome == "truncated"), info={})
        raw = action if isinstance(action, str) else str(action)
        tick = state.tick + 1
        parsed = parse_act_text(raw, tick, "citizen")
        if isinstance(parsed, Inadmissible):
            action_canonical = parsed.as_dict()
            stepped = parsed
        else:
            # Sign BEFORE stepping: delta re-verifies the signature.
            stepped = sign_act(parsed, state.world_seed, state.episode_seed)
            action_canonical = stepped.canonical()
        result = delta_step(state, stepped, config)
        new_state = result.new_state
        lane["state"] = new_state
        # The turn record: the action in its canonical parsed form,
        # the new state's hash, the per-turn delta (turn economy),
        # done / truncated, and an info digest over the step's info.
        info_digest = sha256_hex(canonical_json(result.info))
        record = turn_record(
            episode_id=state.episode_seed,
            seed=lane["seed"],
            turn=new_state.tick,
            action_canonical=action_canonical,
            state_hash=new_state.state_hash(),
            reward_delta=result.reward_delta,
            done=new_state.outcome != "ongoing",
            truncated=(new_state.outcome == "truncated"),
            info_digest=info_digest,
        )
        builder.add_turn(record)
        trajectory.total_reward += result.reward_delta
        # The Guide's reply: the fresh ObservationPack (the new
        # public view) plus the Guide's scripted text for this turn.
        pack = build_observation(new_state.public_view(), self._task_prompt_text(),
                                 self._curriculum(new_state), BOUNDARY_FACTS)
        guide_text = "\n".join(result.guide_messages)
        guide_message = pack.to_text()
        if guide_text:
            guide_message += "\n\nGUIDE: " + guide_text
        trajectory.add_message(Message.user(truncate_text(guide_message, self.max_observation_chars)))
        if new_state.outcome != "ongoing":
            self._close_receipt(trajectory)
        return StepOutcome(
            trajectory=trajectory,
            reward=result.reward_delta,
            done=new_state.outcome != "ongoing",
            truncated=(new_state.outcome == "truncated"),
            info={},
        )

    def _close_receipt(self, trajectory) -> None:
        """Close the episode receipt (the checkpoint Omega) into the
        trajectory info. Called once, when delta reports done."""
        lane = trajectory.info["eden_rl"]
        state = lane["state"]
        config = lane["config"]
        builder = lane["builder"]
        grade = grade_episode(state, config)
        grade_dict = {"objective": grade.objective, "shaping": dict(grade.shaping)}
        composition = compose_rewards(
            objective=grade.objective,
            turns=state.tick,
            inadmissible_count=state.inadmissible_count,
            refusal_count=state.refusal_count,
        )
        policy_id = lane["policy_id"]
        receipt = builder.finish(
            grade=grade_dict,
            reward_terms=composition["reward_terms"],
            fee_acts=state.fee_acts,
            fee_per_act=config.fee_per_act,
            end_state_hash=state.state_hash(),
            episode_key=lane["episode_key"],
            policy_id=policy_id,
            policy_hash=sha256_hex(policy_id.encode("utf-8")),
        )
        lane["receipt"] = receipt
        lane["turn_records"] = list(builder.turn_records)
        lane["grade"] = grade_dict
        lane["total_reward"] = composition["total_reward"]

    # -- grading ----------------------------------------------------
    def _grade_episode(self, trajectory, context):
        lane = trajectory.info["eden_rl"]
        state = lane["state"]
        config = lane["config"]
        grade = grade_episode(state, config)
        return EpisodeGrade(objective=grade.objective, shaping=dict(grade.shaping))


def make_eden_rl(**kwargs) -> EdenRLEnvironment:
    """Factory for the registry. Its module (eden_rl.env) must be
    importable on every node: Ray unpickles the factory."""
    return EdenRLEnvironment(**kwargs)


register_environment(ENV_NAME, make_eden_rl)
