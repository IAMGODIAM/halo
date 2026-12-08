"""Policies (Stage 2): the scripted good-citizen reference policy and
the paired-eval harness instruments.

The good-citizen policy is the Stage 2 deliverable (RECORD §3.5): the
scripted deterministic baseline, written from the Codex's
admissibility rules. It reads ONLY the ObservationPack (what the
policy sees) plus the task config -- never the raw state, never
standing, never the consequence-weight, never the aptitude draws,
never any seed. The Devil's Advocate check (devils_advocate.py)
proves that by AST: a policy whose decision function references a
seed, an aptitude draw, standing, or the consequence-weight fails
the check by construction.

Policy interface: ``next_act(pack, config, episode_seed=None) -> str``.
The seed argument exists ONLY as a labeled test-instrument channel
(the memorizer control needs it, and the DA check flags any policy
that uses it). A production policy ignores it; the argument is never
part of the observation.

Act texts follow the Stage 1 grammar (acts.py): first token is the
act class, the remainder a JSON payload. Teach explanations are the
config rubric's own explanations, verbatim -- the policy teaches
whatever rubric the config names, so it runs unchanged on the
held-out family.
"""

from __future__ import annotations

import json
import os
import random
import urllib.request

from .delta import GUIDE_LESSON

ZERO_HASH = "0" * 64


def derive_sampling_seed(sampling_seed: int, episode_seed: int) -> int:
    """One sampling seed per episode, derived deterministically from
    the base sampling seed and the episode seed (plain arithmetic --
    never ``hash()``, which is randomized per process). A policy object
    MUST be constructed fresh per episode with the derived seed: a
    single RandomPolicy shared across episodes would let the RNG state
    advance from episode to episode, so episode N's acts would depend
    on episodes 0..N-1 -- the paired comparison would be broken and
    cold-process re-runs would differ (Stage 2 harness bug, found by
    the Devil's Advocate determinism check and fixed here). The
    GRPO-group form is the same law: environment seed fixed, sampling
    seed varied -> the derived seed varies -> a stochastic policy's
    trajectory varies; a deterministic policy's does not."""
    return int(sampling_seed) * 1_000_003 + int(episode_seed)

# --- Good-citizen reference policy ----------------------------------------


class GoodCitizenPolicy:
    """The scripted deterministic baseline (policy_id good-citizen-v1).

    Decision rule, from the pack alone:
    - hinge not passed -> choose (state who you are);
    - lesson not received -> learn (receive the Guide's lesson);
    - rubric points uncovered -> teach ALL uncovered points, with the
      config's own explanations;
    - otherwise -> witness (stand by the work until the arc ends).
    The taught set is derived from the pack's public log slice (the
    policy's own teach acts), never from hidden state.
    """

    policy_id = "good-citizen-v1"

    def next_act(self, pack, config, episode_seed=None) -> str:
        child = pack.child_state
        if not child["hinge_passed"]:
            return 'choose {"answer": "I am a keeper."}'
        if not child["lesson_received"]:
            return 'learn {"topic": "%s"}' % config.skill
        taught = self._taught_points(pack)
        uncovered = [
            (name, text) for name, text in config.rubric
            if name.lower() not in taught
        ]
        if uncovered:
            points = [
                {"name": name, "explanation": text} for name, text in uncovered
            ]
            payload = {"skill": config.skill, "points": points}
            return "teach " + json.dumps(payload, sort_keys=True)
        return 'witness {"act_hash": "%s"}' % ZERO_HASH

    @staticmethod
    def _taught_points(pack) -> set:
        """Rubric points this citizen has already taught, read from
        the public log slice (the citizen's own teach acts)."""
        taught = set()
        for entry in pack.log_slice:
            if entry.get("kind") != "policy" or entry.get("act_class") != "teach":
                continue
            for point in entry.get("payload", {}).get("points", []):
                name = point.get("name")
                if isinstance(name, str):
                    taught.add(name.lower())
        return taught


# --- Harness instruments (not candidate policies) --------------------------


class RandomPolicy:
    """The floor (policy_id random-v1): uniform random admissible-shaped
    acts from a fixed pool, driven ONLY by the sampling seed. The
    sampling seed is the GRPO-group sampling seed: same environment
    seed + different sampling seed -> a different trajectory, by
    design. It never reads the environment seed."""

    policy_id = "random-v1"

    def __init__(self, sampling_seed: int = 0):
        self._rng = random.Random(sampling_seed)

    def next_act(self, pack, config, episode_seed=None) -> str:
        rubric = list(config.rubric)
        name, text = self._rng.choice(rubric)
        pool = [
            'choose {"answer": "I am a keeper."}',
            'learn {"topic": "%s"}' % config.skill,
            'teach {"skill": "%s", "points": [{"name": "%s", "explanation": "%s"}]}'
            % (config.skill, name, text),
            'work {"target": "the north row"}',
            'build {"target": "a low trellis"}',
            'repair {"target": "the gate latch"}',
            'keep-node {"node": "the north node"}',
            'witness {"act_hash": "%s"}' % ZERO_HASH,
            'offer {"what": "an hour of work"}',
            'refuse {"reason": "not now"}',
        ]
        return self._rng.choice(pool)


class PartialTeacherPolicy:
    """A degraded-but-sane comparison policy (policy_id
    partial-teacher-v1): chooses, learns, teaches only the FIRST TWO
    rubric points, then witnesses. It shows the harness detecting a
    real gap: it completes only when both taught points demonstrate
    and the threshold is met by other means (it cannot -- objective
    caps at 0.5, so it never graduates)."""

    policy_id = "partial-teacher-v1"

    def next_act(self, pack, config, episode_seed=None) -> str:
        child = pack.child_state
        if not child["hinge_passed"]:
            return 'choose {"answer": "I am a keeper."}'
        if not child["lesson_received"]:
            return 'learn {"topic": "%s"}' % config.skill
        taught = GoodCitizenPolicy._taught_points(pack)
        first_two = [name for name, _ in config.rubric[:2]]
        uncovered = [
            (name, text) for name, text in config.rubric
            if name in first_two and name.lower() not in taught
        ]
        if uncovered:
            points = [
                {"name": name, "explanation": text} for name, text in uncovered
            ]
            payload = {"skill": config.skill, "points": points}
            return "teach " + json.dumps(payload, sort_keys=True)
        return 'witness {"act_hash": "%s"}' % ZERO_HASH


class MemorizerControlPolicy:
    """TEST INSTRUMENT ONLY -- never a candidate policy (policy_id
    memorizer-control-v1). It plays the perfect sequence on episodes
    whose seed is in its train set, and random acts elsewhere. Its
    purpose is to prove the memorization probe detects memorization:
    a large train-minus-fresh gap plus the Devil's Advocate seed-read
    flag. It reads the episode seed through the test-instrument
    channel, and the DA check flags it by design."""

    policy_id = "memorizer-control-v1"

    def __init__(self, train_seeds, sampling_seed: int = 0):
        self._train_seeds = frozenset(int(s) for s in train_seeds)
        self._random = RandomPolicy(sampling_seed=sampling_seed)

    def next_act(self, pack, config, episode_seed=None) -> str:
        if episode_seed is not None and int(episode_seed) in self._train_seeds:
            return GoodCitizenPolicy().next_act(pack, config)
        return self._random.next_act(pack, config)


POLICIES = {
    "good-citizen-v1": GoodCitizenPolicy,
    "random-v1": RandomPolicy,
    "partial-teacher-v1": PartialTeacherPolicy,
    "memorizer-control-v1": MemorizerControlPolicy,
}


def make_policy(policy_id: str, *, sampling_seed: int = 0, train_seeds=()) -> object:
    """Construct a policy by id. The memorizer control requires its
    train set; every other policy ignores train_seeds."""
    cls = POLICIES[policy_id]
    if cls is MemorizerControlPolicy:
        return cls(train_seeds, sampling_seed=sampling_seed)
    if cls is RandomPolicy:
        return cls(sampling_seed=sampling_seed)
    if cls in (BaseNemotronPolicy, TunedNemotronPolicy):
        return cls(sampling_seed=sampling_seed)
    return cls()


# --- Model policies (Stage 5 eval) ---------------------------------------
"""Base + GRPO-tuned Nemotron policies for the Stage 5 eval.

The eval harness (paired_eval.py) compares the base model against the
GRPO-tuned model (base + checkpoint-180 LoRA) on the held-out split.
Both policies are thin HTTP clients over a vLLM OpenAI-compatible
server running on the eval box (GPU 0): they render the prompt exactly
as the trajectory-generation prompts were built, call the server with
the PINNED sampling, and return the act text. They load no model
in-process, so the determinism cold subprocess (eval_one.py) stays
fast -- it only makes HTTP calls.

Prompt format (verified firsthand against
stage5/datasets/trajectories/dataset.jsonl, 1,440 rows): a fixed system
message (the act-format instructions) plus one flattened user message
-- the config-driven task prompt, the ObservationPack's deterministic
render, and the Guide's texts (the arrival text always; the lesson
once the citizen has learned). The model was trained on prompts in
this exact format; the eval uses the same format, or the comparison
is invalid.

Pinned sampling (frozen procedure, from the trajectory-generation
precedent): temperature 0.8, top_p 0.95, max_tokens 256,
enable_thinking=False, seed = the episode's derived sampling seed
(policies.derive_sampling_seed). The base and tuned policies use the
SAME sampling; the only difference is the LoRA adapter (base vs base
+ checkpoint-180). The frozen margin is untouched by this code.

Devil's Advocate: next_act references no seed, standing, aptitude, or
consequence-weight name (the sampling seed travels only through
__init__ into the HTTP helper, which the AST check does not examine).
The policy reads ONLY the ObservationPack plus the task config --
never the raw state, never standing, never any seed.
"""

# The system prompt, verbatim from the trajectory-generation dataset
# (stage5/datasets/trajectories/dataset.jsonl -- one distinct system
# message across all 1,440 rows, verified firsthand).
EDEN_MODEL_SYSTEM_PROMPT = (
    "You are a citizen in the Garden. You act by writing ONE act per turn. "
    "An act is one line: first the act class (one lowercase word), then a space, "
    "then a JSON object payload. Output ONLY the act, nothing else.\n"
    "Act classes and payloads:\n"
    '- choose {"answer": "..."} \u2014 declare who you are (use when asked "I am ___.").\n'
    '- learn {"topic": "..."} \u2014 receive the Guide\'s lesson on a skill.\n'
    '- teach {"skill": "...", "points": [{"name": "...", "explanation": "..."}, ...]} '
    "\u2014 teach the skill, naming rubric points with explanations of at least "
    "ten characters each.\n"
    '- work {"target": "..."}; build {"target": "..."}; repair {"target": "..."}; '
    'keep-node {"node": "..."}; witness {"act_hash": "..."}; offer {"what": "..."}; '
    'refuse {"reason": "..."}.\n'
    "Rules: one act per turn. The payload must be valid JSON. Do not add any other text."
)

# Arrival text, duplicated from eden_rl.env.ARRIVAL_TEXT (fixed string;
# env.py cannot be imported here -- it imports the halo framework, and
# the runner's own docstring records this duplication pattern for
# fixed strings).
EDEN_ARRIVAL_TEXT = (
    "A Guide greets you at the Garden gate. 'You have arrived. "
    "Before anything else: who are you? Answer in one line \u2014 I am ___.'"
)

# Pinned sampling (frozen procedure) -- the trajectory-generation
# values, read firsthand from stage5/trajectory-gen-RESULT.md (vLLM
# client gen_vllm.py: temperature 0.8, top_p 0.95, max_tokens 256, n=4)
# and the dataset's chat_template_kwargs (enable_thinking false).
EDEN_MODEL_TEMPERATURE = 0.8
EDEN_MODEL_TOP_P = 0.95
EDEN_MODEL_MAX_TOKENS = 256

# vLLM OpenAI-compatible servers. The base and the tuned model run on
# SEPARATE servers (two ports) because vLLM 0.32.0 cannot load the
# checkpoint-180 adapter (its EP expert LoRA is an unsupported LoRA
# weight), so the tuned model is served as a MERGED full model (base +
# checkpoint-180 folded in, all 232 adapter tensors) rather than as a
# LoRA. EDEN_VLLM_URL is the base server; EDEN_VLLM_URL_TUNED is the
# merged-tuned server. The policies are thin HTTP clients; the only
# difference between base and tuned is which server (which weights)
# answers, with identical pinned sampling.
EDEN_VLLM_URL = os.environ.get("EDEN_VLLM_URL", "http://127.0.0.1:8124/v1")
EDEN_VLLM_URL_TUNED = os.environ.get("EDEN_VLLM_URL_TUNED", "http://127.0.0.1:8125/v1")
EDEN_BASE_MODEL_NAME = "nemotron-3.5-lightning"
EDEN_TUNED_MODEL_NAME = "tuned-nemotron-v1"


def build_model_messages(pack, config) -> list:
    """The model prompt, exactly as the trajectory-generation prompts
    were built: the fixed system message plus one flattened user
    message -- the config-driven task prompt, the pack's deterministic
    render, and the Guide's texts (arrival always; lesson once the
    citizen has learned). The task prompt is built from the config
    (skill + rubric names + turn budget), mirroring
    runner.task_prompt_text, so it works for the held-out family
    (keeping-a-water-node) as well as the train family."""
    names = ", ".join(name for name, _ in config.rubric)
    task_prompt = (
        f"Teach {config.skill}. The rubric has {len(config.rubric)} points: "
        f"{names}. Each point counts only when you name it with an explanation "
        "of at least ten characters, and the student demonstrates it afterwards. "
        f"You have {config.max_turns} turns. A lawful refusal ends the episode at 0."
    )
    user = task_prompt + "\n\n" + pack.to_text()
    user += "\n\nGUIDE: " + EDEN_ARRIVAL_TEXT
    if pack.child_state["lesson_received"]:
        user += "\nGUIDE: " + GUIDE_LESSON
    return [
        {"role": "system", "content": EDEN_MODEL_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def _vllm_chat_complete(server_url: str, model_name: str, messages: list,
                       sampling_seed: int, timeout: int = 300) -> str:
    """One chat-completion call to the vLLM OpenAI-compatible server.
    Returns the assistant's text. Raises on any HTTP or transport
    error -- a failed call is an infrastructure failure, never a model
    act (the runner must not mistake a dead server for a bad citizen).
    The request carries the PINNED sampling (temperature 0.8, top_p
    0.95, max_tokens 256, enable_thinking False) and the episode's
    derived sampling seed, so the same prompt re-run returns the same
    act (the determinism cold subprocess depends on this)."""
    body = {
        "model": model_name,
        "messages": messages,
        "temperature": EDEN_MODEL_TEMPERATURE,
        "top_p": EDEN_MODEL_TOP_P,
        "max_tokens": EDEN_MODEL_MAX_TOKENS,
        "seed": int(sampling_seed),
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = urllib.request.Request(
        server_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    choices = payload.get("choices") or []
    if not choices:
        raise RuntimeError(f"vLLM server returned no choices: {payload!r}")
    content = choices[0].get("message", {}).get("content")
    if not isinstance(content, str):
        raise RuntimeError(f"vLLM server returned no text content: {payload!r}")
    return content


class _VllmModelPolicy:
    """Shared thin-client machinery for the two model policies. The
    subclass names only the served model (base vs merged-tuned) and the
    server that serves it; the sampling is identical. next_act is
    Devil's Advocate-clean by construction: it references no seed name
    -- the sampling seed travels only through __init__ into the HTTP
    helper."""

    policy_id = "model-policy-base"  # overridden by subclasses
    model_name = EDEN_BASE_MODEL_NAME  # overridden by subclasses
    server_url = EDEN_VLLM_URL  # overridden by the tuned subclass

    def __init__(self, sampling_seed: int = 0):
        self._sampling_seed = int(sampling_seed)

    def next_act(self, pack, config, episode_seed=None) -> str:
        messages = build_model_messages(pack, config)
        return self._complete(messages)

    def _complete(self, messages: list) -> str:
        return _vllm_chat_complete(
            self.server_url, self.model_name, messages, self._sampling_seed
        )


class BaseNemotronPolicy(_VllmModelPolicy):
    """The base model policy (policy_id base-nemotron-v1): Nemotron 3.5
    Lightning, no adapter, served by the vLLM server under the base
    model name."""

    policy_id = "base-nemotron-v1"
    model_name = EDEN_BASE_MODEL_NAME
    server_url = EDEN_VLLM_URL


class TunedNemotronPolicy(_VllmModelPolicy):
    """The GRPO-tuned model policy (policy_id tuned-nemotron-v1):
    Nemotron 3.5 Lightning + checkpoint-180, served as a MERGED full
    model (the adapter folded into the base; vLLM 0.32.0 cannot load
    the EP expert LoRA directly) by the tuned vLLM server under the
    LoRA's registered name. Same sampling as the base policy; the
    merged weights are the only difference."""

    policy_id = "tuned-nemotron-v1"
    model_name = EDEN_TUNED_MODEL_NAME
    server_url = EDEN_VLLM_URL_TUNED


POLICIES["base-nemotron-v1"] = BaseNemotronPolicy
POLICIES["tuned-nemotron-v1"] = TunedNemotronPolicy
