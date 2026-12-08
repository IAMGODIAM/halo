"""eden_rl -- the pure core (Stage 0/1).

Pure-core exports only. This module must NOT import env.py: the
adapter needs the framework (torch, transformers, ray), which is not
installed on this box, and the pure core must stay provable on CPU
with the stdlib alone. The adapter (eden_rl.env) imports the core,
never the reverse.

Every name exported here was read firsthand from the module that
defines it (state.py / acts.py / delta.py as on disk); the package
imports cleanly with the stdlib alone.
"""

from .acts import Inadmissible, check_admissible, parse_act_text, sign_act, verify_act
from .delta import GUIDE_LESSON, RUBRIC_POINTS, StepResult, TaskConfig, compute_objective, step
from .grading import Grade, grade_episode
from .observation import ObservationPack, build_observation
from .receipts import ReceiptBuilder, genesis_entry, merkle_root, verify_receipt
from .rewards import COMPOSITION, RewardTerm, compose
from .state import (
    Act,
    ChildState,
    EpisodeKey,
    LogEntry,
    Standing,
    WorldState,
    aptitude,
    derive_episode_key,
    genesis_state,
)

__all__ = [
    "Act",
    "ChildState",
    "COMPOSITION",
    "compute_objective",
    "check_admissible",
    "EpisodeKey",
    "GUIDE_LESSON",
    "Grade",
    "grade_episode",
    "genesis_entry",
    "genesis_state",
    "Inadmissible",
    "LogEntry",
    "merkle_root",
    "ObservationPack",
    "build_observation",
    "parse_act_text",
    "ReceiptBuilder",
    "RewardTerm",
    "RUBRIC_POINTS",
    "aptitude",
    "compose",
    "derive_episode_key",
    "sign_act",
    "Standing",
    "StepResult",
    "step",
    "TaskConfig",
    "verify_act",
    "verify_receipt",
    "WorldState",
]
