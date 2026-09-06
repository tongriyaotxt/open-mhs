"""Open MHS Cerebellum — the closed-loop motor layer that learns.

Brain (LLM) → Cerebellum (skills, reflexes, forward models, habits) → MHS → hardware.

The cerebellum turns high-level intent ("grasp the cup") into real-time
closed-loop control — and it *learns*: watch the brain perform a task a few
times, consolidate the demonstrations into a DMP-based skill, and next time
handle it without the brain. Reflexes always outrank habits.
"""

from openmhs.cerebellum.dmp import DMP, Demo
from openmhs.cerebellum.forward import ExponentialApproachModel, ForwardModel
from openmhs.cerebellum.habit import Autonomy, Habit, HabitEngine
from openmhs.cerebellum.learn import ConsolidationResult
from openmhs.cerebellum.learned_skill import LearnedSkill, make_learned_skill
from openmhs.cerebellum.loop import Cerebellum
from openmhs.cerebellum.record import RecordingDevice, RecordingSession
from openmhs.cerebellum.reflex import Reflex, ReflexLayer
from openmhs.cerebellum.sim import SimArmDevice
from openmhs.cerebellum.skill import Skill, SkillResult, SkillStatus, SkillTick
from openmhs.cerebellum.skills.microduck import (
    FetchSkill, LookAtSkill, PickUpSkill, WalkToSkill,
)

__all__ = [
    "Autonomy",
    "Cerebellum",
    "ConsolidationResult",
    "DMP",
    "Demo",
    "ExponentialApproachModel",
    "ForwardModel",
    "Habit",
    "HabitEngine",
    "LearnedSkill",
    "RecordingDevice",
    "RecordingSession",
    "Reflex",
    "ReflexLayer",
    "SimArmDevice",
    "Skill",
    "SkillResult",
    "SkillStatus",
    "SkillTick",
    "LookAtSkill",
    "FetchSkill",
    "PickUpSkill",
    "WalkToSkill",
    "make_learned_skill",
]
