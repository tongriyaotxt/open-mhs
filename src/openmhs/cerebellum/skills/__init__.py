"""Built-in cerebellum skills (motor primitives)."""

from openmhs.cerebellum.skills.grasp import GraspSkill
from openmhs.cerebellum.skills.microduck import LookAtSkill, PickUpSkill, WalkToSkill
from openmhs.cerebellum.skills.reach import ReachSkill

__all__ = [
    "GraspSkill",
    "LookAtSkill",
    "PickUpSkill",
    "ReachSkill",
    "WalkToSkill",
]
