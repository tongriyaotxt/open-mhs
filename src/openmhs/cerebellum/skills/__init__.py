"""Built-in cerebellum skills (motor primitives)."""

from openmhs.cerebellum.skills.grasp import GraspSkill
from openmhs.cerebellum.skills.microduck import (
    FetchSkill, LookAtSkill, PickUpSkill, WalkToSkill,
)
from openmhs.cerebellum.skills.reach import ReachSkill

__all__ = [
    "FetchSkill",
    "GraspSkill",
    "LookAtSkill",
    "PickUpSkill",
    "ReachSkill",
    "WalkToSkill",
]
