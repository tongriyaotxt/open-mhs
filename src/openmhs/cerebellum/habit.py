"""Habit engine — unconscious triggering of consolidated skills.

A consolidated skill carries a precondition (the envelope of goals it was
trained on). When a request lands inside that envelope, the cerebellum can
handle it without waking the brain, according to the autonomy level:

- OFF:     never auto-trigger; the brain must call the skill explicitly
- SUGGEST: cerebellum proposes; brain decides
- AUTO:    cerebellum just does it and reports afterwards

Reflexes still outrank habits: a habit can be aborted mid-execution by a
reflex arc, exactly like a hand-written skill. Familiarity never disables
safety.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class Autonomy(Enum):
    OFF = "off"
    SUGGEST = "suggest"
    AUTO = "auto"


@dataclass
class Habit:
    label: str
    skill_name: str
    device_id: str
    goal_envelope: Dict[str, Tuple[float, float]]
    autonomy: Autonomy = Autonomy.SUGGEST
    times_triggered: int = 0
    # learned from full-sensory episodes: the scene must look like the demos
    # (e.g. {"require_target": True, "bearing_tol_deg": 45.0}) — the habit
    # only fires when the camera currently sees a matching scene.
    scene_precondition: Optional[Dict[str, Any]] = None

    def matches(self, device_id: str, goal: Dict[str, float]) -> bool:
        if device_id != self.device_id:
            return False
        for axis, (lo, hi) in self.goal_envelope.items():
            g = goal.get(axis)
            if g is None or not (lo <= float(g) <= hi):
                return False
        return True

    def matches_scene(self, vision: Optional[Dict[str, Any]]) -> bool:
        """Check the current perception cache against the learned scene."""
        if not self.scene_precondition:
            return True
        if vision is None:
            return False
        target = vision.get("target")
        if self.scene_precondition.get("require_target") and target is None:
            return False
        if target is not None:
            tol = float(self.scene_precondition.get("bearing_tol_deg", 45.0))
            if abs(float(target.get("bearing_deg", 0.0))) > tol:
                return False
            rmax = float(self.scene_precondition.get("range_max_m", 5.0))
            if float(target.get("range_m", 0.0)) > rmax:
                return False
        return True


class HabitEngine:
    def __init__(self) -> None:
        self._habits: Dict[str, Habit] = {}

    def add(self, habit: Habit) -> None:
        self._habits[habit.label] = habit

    def remove(self, label: str) -> None:
        self._habits.pop(label, None)

    def set_autonomy(self, label: str, level: Autonomy) -> None:
        if label not in self._habits:
            raise KeyError(f"Unknown habit: {label}")
        self._habits[label].autonomy = level

    def list(self) -> List[Dict[str, Any]]:
        return [
            {
                "label": h.label,
                "skill_name": h.skill_name,
                "device_id": h.device_id,
                "autonomy": h.autonomy.value,
                "times_triggered": h.times_triggered,
                "scene_precondition": h.scene_precondition,
                "goal_envelope": {k: [round(v0, 1), round(v1, 1)]
                                  for k, (v0, v1) in h.goal_envelope.items()},
            }
            for h in self._habits.values()
        ]

    def match(self, device_id: str, goal: Dict[str, float]) -> Optional[Habit]:
        """Find the habit covering this request, if any."""
        for habit in self._habits.values():
            if habit.autonomy != Autonomy.OFF and habit.matches(device_id, goal):
                return habit
        return None
