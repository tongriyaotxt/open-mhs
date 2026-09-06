"""ReachSkill — closed-loop point-to-point end-effector motion."""

from __future__ import annotations

import math
from typing import Any, Dict

from openmhs.cerebellum.skill import Skill, SkillStatus


def _dist3(a: Dict[str, float], b: Dict[str, float]) -> float:
    return math.sqrt(
      (a["x"] - b["x"]) ** 2 + (a["y"] - b["y"]) ** 2 + (a["z"] - b["z"]) ** 2
    )


class ReachSkill(Skill):
    """Move the end-effector to a target position, closed-loop.

    Every tick the skill reads the actual position, recomputes the
    direction, and commands a small step — so disturbances and model
    errors are corrected continuously instead of accumulating.
    """

    name = "reach"
    description = (
        "Move the end-effector to a Cartesian target (x, y, z in mm) with "
        "closed-loop correction. Use this instead of raw position writes "
        "when the motion must be accurate and disturbance-tolerant."
    )
    params_schema = {
        "x": {"type": "number", "description": "Target X in mm"},
        "y": {"type": "number", "description": "Target Y in mm"},
        "z": {"type": "number", "description": "Target Z in mm"},
        "speed": {"type": "number", "description": "Max speed in mm/s", "default": 80.0},
        "tolerance": {"type": "number", "description": "Arrival tolerance in mm", "default": 2.0},
    }
    required_capabilities = ["cartesian_position"]

    async def setup(self) -> None:
        self._target = {
            "x": float(self.params["x"]),
            "y": float(self.params["y"]),
            "z": float(self.params["z"]),
        }
        self._speed = float(self.params.get("speed", 80.0))
        self._tolerance = float(self.params.get("tolerance", 2.0))
        self.last_observation: Dict[str, Any] = await self.device.read("cartesian_position")
        self.last_command: Dict[str, Any] | None = None
        self._initial_dist = _dist3(self.last_observation, self._target)

    async def tick(self, dt: float) -> SkillStatus:
        pos = await self.device.read("cartesian_position")
        self.last_observation = pos
        dist = _dist3(pos, self._target)

        if dist <= self._tolerance:
            self.last_command = None
            self.result_detail = f"arrived within {dist:.2f} mm"
            return SkillStatus.SUCCEEDED

        step = min(self._speed * self._correction * dt, dist)
        ratio = step / dist
        command = {
            "x": pos["x"] + (self._target["x"] - pos["x"]) * ratio,
            "y": pos["y"] + (self._target["y"] - pos["y"]) * ratio,
            "z": pos["z"] + (self._target["z"] - pos["z"]) * ratio,
        }
        await self.device.write("cartesian_position", **command)
        self.last_command = command
        return SkillStatus.RUNNING

    async def teardown(self) -> None:
        # On any exit (especially abort), hold the current position so the
        # arm does not keep drifting toward the last commanded target.
        try:
            pos = await self.device.read("cartesian_position")
            await self.device.write("cartesian_position", **pos)
        except Exception:
            pass

    def progress(self) -> float:
        if not self._initial_dist:
            return 1.0
        remaining = _dist3(self.last_observation, self._target)
        return max(0.0, min(1.0, 1.0 - remaining / self._initial_dist))
