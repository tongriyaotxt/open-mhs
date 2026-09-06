"""GraspSkill — approach, descend, force-controlled close, lift."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

from openmhs.cerebellum.skill import Skill, SkillStatus


def _dist3(a: Dict[str, float], b: Dict[str, float]) -> float:
    return math.sqrt(
      (a["x"] - b["x"]) ** 2 + (a["y"] - b["y"]) ** 2 + (a["z"] - b["z"]) ** 2
    )


class GraspSkill(Skill):
    """Pick up an object at (x, y, z) using force feedback.

    State machine: APPROACH (above the object) → DESCEND (to grasp height)
    → CLOSE (gripper closes until target contact force) → LIFT.
    """

    name = "grasp"
    description = (
        "Grasp an object at Cartesian position (x, y, z in mm): approach from "
        "above, descend, close the gripper until the target contact force is "
        "felt, then lift. Closed-loop with force feedback."
    )
    params_schema = {
        "x": {"type": "number", "description": "Object X in mm"},
        "y": {"type": "number", "description": "Object Y in mm"},
        "z": {"type": "number", "description": "Object Z in mm"},
        "approach_height": {"type": "number", "default": 80.0},
        "target_force": {"type": "number", "description": "Grip force % to stop at", "default": 30.0},
        "close_rate": {"type": "number", "description": "Gripper stroke %/s", "default": 50.0},
        "lift_height": {"type": "number", "default": 60.0},
        "speed": {"type": "number", "description": "Max speed mm/s", "default": 80.0},
        "tolerance": {"type": "number", "default": 3.0},
    }
    required_capabilities = ["cartesian_position", "gripper"]

    async def setup(self) -> None:
        obj = {
            "x": float(self.params["x"]),
            "y": float(self.params["y"]),
            "z": float(self.params["z"]),
        }
        self._speed = float(self.params.get("speed", 80.0))
        self._tolerance = float(self.params.get("tolerance", 3.0))
        self._target_force = float(self.params.get("target_force", 30.0))
        self._close_rate = float(self.params.get("close_rate", 50.0))
        approach_h = float(self.params.get("approach_height", 80.0))
        lift_h = float(self.params.get("lift_height", 60.0))
        self._stage_targets = {
            "approach": {"x": obj["x"], "y": obj["y"], "z": obj["z"] + approach_h},
            "descend": dict(obj),
            "lift": {"x": obj["x"], "y": obj["y"], "z": obj["z"] + lift_h},
        }
        self._state = "approach"
        self._gripper_pos = 0.0
        await self.device.write("gripper", position=0.0, force=100.0)
        self.last_observation = await self.device.read("cartesian_position")
        self.last_command: Optional[Dict[str, Any]] = None
        self._initial_dist = _dist3(self.last_observation, self._stage_targets["approach"])

    async def tick(self, dt: float) -> SkillStatus:
        if self._state == "close":
            return await self._tick_close(dt)

        target = self._stage_targets[self._state]
        pos = await self.device.read("cartesian_position")
        self.last_observation = pos
        dist = _dist3(pos, target)

        if dist <= self._tolerance:
            self.last_command = None
            if self._state == "approach":
                self._state = "descend"
            elif self._state == "descend":
                self._state = "close"
            elif self._state == "lift":
                self.result_detail = f"object lifted, grip force {self._target_force:.0f}%"
                return SkillStatus.SUCCEEDED
            return SkillStatus.RUNNING

        step = min(self._speed * self._correction * dt, dist)
        ratio = step / dist
        command = {axis: pos[axis] + (target[axis] - pos[axis]) * ratio for axis in "xyz"}
        await self.device.write("cartesian_position", **command)
        self.last_command = command
        return SkillStatus.RUNNING

    async def _tick_close(self, dt: float) -> SkillStatus:
        self._gripper_pos = min(100.0, self._gripper_pos + self._close_rate * dt)
        await self.device.write("gripper", position=self._gripper_pos, force=100.0)
        grip = await self.device.read("gripper")
        self.last_observation = await self.device.read("cartesian_position")
        self.last_command = None  # gripper motion: no cartesian prediction
        if grip.get("force", 0.0) >= self._target_force:
            self._state = "lift"
            return SkillStatus.RUNNING
        if self._gripper_pos >= 100.0:
            self.result_detail = "gripper fully closed without reaching target force"
            return SkillStatus.FAILED
        return SkillStatus.RUNNING

    async def teardown(self) -> None:
        # Hold position on exit; keep the gripper as-is to avoid dropping
        # or crushing the object.
        try:
            pos = await self.device.read("cartesian_position")
            await self.device.write("cartesian_position", **pos)
        except Exception:
            pass

    def progress(self) -> float:
        order = ["approach", "descend", "close", "lift"]
        return order.index(self._state) / len(order)
