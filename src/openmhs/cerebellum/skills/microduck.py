"""Task-level cerebellum skills for biped (intent-level) robots like Microduck.

Unlike the arm skills (reach/grasp on a Cartesian end-effector), these skills
drive a mobile base through *velocity intents* (`drive` capability) plus head
gaze (`head` capability) — the robot's own RL policy turns them into walking.

- `walk_to`: closed-loop walk to a world-frame (x, y) target using odometry.
- `look_at`: gaze the head at a world-frame point (the brain need not know
  which way a positive head_yaw turns — the skill solves it from odometry).
- `pick_up`: walk up to a ground object, then trigger the robot's scripted
  `ground_pick` policy skill (robot.do) once it is in reach.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Tuple

from openmhs.cerebellum.skill import Skill, SkillStatus


def _wrap_angle(a: float) -> float:
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


class WalkToSkill(Skill):
    """Closed-loop walk to a world-frame target (odometry feedback)."""

    name = "walk_to"
    description = (
        "Walk to a world-frame position (x, y in metres) with closed-loop "
        "odometry correction. The robot's walking policy handles balance and "
        "gait; this skill only steers the velocity intent."
    )
    params_schema = {
        "x": {"type": "number", "description": "Target X, metres, world frame"},
        "y": {"type": "number", "description": "Target Y, metres, world frame"},
        "speed": {"type": "number", "default": 0.25,
                  "description": "Max forward speed, m/s"},
        "tolerance": {"type": "number", "default": 0.10,
                      "description": "Arrival distance, metres"},
    }
    required_capabilities = ["drive", "odometry"]

    async def setup(self) -> None:
        self._target = (float(self.params["x"]), float(self.params["y"]))
        self._speed = float(self.params.get("speed", 0.25))
        self._tolerance = float(self.params.get("tolerance", 0.10))
        self.last_observation = await self.device.read("odometry")
        self.last_command = None
        self._initial_dist = self._dist(self.last_observation)

    def _dist(self, odom: Dict[str, Any]) -> float:
        return math.hypot(self._target[0] - odom["x"],
                          self._target[1] - odom["y"])

    async def tick(self, dt: float) -> SkillStatus:
        odom = await self.device.read("odometry")
        self.last_observation = odom
        dist = self._dist(odom)
        if dist <= self._tolerance:
            await self.device.write("drive", vx=0.0, vy=0.0, vyaw=0.0)
            self.last_command = None
            self.result_detail = f"arrived within {dist * 100:.0f} cm"
            return SkillStatus.SUCCEEDED

        bearing = math.atan2(self._target[1] - odom["y"],
                             self._target[0] - odom["x"])
        heading_err = _wrap_angle(bearing - odom["yaw"])
        vyaw = max(-1.5, min(1.5, 2.0 * heading_err))
        # turn in place when badly aimed; walk when roughly aligned
        if abs(heading_err) > 0.6:
            vx = 0.0
        else:
            vx = min(self._speed * self._correction,
                     max(0.05, 1.5 * dist))
        command = {"vx": vx, "vy": 0.0, "vyaw": vyaw}
        await self.device.write("drive", **command)  # keeps the deadman fed
        self.last_command = command
        return SkillStatus.RUNNING

    async def teardown(self) -> None:
        await self.device.write("drive", vx=0.0, vy=0.0, vyaw=0.0)

    def progress(self) -> float:
        if not self.last_observation or self._initial_dist <= 0:
            return 0.0
        return max(0.0, min(1.0, 1.0 - self._dist(self.last_observation)
                            / self._initial_dist))


class LookAtSkill(Skill):
    """Gaze the head at a world-frame point, solved from odometry."""

    name = "look_at"
    description = (
        "Aim the head camera at a world-frame point (x, y, z in metres, "
        "floor at z=0). Computes head_yaw/head_pitch from odometry so the "
        "caller never touches joint signs."
    )
    params_schema = {
        "x": {"type": "number", "description": "Target X, metres, world frame"},
        "y": {"type": "number", "description": "Target Y, metres, world frame"},
        "z": {"type": "number", "default": 0.0,
              "description": "Target height above the floor, metres"},
        "tolerance": {"type": "number", "default": 0.08,
                      "description": "Gaze error tolerance, radians"},
    }
    required_capabilities = ["head", "odometry"]
    HEAD_LIMIT = 1.2  # rad, symmetric yaw/pitch travel of the gimbal
    TRUNK_HEIGHT = 0.12  # m, floor below trunk origin

    async def setup(self) -> None:
        self._target = (float(self.params["x"]), float(self.params["y"]),
                        float(self.params.get("z", 0.0)))
        self._tolerance = float(self.params.get("tolerance", 0.08))
        self.last_observation = await self.device.read("head")
        self.last_command = None

    def _desired(self, odom: Dict[str, Any]) -> Tuple[float, float]:
        dx = self._target[0] - odom["x"]
        dy = self._target[1] - odom["y"]
        dz = (self._target[2] - self.TRUNK_HEIGHT) - odom["z"] + self.TRUNK_HEIGHT
        yaw = _wrap_angle(math.atan2(dy, dx) - odom["yaw"])
        pitch = math.atan2(dz, math.hypot(dx, dy))  # +pitch looks up, - looks down
        return (max(-self.HEAD_LIMIT, min(self.HEAD_LIMIT, yaw)),
                max(-self.HEAD_LIMIT, min(self.HEAD_LIMIT, pitch)))

    async def tick(self, dt: float) -> SkillStatus:
        odom = await self.device.read("odometry")
        yaw, pitch = self._desired(odom)
        command = {"neck_pitch": 0.0, "head_pitch": pitch,
                   "head_yaw": yaw, "head_roll": 0.0}
        await self.device.write("head", **command)
        self.last_command = command

        head = await self.device.read("head")
        self.last_observation = head
        err = math.hypot(head["head_yaw"] - yaw, head["head_pitch"] - pitch)
        if err <= self._tolerance:
            self.result_detail = f"gaze locked, error {err:.3f} rad"
            return SkillStatus.SUCCEEDED
        return SkillStatus.RUNNING

    async def teardown(self) -> None:
        pass  # hold the gaze; the next skill (or deadman) takes over


class PickUpSkill(Skill):
    """Walk to a ground object and trigger the robot's `ground_pick` policy."""

    name = "pick_up"
    description = (
        "Walk up to a ground object at world-frame (x, y), stop within the "
        "ground_pick policy's reach, and trigger it (robot.do). Succeeds when "
        "the scripted pick completes."
    )
    params_schema = {
        "x": {"type": "number", "description": "Object X, metres, world frame"},
        "y": {"type": "number", "description": "Object Y, metres, world frame"},
        "speed": {"type": "number", "default": 0.2},
        "approach_distance": {"type": "number", "default": 0.22,
                              "description": "Stop this far from the object, m"},
        "pick_duration": {"type": "number", "default": 3.0,
                          "description": "Scripted ground_pick duration, s"},
    }
    required_capabilities = ["drive", "odometry", "skill"]

    STAGES = ("approach", "align", "pick")

    async def setup(self) -> None:
        self._target = (float(self.params["x"]), float(self.params["y"]))
        self._speed = float(self.params.get("speed", 0.2))
        self._approach = float(self.params.get("approach_distance", 0.22))
        self._pick_duration = float(self.params.get("pick_duration", 3.0))
        self._stage = 0
        self._stage_t = 0.0
        self.last_observation = await self.device.read("odometry")
        self.last_command = None
        self._initial_dist = self._dist(self.last_observation)

    def _dist(self, odom: Dict[str, Any]) -> float:
        return math.hypot(self._target[0] - odom["x"],
                          self._target[1] - odom["y"])

    async def tick(self, dt: float) -> SkillStatus:
        stage = self.STAGES[self._stage]
        odom = await self.device.read("odometry")
        self.last_observation = odom
        dist = self._dist(odom)
        bearing = math.atan2(self._target[1] - odom["y"],
                             self._target[0] - odom["x"])
        heading_err = _wrap_angle(bearing - odom["yaw"])

        if stage == "approach":
            if dist <= self._approach:
                self._stage = 1
                return SkillStatus.RUNNING
            vyaw = max(-1.5, min(1.5, 2.0 * heading_err))
            vx = 0.0 if abs(heading_err) > 0.6 else min(
                self._speed * self._correction, max(0.05, 1.5 * dist))
            command = {"vx": vx, "vy": 0.0, "vyaw": vyaw}
            await self.device.write("drive", **command)
            self.last_command = command
            return SkillStatus.RUNNING

        if stage == "align":
            # stop and face the object squarely before picking
            await self.device.write("drive", vx=0.0, vy=0.0,
                                    vyaw=max(-1.0, min(1.0, 2.0 * heading_err)))
            self.last_command = {"vx": 0.0, "vy": 0.0, "vyaw": 0.0}
            if abs(heading_err) <= 0.15:
                await self.device.write("drive", vx=0.0, vy=0.0, vyaw=0.0)
                self._stage = 2
                self._stage_t = 0.0
            return SkillStatus.RUNNING

        # pick: one-shot scripted policy, then wait it out
        if self._stage_t == 0.0:
            answer = await self.device.write("skill", name="ground_pick")
            if not answer.get("accepted", False):
                self.result_detail = f"ground_pick refused: {answer.get('reason')}"
                return SkillStatus.FAILED
        self._stage_t += dt
        self.last_command = None
        if self._stage_t >= self._pick_duration:
            self.result_detail = f"ground_pick completed at {dist:.2f} m"
            return SkillStatus.SUCCEEDED
        return SkillStatus.RUNNING

    async def teardown(self) -> None:
        await self.device.write("drive", vx=0.0, vy=0.0, vyaw=0.0)

    def progress(self) -> float:
        if self._stage == 2:
            return min(1.0, 0.8 + 0.2 * self._stage_t / max(self._pick_duration, 1e-6))
        if self._stage == 1:
            return 0.75
        if not self.last_observation or self._initial_dist <= 0:
            return 0.0
        walk = max(0.0, min(1.0, 1.0 - self._dist(self.last_observation)
                            / self._initial_dist))
        return 0.7 * walk
