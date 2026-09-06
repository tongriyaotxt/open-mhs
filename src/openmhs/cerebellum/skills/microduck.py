"""Task-level cerebellum skills for biped (intent-level) robots like Microduck.

Unlike the arm skills (reach/grasp on a Cartesian end-effector), these skills
drive a mobile base through *velocity intents* (`drive` capability) plus head
gaze (`head` capability) — the robot's own RL policy turns them into walking.

- `walk_to`: closed-loop walk to a world-frame (x, y) target using odometry,
  with proactive vision-based obstacle detours.
- `look_at`: gaze the head at a world-frame point (the brain need not know
  which way a positive head_yaw turns — the skill solves it from odometry).
- `pick_up`: walk up to a ground object, then trigger the robot's scripted
  `ground_pick` policy skill (robot.do) once it is in reach.
- `fetch`: full visual servo — find, approach and pick a coloured ground
  object with zero LLM involvement.
"""

from __future__ import annotations

import asyncio
import math
from typing import Any, Dict, Optional, Tuple

from openmhs.cerebellum.skill import Skill, SkillStatus


def _wrap_angle(a: float) -> float:
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


def _parse_gap(reason: str) -> Optional[float]:
    """Extract the true distance from a 'nothing in reach (0.45 m)' refusal."""
    import re
    m = re.search(r"\(([0-9.]+)\s*m\)", reason)
    return float(m.group(1)) if m else None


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
        "avoid": {"type": "boolean", "default": True,
                  "description": "Proactively detour around vision obstacles. "
                  "Reflex arcs stay active regardless."},
    }
    required_capabilities = ["drive", "odometry"]

    async def setup(self) -> None:
        self._target = (float(self.params["x"]), float(self.params["y"]))
        self._speed = float(self.params.get("speed", 0.25))
        self._tolerance = float(self.params.get("tolerance", 0.10))
        self._detour: Optional[Tuple[float, float]] = None
        self._avoid = bool(self.params.get("avoid", True))
        self.last_observation = await self.device.read("odometry")
        self.last_command = None
        self._initial_dist = self._dist(self.last_observation)

    def _dist(self, odom: Dict[str, Any]) -> float:
        return math.hypot(self._target[0] - odom["x"],
                          self._target[1] - odom["y"])

    async def _detour_target(self, odom: Dict[str, Any]
                             ) -> Optional[Tuple[float, float]]:
        """Proactive avoidance: if a vision obstacle blocks the path, walk to
        a temporary waypoint 0.5 m to its side instead of through it.

        Far simpler and stabler than bearing-based steering (the obstacle
        leaves the camera's ±35° view exactly when closest), and reuses the
        same proportional controller. The reflex arc stays as the floor.
        """
        try:
            vision = await self.device.read("vision")
        except Exception:
            vision = {}
        for obs in vision.get("obstacles", []):
            rng = float(obs.get("range_m", 99.0))
            brg = math.radians(float(obs.get("bearing_deg", 0.0)))
            wx, wy = obs.get("world_x"), obs.get("world_y")
            if rng < 0.9 and abs(brg) < 0.65 and wx is not None:
                if self._detour is None:
                    side = -1.0 if brg > 0 else 1.0
                    dx, dy = wx - odom["x"], wy - odom["y"]
                    d = max(math.hypot(dx, dy), 1e-3)
                    self._detour = (wx - dy / d * side * 0.5,
                                    wy + dx / d * side * 0.5)
                return self._detour
        if self._detour is not None:
            if math.hypot(self._detour[0] - odom["x"],
                          self._detour[1] - odom["y"]) < 0.15:
                self._detour = None
            else:
                return self._detour  # finish the detour even if out of view
        return None

    async def tick(self, dt: float) -> SkillStatus:
        odom = await self.device.read("odometry")
        self.last_observation = odom
        dist = self._dist(odom)
        # aim slightly deeper than the tolerance: the duck keeps walking
        # between the success tick and teardown, so the measured stop point
        # still lands inside the tolerance circle
        if dist <= self._tolerance * 0.8:
            await self.device.write("drive", vx=0.0, vy=0.0, vyaw=0.0)
            self.last_command = None
            self.result_detail = f"arrived within {dist * 100:.0f} cm"
            return SkillStatus.SUCCEEDED

        tx, ty = self._target
        detour = await self._detour_target(odom) if self._avoid else None
        if detour is not None:
            tx, ty = detour

        dist_wp = math.hypot(tx - odom["x"], ty - odom["y"])
        bearing = math.atan2(ty - odom["y"], tx - odom["x"])
        heading_err = _wrap_angle(bearing - odom["yaw"])
        vyaw = max(-1.5, min(1.5, 2.0 * heading_err))
        # turn in place when badly aimed; walk when roughly aligned; the
        # speed fades with distance so the stop point stays in the circle
        if abs(heading_err) > 0.6:
            vx = 0.0
        else:
            vx = min(self._speed * self._correction,
                     max(0.03, 0.8 * dist_wp))
        if detour is not None:
            vx = min(vx, 0.15)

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


class FetchSkill(Skill):
    """Visual-servo fetch: keep the target in view, walk up, pick — zero LLM.

    This is the skill that replaces the brain's see→plan→walk→miss→retry
    loop: the cerebellum reads the continuous perception cache (`vision`
    capability) every tick, keeps the target centred, approaches, and fires
    the robot's own ground_pick once in reach. The brain only says
    "fetch the yellow ball"; every millisecond between is handled here.
    """

    name = "fetch"
    description = (
        "See a coloured ground object through the head camera and fetch it, "
        "fully closed-loop on the vision cache: search (rotate if unseen), "
        "centre it, walk up, trigger ground_pick when within reach. No "
        "coordinates needed — pure visual servoing."
    )
    params_schema = {
        "speed": {"type": "number", "default": 0.2,
                  "description": "Max forward speed while approaching, m/s"},
        "reach": {"type": "number", "default": 0.28,
                  "description": "Pick when target is this close, m"},
        "pick_duration": {"type": "number", "default": 25.0,
                          "description": "Max wall-clock seconds to wait for "
                          "the ground_pick episode (usually ends sooner — "
                          "completion is tracked via the server)"},
        "lost_timeout": {"type": "number", "default": 6.0,
                         "description": "Give up if target unseen this long, s"},
    }
    required_capabilities = ["vision", "drive", "odometry", "skill"]

    STAGES = ("search", "approach", "pick")

    async def setup(self) -> None:
        self._speed = float(self.params.get("speed", 0.2))
        self._reach = float(self.params.get("reach", 0.28))
        self._pick_duration = float(self.params.get("pick_duration", 25.0))
        self._lost_timeout = float(self.params.get("lost_timeout", 6.0))
        self._pick_retries = 0
        self._episode_started = False
        self._pick_phase2 = "fire"  # fire → closing → track
        self._close_left = 0.0
        self._stage = 0
        self._pick_t = 0.0
        self._last_seen = 0.0
        self._t = 0.0
        self._initial_range: Optional[float] = None
        self._last_range: Optional[float] = None
        self._last_fresh: Optional[Tuple[float, float, float]] = None
        self._last_target_world: Optional[Tuple[float, float]] = None
        self.last_observation = await self.device.read("vision")
        self.last_command = None

    async def tick(self, dt: float) -> SkillStatus:
        self._t += dt
        vision = await self.device.read("vision")
        self.last_observation = vision
        target = vision.get("target")
        age = vision.get("age_s")
        fresh = target is not None and (age is None or age < 1.0)
        if fresh:
            self._last_seen = self._t
            rng = float(target["range_m"])
            if self._initial_range is None:
                self._initial_range = rng
            self._last_range = rng
            self._last_fresh = (self._t, rng, math.radians(
                float(target["bearing_deg"])))
            if target.get("world_x") is not None:
                self._last_target_world = (float(target["world_x"]),
                                           float(target["world_y"]))

        stage = self.STAGES[self._stage]

        if stage == "search":
            if self._t - self._last_seen > self._lost_timeout:
                self.result_detail = "target not found"
                await self.device.write("drive", vx=0.0, vy=0.0, vyaw=0.0)
                return SkillStatus.FAILED
            if fresh:
                self._stage = 1
                return SkillStatus.RUNNING
            # slow sweep to bring the target into view
            command = {"vx": 0.0, "vy": 0.0, "vyaw": 0.6}
            await self.device.write("drive", **command)
            self.last_command = command
            return SkillStatus.RUNNING

        if stage == "approach":
            if self._t - self._last_seen > self._lost_timeout:
                self.result_detail = "lost the target mid-approach"
                await self.device.write("drive", vx=0.0, vy=0.0, vyaw=0.0)
                return SkillStatus.FAILED
            if not fresh:
                # close-range blackout: the ball is under the camera —
                # finish on the remembered world position via odometry,
                # but only if the memory is plausible (a phantom detection
                # can place it metres away; trust only nearby memories)
                if self._last_target_world is not None:
                    odom = await self.device.read("odometry")
                    self.last_observation = odom
                    wx, wy = self._last_target_world
                    d = math.hypot(wx - odom["x"], wy - odom["y"])
                    if d <= 0.30:
                        await self.device.write("drive", vx=0.0, vy=0.0, vyaw=0.0)
                        self._stage = 2
                        self._pick_t = 0.0
                        return SkillStatus.RUNNING
                    if d <= 0.6 and self._t - self._last_seen < 3.0:
                        bearing = _wrap_angle(
                            math.atan2(wy - odom["y"], wx - odom["x"]) - odom["yaw"])
                        vyaw = max(-1.2, min(1.2, 2.0 * bearing))
                        vx = 0.0 if abs(bearing) > 0.5 else 0.15
                        command = {"vx": vx, "vy": 0.0, "vyaw": vyaw}
                        await self.device.write("drive", **command)
                        self.last_command = command
                        return SkillStatus.RUNNING
                    # implausible memory: forget it and sweep again
                    self._last_target_world = None
                    self._stage = 0
                    return SkillStatus.RUNNING
                # no memory: hold position, keep the deadman fed
                await self.device.write("drive", vx=0.0, vy=0.0, vyaw=0.0)
                self.last_command = None
                return SkillStatus.RUNNING
            rng = float(target["range_m"])
            bearing = math.radians(float(target["bearing_deg"]))
            # fire a pick attempt as soon as we're roughly there; the
            # server's reach check (ground truth) is the real arbiter, and
            # its refusal message carries the true distance
            in_reach = rng <= max(self._reach, 0.45) and abs(bearing) < 0.35
            if not in_reach and self._last_fresh is not None:
                ft, frange, fbearing = self._last_fresh
                in_reach = (self._t - ft < 1.5 and frange <= self._reach * 1.15
                            and abs(fbearing) < 0.35)
            self._dbg = {"t": round(self._t, 1), "rng": round(rng, 3),
                         "bearing": round(bearing, 2), "reach": self._reach,
                         "in_reach": in_reach, "retries": self._pick_retries}
            if in_reach:
                await self.device.write("drive", vx=0.0, vy=0.0, vyaw=0.0)
                self._stage = 2
                self._pick_t = 0.0
                return SkillStatus.RUNNING
            vyaw = max(-1.2, min(1.2, 2.5 * bearing))
            vx = 0.0 if abs(bearing) > 0.5 else min(
                self._speed * self._correction, max(0.05, 0.8 * rng))
            if rng < 0.4:
                vx = min(vx, 0.15)  # close-range cap; ~0.15 m/s is the
                                    # walking policy's minimum effective speed
            command = {"vx": vx, "vy": 0.0, "vyaw": vyaw}
            await self.device.write("drive", **command)
            self.last_command = command
            return SkillStatus.RUNNING

        # pick: a closed attempt loop — fire, and if the server refuses with
        # its true distance, blind-close that gap and fire again, all
        # without going back to vision (the ball is under the camera now)
        if self._pick_phase2 == "fire":
            answer = await self.device.write("skill", name="ground_pick")
            if answer.get("accepted", False):
                self._pick_phase2 = "track"
                self._pick_t = 0.0
                return SkillStatus.RUNNING
            reason = str(answer.get("reason", ""))
            gap = _parse_gap(reason)  # "nothing in reach (0.45 m)"
            if gap is not None and self._pick_retries < 8:
                self._pick_retries += 1
                # wall-achieved walk speed is ~0.07 m/s at 0.2 cmd on the
                # MuJoCo policy; close most of the gap, keep a 0.2 m margin
                self._close_left = min(8.0, max(0.4, (gap - 0.20) / 0.07))
                self._pick_phase2 = "closing"
                return SkillStatus.RUNNING
            self.result_detail = f"ground_pick refused: {reason}"
            return SkillStatus.FAILED

        if self._pick_phase2 == "closing":
            self._close_left -= dt
            if self._close_left > 0:
                command = {"vx": 0.2, "vy": 0.0, "vyaw": 0.0}
                await self.device.write("drive", **command)
                self.last_command = command
                return SkillStatus.RUNNING
            await self.device.write("drive", vx=0.0, vy=0.0, vyaw=0.0)
            self._pick_phase2 = "fire"
            return SkillStatus.RUNNING

        # track: the episode is running on the server; watch it complete
        self._pick_t += dt
        self.last_command = None
        # (mock servers complete instantly and never report progress)
        try:
            state = await self.device.read("state")
            episode = (state or {}).get("episode") or {}
        except Exception:
            episode = {}
        if episode.get("active"):
            self._episode_started = True
        elif self._episode_started:
            self.result_detail = "fetched"
            return SkillStatus.SUCCEEDED
        if not self._episode_started and self._pick_t >= 4.0:
            # no episode reporting: the pick was instant (mock) — done
            self.result_detail = "fetched"
            return SkillStatus.SUCCEEDED
        if self._pick_t >= self._pick_duration:
            self.result_detail = "ground_pick episode did not complete"
            return SkillStatus.FAILED
        return SkillStatus.RUNNING

    async def teardown(self) -> None:
        await self.device.write("drive", vx=0.0, vy=0.0, vyaw=0.0)

    def progress(self) -> float:
        if self._stage == 2:
            return min(1.0, 0.85 + 0.15 * self._pick_t
                       / max(self._pick_duration, 1e-6))
        if self._stage == 1 and self._initial_range and self._last_range:
            close = max(0.0, min(1.0, 1.0 - self._last_range
                                 / self._initial_range))
            return 0.1 + 0.75 * close
        return 0.05 if self._stage == 0 else 0.1
