"""Simulated arm with first-order dynamics, for cerebellum demos and tests.

Unlike the base RobotArmDevice (which teleports to commanded positions),
SimArmDevice behaves like real hardware: commands set a *target*, and an
internal physics loop moves the actual end-effector toward it at a limited
speed. It also supports disturbances (a "push"), a virtual obstacle, and a
simple gripper contact-force model.

The base adapter is untouched — this subclass lives in the cerebellum
package so existing users are unaffected.
"""

from __future__ import annotations

import asyncio
import math
import random
from typing import Any, Dict, Optional, Tuple

from openmhs.adapters.robots import RobotArmDevice
from openmhs.core import DeviceCapability, DeviceState


def _dist3(a: Dict[str, float], b: Dict[str, float]) -> float:
    return math.sqrt(
        (a["x"] - b["x"]) ** 2 + (a["y"] - b["y"]) ** 2 + (a["z"] - b["z"]) ** 2
    )


class SimArmDevice(RobotArmDevice):
    """Robot arm simulator with realistic command/state separation."""

    def __init__(self, device_id: str, dof: int = 6, max_speed: float = 150.0,
                 sim_dt: float = 0.01):
        super().__init__(device_id, dof)
        # advertise the extra exteroceptive sense
        self._metadata.capabilities.append(
            DeviceCapability(
                name="proximity",
                description="Distance from end-effector to nearest obstacle (mm)",
                parameters={},
                read_only=True,
            )
        )
        self._max_speed = float(max_speed)  # mm/s
        self._sim_dt = float(sim_dt)
        self._target_position = dict(self._position)
        self._obstacle: Optional[Tuple[float, float, float, float]] = None  # x,y,z,r
        self._object_width_pct: Optional[float] = None  # gripper stroke % at contact
        self._gripper_force = 0.0
        self._stiffness = 5.0  # force % per stroke % past contact
        self._noise_mm = 0.0
        self._physics_task: Optional[asyncio.Task] = None

    # -- simulation controls (used by demos/tests) -------------------------

    def disturb(self, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0) -> None:
        """Instantly offset the actual position, like a push or a slip."""
        self._position["x"] += dx
        self._position["y"] += dy
        self._position["z"] += dz

    def set_obstacle(self, x: float, y: float, z: float, r: float) -> None:
        """Place a spherical obstacle."""
        self._obstacle = (x, y, z, r)

    def clear_obstacle(self) -> None:
        self._obstacle = None

    def set_object(self, width_pct: float = 30.0) -> None:
        """Put a graspable object between the gripper jaws.

        width_pct: object width as % of gripper stroke; contact happens when
        the gripper closes past (100 - width_pct).
        """
        self._object_width_pct = float(width_pct)

    def clear_object(self) -> None:
        self._object_width_pct = None

    # -- lifecycle ----------------------------------------------------------

    async def connect(self) -> bool:
        self._set_state(DeviceState.ONLINE)
        self._physics_task = asyncio.create_task(self._physics_loop())
        return True

    async def close(self) -> None:
        if self._physics_task:
            self._physics_task.cancel()
            try:
                await self._physics_task
            except asyncio.CancelledError:
                pass
            self._physics_task = None
        await super().close()

    async def _physics_loop(self) -> None:
        while True:
            step = self._max_speed * self._sim_dt
            d = _dist3(self._target_position, self._position)
            if d > 1e-9:
                move = min(step, d)
                ratio = move / d
                for axis in ("x", "y", "z"):
                    self._position[axis] += (
                        self._target_position[axis] - self._position[axis]
                    ) * ratio
            self._moving = d > 0.5
            self._update_gripper_force()
            await asyncio.sleep(self._sim_dt)

    def _update_gripper_force(self) -> None:
        if self._object_width_pct is None:
            self._gripper_force = 0.0
            return
        contact_at = 100.0 - self._object_width_pct
        past = self._gripper_pos - contact_at
        self._gripper_force = min(100.0, max(0.0, past * self._stiffness))

    # -- MHS interface -------------------------------------------------------

    async def _do_read(self, capability: str, **params: Any) -> Dict[str, Any]:
        if capability == "proximity":
            return {"distance": self._obstacle_distance(), "unit": "mm"}
        if capability == "cartesian_position":
            pos = self._position.copy()
            if self._noise_mm > 0:
                for axis in ("x", "y", "z"):
                    pos[axis] += random.uniform(-self._noise_mm, self._noise_mm)
            return pos
        if capability == "gripper":
            return {"position": self._gripper_pos, "force": self._gripper_force, "unit": "%"}
        return await super()._do_read(capability, **params)

    async def _do_write(self, capability: str, **params: Any) -> Dict[str, Any]:
        if capability == "cartesian_position":
            # real hardware: command sets the target, the plant follows
            self._target_position = {
                "x": float(params.get("x", self._target_position["x"])),
                "y": float(params.get("y", self._target_position["y"])),
                "z": float(params.get("z", self._target_position["z"])),
            }
            return {"target": self._target_position.copy()}
        if capability == "home":
            result = await super()._do_write(capability, **params)
            self._target_position = dict(self._position)
            return result
        return await super()._do_write(capability, **params)

    def _obstacle_distance(self) -> float:
        if self._obstacle is None:
            return float("inf")
        ox, oy, oz, r = self._obstacle
        center_dist = math.sqrt(
            (self._position["x"] - ox) ** 2
            + (self._position["y"] - oy) ** 2
            + (self._position["z"] - oz) ** 2
        )
        return max(0.0, center_dist - r)
