"""LearnedSkill — a DMP crystallized into a standard cerebellum skill.

Once consolidated, a learned skill is just a Skill: it runs in the same
control loop, under the same reflexes and forward-model supervision as
hand-written skills. The brain calls it by name — or the habit engine
fires it without the brain at all.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Type

from openmhs.cerebellum.dmp import AXES, S_END, DMP
from openmhs.cerebellum.skill import Skill, SkillStatus


def _dist3(a: Dict[str, float], b: Dict[str, float]) -> float:
    return math.sqrt(sum((a.get(k, 0.0) - b.get(k, 0.0)) ** 2 for k in AXES))


class LearnedSkill(Skill):
    """Base for DMP-backed skills. Use `make_learned_skill` to instantiate."""

    name = "learned"
    description = "A skill learned from demonstrations."
    params_schema = {
        "x": {"type": "number", "description": "Goal X in mm (optional; defaults to trained goal)"},
        "y": {"type": "number", "description": "Goal Y in mm"},
        "z": {"type": "number", "description": "Goal Z in mm"},
        "time_scale": {"type": "number", "description": ">1 slower, <1 faster", "default": 1.0},
    }
    required_capabilities = ["cartesian_position"]

    dmp: Optional[DMP] = None
    goal_envelope: Dict[str, tuple] = {}

    async def setup(self) -> None:
        if self.dmp is None:
            raise ValueError("LearnedSkill has no DMP bound")
        start = await self.device.read("cartesian_position")
        self.last_observation: Dict[str, Any] = start
        self.last_command: Optional[Dict[str, Any]] = None
        self._p = {a: float(start.get(a, 0.0)) for a in AXES}
        self._v = {a: 0.0 for a in AXES}
        self._s = 1.0
        tg = self.dmp.train_goal
        self._goal = {
            a: float(self.params[a]) if a in self.params else tg[a] for a in AXES
        }
        self._scales = {}
        for a in AXES:
            d = self._goal[a] - self._p[a]
            self._scales[a] = d if abs(d) > 1e-6 else 1.0
        self._tau = self.dmp.tau * float(self.params.get("time_scale", 1.0))
        self._max_cmd_speed = float(self.params.get("speed", 200.0))
        self._tolerance = float(self.params.get("tolerance", 5.0))

    async def tick(self, dt: float) -> SkillStatus:
        obs = await self.device.read("cartesian_position")
        self.last_observation = obs

        if self._s < S_END:
            # shape finished; wait for the plant to physically arrive
            self.last_command = None
            if _dist3(obs, self._goal) <= self._tolerance:
                self.result_detail = (
                    f"learned skill '{self.name}' reached goal "
                    f"(trained on '{self.dmp.label}')"
                )
                return SkillStatus.SUCCEEDED
            # hold at goal until the plant catches up
            await self.device.write("cartesian_position", **self._goal)
            return SkillStatus.RUNNING

        # advance the DMP one tick (internal reference trajectory)
        from openmhs.cerebellum.dmp import ALPHA_Z, BETA_Z, ALPHA_S

        for a in AXES:
            ax = self.dmp.axes[a]
            f = ax.forcing(self._s)
            acc = (ALPHA_Z * (BETA_Z * (self._goal[a] - self._p[a]) - self._v[a])
                   + self._scales[a] * f) / self._tau
            self._v[a] += acc * dt
            self._p[a] += self._v[a] * dt / self._tau
        self._s += (-ALPHA_S * self._s) * dt / self._tau

        # command the plant toward the reference, speed-capped (closed loop)
        step_cap = self._max_cmd_speed * self._correction * dt
        delta = {a: self._p[a] - obs[a] for a in AXES}
        d = math.sqrt(sum(v * v for v in delta.values()))
        command = dict(self._p)
        if d > step_cap > 0:
            ratio = step_cap / d
            command = {a: obs[a] + delta[a] * ratio for a in AXES}
        await self.device.write("cartesian_position", **command)
        self.last_command = command
        return SkillStatus.RUNNING

    async def teardown(self) -> None:
        try:
            pos = await self.device.read("cartesian_position")
            await self.device.write("cartesian_position", **pos)
        except Exception:
            pass

    def progress(self) -> float:
        return max(0.0, min(1.0, 1.0 - math.log(max(self._s, 1e-6)) / math.log(S_END)))


def make_learned_skill(label: str, dmp: DMP,
                       goal_envelope: Dict[str, tuple]) -> Type[LearnedSkill]:
    """Bind a DMP into a registered Skill class."""
    safe = "".join(c if c.isalnum() or c == "_" else "_" for c in label)
    attrs = {
        "name": f"learned_{safe}",
        "description": (
            f"Skill learned from {label!r} demonstrations. "
            "Generalizes to new goal positions via DMP spatial scaling."
        ),
        "dmp": dmp,
        "goal_envelope": goal_envelope,
    }
    return type(f"LearnedSkill_{safe}", (LearnedSkill,), attrs)
