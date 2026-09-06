"""Learning tests: DMP fitting/generalization, consolidation gating, habits."""

import asyncio
import math

import pytest

from openmhs.cerebellum import (
    Autonomy,
    Cerebellum,
    DMP,
    Demo,
    Reflex,
    SimArmDevice,
    SkillStatus,
)
from openmhs.cerebellum.dmp import AXES
from openmhs.cerebellum.learn import consolidate
from openmhs.core.registry import DeviceRegistry


def _min_jerk_demo(label, start, goal, n=100, dt=0.03):
    """Synthetic smooth (minimum-jerk) demonstration."""
    pts = []
    for k in range(n):
        u = k / (n - 1)
        blend = 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5
        pts.append({a: start[a] + (goal[a] - start[a]) * blend for a in AXES})
    return Demo(label=label, dt=dt, positions=pts, goal=dict(goal))


START = {"x": 300.0, "y": 0.0, "z": 400.0}
GOAL = {"x": 400.0, "y": 0.0, "z": 300.0}


def _err(a, b):
    return math.sqrt(sum((a[k] - b[k]) ** 2 for k in AXES))


# -- DMP unit tests ------------------------------------------------------------

def test_dmp_reproduces_demo():
    from openmhs.cerebellum.dmp import ALPHA_S

    demo = _min_jerk_demo("t", START, GOAL)
    dmp = DMP.fit(demo)
    dt = 0.05
    path = dmp.rollout(START, GOAL, dt=dt)
    assert _err(path[-1], GOAL) < 2.0  # converges to the goal
    # compare by canonical phase (rollout outlives the demo: it integrates
    # the spring tail beyond the trained phase range)
    errors = []
    for i, p in enumerate(path):
        s = math.exp(-ALPHA_S * (i * dt) / dmp.tau)
        if s < math.exp(-ALPHA_S):
            break
        u = -math.log(s) / ALPHA_S
        idx = min(int(u * (len(demo.positions) - 1)), len(demo.positions) - 1)
        errors.append(_err(p, demo.positions[idx]))
    assert sum(errors) / len(errors) < 8.0  # shape reproduced (mean mm)


def test_dmp_generalizes_to_new_goal():
    demo = _min_jerk_demo("t", START, GOAL)
    dmp = DMP.fit(demo)
    new_goal = {"x": 450.0, "y": 30.0, "z": 280.0}  # never demonstrated
    path = dmp.rollout(START, new_goal, dt=0.05)
    assert _err(path[-1], new_goal) < 2.0


def test_consolidation_requires_enough_demos():
    demos = [_min_jerk_demo("pick", START, GOAL)]
    result = consolidate("pick", demos, min_demos=3)
    assert not result.success
    assert result.practice_remaining == 2


def test_consolidation_rejects_inconsistent_demos():
    demos = [
        _min_jerk_demo("pick", START, GOAL),
        _min_jerk_demo("pick", START, {"x": 400.0, "y": 0.0, "z": 300.0}),
    ]
    # corrupt one demo: wildly different path (big detour in y)
    bad = _min_jerk_demo("pick", START, GOAL)
    for pt in bad.positions:
        pt["y"] += 120.0
    demos.append(bad)
    result = consolidate("pick", demos, min_demos=3, variance_threshold=25.0)
    assert not result.success
    assert result.variance > 25.0


# -- full loop integration -------------------------------------------------------

async def _brain_teach(registry, cerebellum, label, goal, counter):
    """Simulate the brain teaching with raw writes (L-shaped path)."""
    await cerebellum.begin_recording(label, "arm_001")
    device = registry.get_device("arm_001")  # recording proxy
    cur = await device.read("cartesian_position")
    mid = {"x": goal["x"], "y": goal["y"], "z": cur["z"]}
    for target in (mid, goal):
        while True:
            cur = await device.read("cartesian_position")
            d = _err(cur, target)
            if d <= 3.0:
                break
            step = min(6.0, d)
            cmd = {a: cur[a] + (target[a] - cur[a]) / d * step for a in AXES}
            await device.write("cartesian_position", **cmd)
            counter[0] += 1
            await asyncio.sleep(0.05)
    await cerebellum.end_recording(success=True)


@pytest.mark.asyncio
async def test_learned_skill_runs_and_generalizes():
    registry = DeviceRegistry()
    arm = SimArmDevice("arm_001", max_speed=150.0)
    await arm.connect()
    await registry.register(arm)
    cerebellum = Cerebellum(registry, rate_hz=20.0)
    cerebellum.register_defaults()
    try:
        counter = [0]
        goals = [
            {"x": 400.0, "y": 0.0, "z": 300.0},
            {"x": 410.0, "y": 10.0, "z": 300.0},
            {"x": 390.0, "y": -10.0, "z": 300.0},
        ]
        for g in goals:
            await cerebellum.run("reach", "arm_001", x=300, y=0, z=400, speed=150)
            await _brain_teach(registry, cerebellum, "pick", g, counter)
        brain_commands_teaching = counter[0]
        assert brain_commands_teaching > 30  # teaching took real effort

        result = cerebellum.consolidate("pick", "arm_001")
        assert result.success, result.message

        # new goal, inside the trained envelope, never demonstrated
        new_goal = {"x": 405.0, "y": 5.0, "z": 300.0}
        await cerebellum.run("reach", "arm_001", x=300, y=0, z=400, speed=150)
        counter[0] = 0
        learned = await cerebellum.run("learned_pick", "arm_001", **new_goal)
        assert learned.status == SkillStatus.SUCCEEDED
        pos = await arm.read("cartesian_position")
        assert _err(pos, new_goal) < 5.0
    finally:
        await registry.close_all()


@pytest.mark.asyncio
async def test_habit_autonomy_levels(make_arm_viz):
    registry = DeviceRegistry()
    arm = SimArmDevice("arm_001", max_speed=150.0)
    await arm.connect()
    await registry.register(arm)
    cerebellum = Cerebellum(registry, rate_hz=20.0)
    cerebellum.register_defaults()
    viz = make_arm_viz(arm, goal=(400, 0, 300))
    await viz.start()
    try:
        counter = [0]
        for g in ({"x": 400.0, "y": 0.0, "z": 300.0},
                  {"x": 410.0, "y": 10.0, "z": 300.0},
                  {"x": 390.0, "y": -10.0, "z": 300.0}):
            await cerebellum.run("reach", "arm_001", x=300, y=0, z=400, speed=150)
            await _brain_teach(registry, cerebellum, "pick", g, counter)
        cerebellum.consolidate("pick", "arm_001")

        goal = {"x": 400.0, "y": 0.0, "z": 300.0}

        # default: SUGGEST — proposes, does not act
        suggestion = await cerebellum.habit_check("arm_001", goal)
        assert suggestion is not None and "suggestion" in suggestion

        # AUTO — executes without the brain
        cerebellum.habits.set_autonomy("pick", Autonomy.AUTO)
        await cerebellum.run("reach", "arm_001", x=300, y=0, z=400, speed=150)
        outcome = await cerebellum.habit_check("arm_001", goal)
        assert outcome["auto_executed"] is True
        assert outcome["status"] == "SUCCEEDED"

        # OFF — habit ignored
        cerebellum.habits.set_autonomy("pick", Autonomy.OFF)
        assert await cerebellum.habit_check("arm_001", goal) is None

        # out-of-envelope goal — no habit applies even on AUTO
        cerebellum.habits.set_autonomy("pick", Autonomy.AUTO)
        far = await cerebellum.habit_check("arm_001", {"x": 100.0, "y": 300.0, "z": 100.0})
        assert far is None
    finally:
        await viz.finish()
        await registry.close_all()


@pytest.mark.asyncio
async def test_reflex_still_outranks_learned_skill(make_arm_viz):
    registry = DeviceRegistry()
    arm = SimArmDevice("arm_001", max_speed=150.0)
    await arm.connect()
    await registry.register(arm)
    cerebellum = Cerebellum(registry, rate_hz=20.0)
    cerebellum.register_defaults()
    viz = make_arm_viz(arm, goal=(400, 0, 300))
    await viz.start()
    try:
        counter = [0]
        for g in ({"x": 400.0, "y": 0.0, "z": 300.0},
                  {"x": 410.0, "y": 10.0, "z": 300.0},
                  {"x": 390.0, "y": -10.0, "z": 300.0}):
            await cerebellum.run("reach", "arm_001", x=300, y=0, z=400, speed=150)
            await _brain_teach(registry, cerebellum, "pick", g, counter)
        cerebellum.consolidate("pick", "arm_001")

        # obstacle right where the learned path descends
        arm.set_obstacle(400.0, 0.0, 360.0, 30.0)
        cerebellum.add_reflex(Reflex(
            name="obstacle_guard", device_id="arm_001", capability="proximity",
            key="distance", comparator="<", threshold=40.0, action="abort",
        ))
        await cerebellum.run("reach", "arm_001", x=300, y=0, z=400, speed=150)
        result = await cerebellum.run("learned_pick", "arm_001",
                                      x=400.0, y=0.0, z=300.0)
        assert result.status == SkillStatus.ABORTED
        assert result.aborted_by == "obstacle_guard"
    finally:
        await viz.finish()
        await registry.close_all()
