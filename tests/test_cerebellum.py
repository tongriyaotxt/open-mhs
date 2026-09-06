"""Cerebellum core tests: convergence, reflex latency, forward-model anomaly."""

import asyncio

import pytest

from openmhs.cerebellum import (
    Cerebellum,
    ExponentialApproachModel,
    Reflex,
    SimArmDevice,
    SkillStatus,
)
from openmhs.core.registry import DeviceRegistry


async def _make_cerebellum():
    registry = DeviceRegistry()
    arm = SimArmDevice("arm_001", max_speed=150.0)
    await arm.connect()
    await registry.register(arm)
    cerebellum = Cerebellum(registry, rate_hz=20.0)
    cerebellum.register_defaults()
    return registry, arm, cerebellum


@pytest.mark.asyncio
async def test_reach_converges(make_arm_viz):
    registry, arm, cerebellum = await _make_cerebellum()
    viz = make_arm_viz(arm, goal=(450, 100, 200))
    await viz.start()
    try:
        fm = ExponentialApproachModel(plant_max_speed=150.0, anomaly_threshold=15.0)
        result = await cerebellum.run(
            "reach", "arm_001", forward_model=fm, x=450, y=100, z=200, speed=120
        )
        assert result.status == SkillStatus.SUCCEEDED
        pos = await arm.read("cartesian_position")
        err = ((pos["x"] - 450) ** 2 + (pos["y"] - 100) ** 2 + (pos["z"] - 200) ** 2) ** 0.5
        assert err < 2.5
        # clean run: no anomalies
        assert result.max_prediction_error < 15.0
    finally:
        await viz.finish()
        await registry.close_all()


@pytest.mark.asyncio
async def test_reflex_aborts_fast(make_arm_viz):
    registry, arm, cerebellum = await _make_cerebellum()
    viz = make_arm_viz(arm, goal=(450, 100, 150))
    await viz.start()
    try:
        # move to a known start
        await cerebellum.run("reach", "arm_001", x=300, y=200, z=300, speed=150)
        # obstacle directly on the path to the next target
        arm.set_obstacle(375.0, 150.0, 225.0, 40.0)
        cerebellum.add_reflex(Reflex(
            name="obstacle_guard", device_id="arm_001", capability="proximity",
            key="distance", comparator="<", threshold=40.0, action="abort",
        ))
        result = await cerebellum.run("reach", "arm_001", x=450, y=100, z=150, speed=120)
        assert result.status == SkillStatus.ABORTED
        assert result.aborted_by == "obstacle_guard"
        assert result.reflex_reaction_s is not None
        assert result.reflex_reaction_s <= 2.0 / cerebellum.rate_hz  # ≤ 2 ticks
    finally:
        await viz.finish()
        await registry.close_all()


@pytest.mark.asyncio
async def test_forward_model_detects_anomaly_and_recovers(make_arm_viz):
    registry, arm, cerebellum = await _make_cerebellum()
    viz = make_arm_viz(arm, goal=(300, 200, 300))
    await viz.start()
    try:
        fm = ExponentialApproachModel(plant_max_speed=150.0, anomaly_threshold=15.0)
        task = asyncio.create_task(
            cerebellum.run("reach", "arm_001", forward_model=fm,
                           x=300, y=200, z=300, speed=120)
        )
        await asyncio.sleep(0.5)
        arm.disturb(dy=40.0)
        result = await task
        assert result.max_prediction_error > 15.0  # anomaly detected
        assert result.corrections_applied >= 1     # cerebellum slowed down
        assert result.status == SkillStatus.SUCCEEDED  # and still converged
    finally:
        await viz.finish()
        await registry.close_all()


@pytest.mark.asyncio
async def test_grasp_with_force_feedback(make_arm_viz):
    registry, arm, cerebellum = await _make_cerebellum()
    viz = make_arm_viz(arm, goal=(400, 0, 100))
    await viz.start()
    try:
        arm.set_object(width_pct=30.0)
        result = await cerebellum.run(
            "grasp", "arm_001", x=400, y=0, z=100, target_force=30.0, speed=150
        )
        assert result.status == SkillStatus.SUCCEEDED
        grip = await arm.read("gripper")
        assert grip["force"] >= 30.0
    finally:
        await viz.finish()
        await registry.close_all()
