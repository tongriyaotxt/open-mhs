"""Tests for the Microduck adapter, mock server, and biped cerebellum skills."""

import asyncio
import io
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from openmhs.adapters.robots.microduck import (  # noqa: E402
    MAX_VX, MicroduckDevice, MockMicroduckServer,
)
from openmhs.cerebellum import (  # noqa: E402
    Cerebellum, LookAtSkill, PickUpSkill, Reflex, SkillStatus, WalkToSkill,
)
from openmhs.core.registry import DeviceRegistry  # noqa: E402


async def _make_duck(with_object: bool = False):
    registry = DeviceRegistry()
    server = MockMicroduckServer()
    if with_object:
        server.set_object(0.8, 0.2)
    duck = MicroduckDevice("duck_001", server=server)
    await duck.connect()
    await duck.write("enabled", on=True)
    await registry.register(duck)
    cerebellum = Cerebellum(registry, rate_hz=20.0)
    for cls in (WalkToSkill, LookAtSkill, PickUpSkill):
        cerebellum.register_skill(cls)
    return registry, server, duck, cerebellum


@pytest.mark.asyncio
async def test_discover_capabilities():
    registry, server, duck, _ = await _make_duck()
    try:
        caps = await duck.discover()
        for expected in ("drive", "head", "posture", "skill", "odometry",
                         "safety", "battery", "depth", "camera"):
            assert expected in caps
    finally:
        await registry.close_all()


@pytest.mark.asyncio
async def test_odometry_integration_and_deadman():
    """robot.move intents integrate into odometry; when intents stop, the
    applied velocity decays to zero (deadman) and the duck stands."""
    registry, server, duck, _ = await _make_duck()
    try:
        for _ in range(20):  # 1 s of forward intent at 20 Hz
            await duck.write("drive", vx=0.2, vy=0.0, vyaw=0.0)
            await asyncio.sleep(0.05)
        await duck.write("stop")
        await asyncio.sleep(0.2)  # let the state stream settle
        odom = await duck.read("odometry")
        assert 0.10 < odom["x"] < 0.30  # ~0.2 m walked, tolerate timing
        assert abs(odom["y"]) < 0.02
        state = await duck.read("state")
        assert state["policy"] == "stand"
        assert all(abs(v) < 1e-9 for v in state["move"]["applied"])
    finally:
        await registry.close_all()


@pytest.mark.asyncio
async def test_policy_speed_clamp_reported_via_limited_by():
    registry, server, duck, _ = await _make_duck()
    try:
        # device-side safety limit must refuse beyond-policy speeds
        with pytest.raises(Exception):
            await duck.write("drive", vx=MAX_VX + 0.5)
        # at the limit itself the intent goes through unclamped
        await duck.write("drive", vx=MAX_VX, vy=0.0, vyaw=0.0)
        await asyncio.sleep(0.15)
        state = await duck.read("state")
        assert state["move"]["limited_by"] == []
        assert abs(state["move"]["applied"][0] - MAX_VX) < 1e-6
    finally:
        await registry.close_all()


@pytest.mark.asyncio
async def test_fallen_reported_never_gated_but_enable_refused():
    registry, server, duck, _ = await _make_duck()
    try:
        server.knock_over()
        await asyncio.sleep(0.15)
        safety = await duck.read("safety")
        assert safety["fallen"] == 1.0
        # robot.enable{on:true} is refused while fallen, with a reason
        answer = await duck.write("enabled", on=True)
        assert answer["accepted"] is False
        assert answer["reason"] == "fallen"
        # a fallen duck physically cannot walk (physics, not a gate)
        await duck.write("drive", vx=0.2)
        await asyncio.sleep(0.15)
        state = await duck.read("state")
        assert all(abs(v) < 1e-9 for v in state["move"]["applied"])
    finally:
        await registry.close_all()


@pytest.mark.asyncio
async def test_battery_and_health():
    registry, server, duck, _ = await _make_duck()
    try:
        battery = await duck.read("battery")
        assert 6.0 <= battery["volts"] <= 8.4
        assert 0.0 <= battery["percent"] <= 100.0
        assert battery["healthy"] is True
    finally:
        await registry.close_all()


@pytest.mark.asyncio
async def test_depth_frame_and_obstacle():
    registry, server, duck, _ = await _make_duck()
    try:
        server.add_obstacle(1.0, 0.0, radius=0.15)  # dead ahead
        await asyncio.sleep(0.3)  # wait for a tof.frame
        depth = await duck.read("depth")
        assert depth["available"] is True
        assert depth["rows"] == 8 and depth["cols"] == 8
        assert len(depth["distance_mm"]) == 8  # 8 rows of 8
        # centre zones read ~0.85 m (1.0 m minus obstacle radius), in mm
        assert depth["distance_mm"][3][3] == pytest.approx(850, abs=20)
        assert depth["min_distance"] == pytest.approx(0.85, abs=0.02)
    finally:
        await registry.close_all()


@pytest.mark.asyncio
async def test_camera_frame_is_valid_jpeg():
    from PIL import Image

    registry, server, duck, _ = await _make_duck(with_object=True)
    try:
        cam = await duck.read("camera")
        assert cam["jpeg"][:2] == b"\xff\xd8"  # JPEG SOI
        img = Image.open(io.BytesIO(cam["jpeg"]))
        assert img.size == (320, 240)
        assert cam["encoding"] == "jpeg"
    finally:
        await registry.close_all()


@pytest.mark.asyncio
async def test_walk_to_skill(make_duck_viz):
    registry, server, duck, cerebellum = await _make_duck()
    viz = make_duck_viz(duck, server, goal=(0.6, 0.2))
    await viz.start()
    try:
        result = await cerebellum.run("walk_to", "duck_001",
                                      x=0.6, y=0.2, timeout=30.0)
        assert result.status == SkillStatus.SUCCEEDED
        odom = await duck.read("odometry")
        assert math.hypot(0.6 - odom["x"], 0.2 - odom["y"]) <= 0.15
        # teardown must leave the duck standing, not walking
        state = await duck.read("state")
        assert abs(state["move"]["requested"][0]) < 1e-9
    finally:
        await viz.finish()
        await registry.close_all()


@pytest.mark.asyncio
async def test_look_at_skill():
    registry, server, duck, cerebellum = await _make_duck()
    try:
        result = await cerebellum.run("look_at", "duck_001",
                                      x=0.5, y=0.5, z=0.0, timeout=10.0)
        assert result.status == SkillStatus.SUCCEEDED
        head = await duck.read("head")
        # target bearing is +45 deg; gaze yaw must roughly match
        assert head["head_yaw"] == pytest.approx(math.pi / 4, abs=0.1)
        assert head["head_pitch"] < 0  # looking down at the floor
    finally:
        await registry.close_all()


@pytest.mark.asyncio
async def test_pick_up_skill(make_duck_viz):
    registry, server, duck, cerebellum = await _make_duck(with_object=True)
    viz = make_duck_viz(duck, server, goal=(0.8, 0.2))
    await viz.start()
    try:
        result = await cerebellum.run("pick_up", "duck_001",
                                      x=0.8, y=0.2, timeout=30.0)
        assert result.status == SkillStatus.SUCCEEDED
        assert server.object_picked is True
    finally:
        await viz.finish()
        await registry.close_all()


@pytest.mark.asyncio
async def test_pick_up_refused_out_of_reach():
    """ground_pick is refused when the object is beyond the policy's reach."""
    registry, server, duck, cerebellum = await _make_duck()
    try:
        server.set_object(2.0, 0.0)  # far beyond ground_pick's reach
        answer = await duck.write("skill", name="ground_pick")
        assert answer["accepted"] is False
        assert "reach" in answer["reason"]
    finally:
        await registry.close_all()


@pytest.mark.asyncio
async def test_fallen_reflex_aborts_walk():
    registry, server, duck, cerebellum = await _make_duck()
    try:
        cerebellum.add_reflex(Reflex(
            "fallen_guard", "duck_001", "safety", "fallen", ">=", 1.0,
            action="abort", description="Abort any skill when the duck is down"))
        server.knock_over()
        await asyncio.sleep(0.15)  # let the state stream carry the fall
        result = await cerebellum.run("walk_to", "duck_001",
                                      x=1.0, y=0.0, timeout=10.0)
        assert result.status == SkillStatus.ABORTED
        assert result.aborted_by == "fallen_guard"
        assert result.reflex_reaction_s <= 2.0 / cerebellum.rate_hz
    finally:
        await registry.close_all()


@pytest.mark.asyncio
async def test_obstacle_reflex_aborts_walk(make_duck_viz):
    registry, server, duck, cerebellum = await _make_duck()
    viz = make_duck_viz(duck, server, goal=(1.0, 0.0))
    await viz.start()
    try:
        server.add_obstacle(0.4, 0.0, radius=0.15)  # right on the path
        cerebellum.add_reflex(Reflex(
            "obstacle_guard", "duck_001", "depth", "min_distance", "<", 0.30,
            action="abort", description="Abort when something is closer than 30 cm"))
        # avoid=False: proactive avoidance off, so the reflex floor is what
        # saves the duck (it stays the unconditional safety net)
        result = await cerebellum.run("walk_to", "duck_001", avoid=False,
                                      x=1.0, y=0.0, timeout=30.0)
        assert result.status == SkillStatus.ABORTED
        assert result.aborted_by == "obstacle_guard"
        # the duck stopped before reaching the obstacle
        odom = await duck.read("odometry")
        assert odom["x"] < 0.30
    finally:
        await viz.finish()
        await registry.close_all()
        await registry.close_all()
