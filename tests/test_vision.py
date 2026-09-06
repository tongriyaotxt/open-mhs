"""Tests for vision-driven skills, full-sensory episodes and scene-gated habits."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from openmhs.adapters.robots.microduck import MicroduckDevice, MockMicroduckServer
from openmhs.cerebellum import (
    Cerebellum, FetchSkill, LookAtSkill, PickUpSkill, Reflex, WalkToSkill,
)
from openmhs.cerebellum.habit import Autonomy
from openmhs.cerebellum.perception import analyze_scene
from openmhs.core.registry import DeviceRegistry


async def _make_duck(with_object=True, obstacle=None):
    registry = DeviceRegistry()
    server = MockMicroduckServer()
    if with_object:
        server.set_object(1.0, 0.35)
    if obstacle:
        server.add_obstacle(*obstacle)
    duck = MicroduckDevice("duck_001", server=server)
    await duck.connect()
    await duck.write("enabled", on=True)
    await registry.register(duck)
    return registry, server, duck


def _cerebellum(registry, with_obstacle_reflex=True):
    cb = Cerebellum(registry, rate_hz=20.0)
    for cls in (WalkToSkill, LookAtSkill, PickUpSkill, FetchSkill):
        cb.register_skill(cls)
    cb.add_reflex(Reflex("fallen_guard", "duck_001", "safety", "fallen",
                         ">=", 1.0, action="abort"))
    if with_obstacle_reflex:
        cb.add_reflex(Reflex("obstacle_guard", "duck_001", "depth",
                             "min_distance", "<", 0.12, action="abort"))
    return cb


@pytest.mark.asyncio
async def test_perception_finds_ball_and_obstacle():
    registry, server, duck = await _make_duck(obstacle=(0.55, -0.25, 0.15))
    try:
        import asyncio
        await asyncio.sleep(0.5)  # let the perception loop run once
        cam = await duck.read("camera")
        scene = analyze_scene(cam["jpeg"], {"x": 0.0, "y": 0.0, "yaw": 0.0})
        assert scene["target"] is not None
        assert scene["target"]["name"] == "yellow_ball"
        assert 0.5 < scene["target"]["range_m"] < 2.0
        assert any(o["name"] == "red_obstacle" for o in scene["obstacles"])
    finally:
        await registry.close_all()


@pytest.mark.asyncio
async def test_vision_capability_stream():
    registry, server, duck = await _make_duck()
    try:
        import asyncio
        await asyncio.sleep(0.5)
        vision = await duck.read("vision")
        assert vision["target"] is not None
        assert vision["target"]["bearing_deg"] > 0  # ball is to the left
        assert vision["age_s"] is not None and vision["age_s"] < 2.0
        frame = await duck.read("camera_frame")
        assert frame["jpeg"] and frame["jpeg"][:2] == b"\xff\xd8"
    finally:
        await registry.close_all()


@pytest.mark.asyncio
async def test_fetch_skill_visual_servo(make_duck_viz):
    registry, server, duck = await _make_duck()
    viz = make_duck_viz(duck, server, goal=(1.0, 0.35))
    await viz.start()
    try:
        cb = _cerebellum(registry)
        result = await cb.run("fetch", "duck_001", timeout=60.0)
        assert result.status.name == "SUCCEEDED", result.detail
        assert server.object_picked
    finally:
        await viz.finish()
        await registry.close_all()


@pytest.mark.asyncio
async def test_walk_to_veers_around_obstacle(make_duck_viz):
    # obstacle dead ahead on the straight line to the target
    registry, server, duck = await _make_duck(obstacle=(0.5, 0.0, 0.15))
    viz = make_duck_viz(duck, server, goal=(1.0, 0.0))
    await viz.start()
    try:
        cb = _cerebellum(registry)
        result = await cb.run("walk_to", "duck_001", x=1.0, y=0.0, timeout=60.0)
        # may still get reflex-aborted in the worst case, but should arrive
        assert result.status.name == "SUCCEEDED", (
            f"{result.status.name} aborted_by={result.aborted_by}")
    finally:
        await viz.finish()
        await registry.close_all()


@pytest.mark.asyncio
async def test_full_sensory_episode_and_scene_habit(tmp_path, make_duck_viz):
    registry, server, duck = await _make_duck()
    viz = make_duck_viz(duck, server, goal=(1.0, 0.35))
    await viz.start()
    try:
        cb = _cerebellum(registry)
        await cb.begin_recording("捡黄球", "duck_001", full=True,
                                 out_dir=str(tmp_path))
        result = await cb.run("fetch", "duck_001", timeout=60.0)
        assert result.status.name == "SUCCEEDED"
        info = await cb.end_recording(success=True)
        assert info and info["episode"]["transitions"] > 5
        assert info["episode"]["actions"] > 0

        # episode on disk: transitions carry vision + actions; frames saved
        ep_dir = Path(info["episode"]["episode_dir"])
        lines = (ep_dir / "transitions.jsonl").read_text(
            encoding="utf-8").strip().splitlines()
        first = json.loads(lines[0])
        assert "vision" in first["obs"] and "odometry" in first["obs"]
        assert first["obs"]["vision"]["target"] is not None
        assert any(ep_dir.joinpath("frames").iterdir())

        # consolidate → scene-gated habit; AUTO fires fetch with zero planning
        out = cb.consolidate_episode_habit("捡黄球", "duck_001",
                                           autonomy=Autonomy.AUTO)
        assert out["success"], out["message"]

        # reset the scene: duck back at origin, ball in view again — the
        # habit should re-fetch it on request with zero planning
        server.x, server.y, server.yaw = 0.0, 0.0, 0.0
        server.set_object(0.9, -0.3)
        import asyncio
        await asyncio.sleep(0.6)  # let perception see the new ball
        outcome = await cb.habit_check("duck_001", {})
        assert outcome is not None and outcome.get("auto_executed")
        assert outcome["status"] == "SUCCEEDED"
        assert server.object_picked
    finally:
        await viz.finish()
        await registry.close_all()


@pytest.mark.asyncio
async def test_habit_scene_gate_blocks_wrong_scene():
    registry, server, duck = await _make_duck(with_object=False)  # no ball!
    try:
        cb = _cerebellum(registry)
        cb.consolidate_episode_habit.__self__  # habit without episodes fails
        out = cb.consolidate_episode_habit("捡黄球", "duck_001")
        assert not out["success"]  # nothing learned yet
        # even with a habit injected, no ball in view → no trigger
        from openmhs.cerebellum.habit import Habit
        cb.habits.add(Habit("捡黄球", "fetch", "duck_001", {},
                            autonomy=Autonomy.AUTO,
                            scene_precondition={"require_target": True}))
        assert await cb.habit_check("duck_001", {}) is None
    finally:
        await registry.close_all()


@pytest.mark.asyncio
async def test_mcp_background_skill(make_duck_viz):
    from openmhs.mcp.server import MHSMcpServer
    registry, server, duck = await _make_duck()
    viz = make_duck_viz(duck, server)
    await viz.start()
    try:
        mcp = MHSMcpServer(registry)
        for cls in (WalkToSkill, FetchSkill):
            mcp.cerebellum.register_skill(cls)
        r = await mcp.call_tool("mhs_skill_run", {
            "skill": "fetch", "device_id": "duck_001", "background": True})
        assert "started" in r[0]["text"]
        import asyncio
        for _ in range(600):
            await asyncio.sleep(0.1)
            s = await mcp.call_tool("mhs_skill_status", {})
            if "'running': False" in s[0]["text"]:
                break
        s = await mcp.call_tool("mhs_skill_status", {})
        assert "'status': 'SUCCEEDED'" in s[0]["text"]
        assert server.object_picked
    finally:
        await viz.finish()
        await registry.close_all()
