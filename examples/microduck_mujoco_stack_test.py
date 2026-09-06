"""End-to-end headless test of the MuJoCo backend stack.

device -> cerebellum (walk_to / look_at / pick_up + reflexes) -> MujocoMicroduckServer
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from openmhs.adapters.robots.microduck import MicroduckDevice
from openmhs.adapters.robots.microduck_mujoco import MujocoMicroduckServer
from openmhs.cerebellum import (
    Cerebellum, LookAtSkill, PickUpSkill, Reflex, WalkToSkill,
)
from openmhs.core.registry import DeviceRegistry


async def main() -> None:
    assets = Path(__file__).resolve().parent / "mujoco_duck"
    server = MujocoMicroduckServer(assets, viewer=True, record_video=True,
                                   video_path=str(Path(__file__).resolve().parent
                                                  / "out" / "stack_test_video.frames.pkl"))
    server.set_object(1.0, 0.35)
    server.add_obstacle(0.55, -0.25, 0.15)

    duck = MicroduckDevice("duck_001", server=server)
    await duck.connect()
    await duck.write("enabled", on=True)
    print("[test] capabilities:", await duck.discover())

    registry = DeviceRegistry()
    await registry.register(duck)
    cb = Cerebellum(registry, rate_hz=20.0)
    for cls in (WalkToSkill, LookAtSkill, PickUpSkill):
        cb.register_skill(cls)
    cb.add_reflex(Reflex("fallen_guard", "duck_001", "safety", "fallen",
                         ">=", 1.0, action="abort"))

    cam = await duck.read("camera")
    print("[test] camera frame bytes:", len(cam["jpeg"]))

    r = await cb.run("walk_to", "duck_001", x=0.8, y=0.3, timeout=60.0)
    print("[test] walk_to:", r.status.name, r.detail)
    assert r.status.name == "SUCCEEDED", "walk_to failed"

    r = await cb.run("pick_up", "duck_001", x=1.0, y=0.35, timeout=60.0)
    print("[test] pick_up:", r.status.name, r.detail)
    assert r.status.name == "SUCCEEDED", "pick_up failed"

    await asyncio.sleep(3.5)  # let the pick episode finish + attach
    print("[test] object_picked:", server.object_picked)
    assert server.object_picked, "ball was not picked"
    print("[test] video frames:", len(server.video_frames))

    await registry.close_all()
    await server.stop()
    print("[test] PASS")


if __name__ == "__main__":
    asyncio.run(main())
