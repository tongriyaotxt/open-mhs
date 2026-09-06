"""Microduck MCP stdio server — MuJoCo physics edition.

Same MCP tool surface as microduck_mcp_server.py, but the duck is simulated
by MuJoCo with the official RL policies (alpha_walking / alpha_ground_pick).
A MuJoCo viewer window opens so you can watch the agent drive the duck live.

Usage (usually spawned by an MCP client, e.g. kimi CLI):
    python examples/microduck_mcp_mujoco_server.py
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


async def main() -> None:
    from openmhs.adapters.robots.microduck import MicroduckDevice
    from openmhs.adapters.robots.microduck_mujoco import MujocoMicroduckServer
    from openmhs.cerebellum import (
        FetchSkill, LookAtSkill, PickUpSkill, Reflex, WalkToSkill,
    )
    from openmhs.mcp.server import MHSMcpServer

    assets = Path(__file__).resolve().parent / "mujoco_duck"
    video_pkl = Path(__file__).resolve().parent / "out" / "microduck_mujoco_video.frames.pkl"

    server = MujocoMicroduckServer(assets, viewer=True, record_video=True,
                                   video_path=str(video_pkl))
    import os
    ball = os.environ.get("MICRODUCK_BALL", "1.0,0.35").split(",")
    server.set_object(float(ball[0]), float(ball[1]))  # yellow ball (m)
    server.add_obstacle(0.55, -0.25, 0.15)  # red obstacle pillar

    duck = MicroduckDevice("duck_001", server=server)
    await duck.connect()
    await duck.write("enabled", on=True)

    from openmhs.core.registry import DeviceRegistry
    registry = DeviceRegistry()
    await registry.register(duck)

    mcp_server = MHSMcpServer(registry)
    # The MuJoCo sim runs slower than wall-clock when rendering (offscreen
    # renders ~100 ms each), so give skills room to finish.
    mcp_server.skill_timeout_s = 300.0
    # boot with everything learned in earlier lives
    habits_file = Path(__file__).resolve().parent.parent / "demos" / "habits.json"
    n_habits = mcp_server.cerebellum.load_habits(str(habits_file))
    mcp_server.cerebellum._habits_path = str(habits_file)
    for cls in (WalkToSkill, LookAtSkill, PickUpSkill, FetchSkill):
        mcp_server.cerebellum.register_skill(cls)
    mcp_server.cerebellum.add_reflex(Reflex(
        "fallen_guard", "duck_001", "safety", "fallen", ">=", 1.0,
        action="abort",
        description="Abort any skill when the duck falls"))
    mcp_server.cerebellum.add_reflex(Reflex(
        "obstacle_guard", "duck_001", "depth", "min_distance", "<", 0.12,
        action="abort",
        description="Emergency stop when an obstacle is within 12 cm ahead"))

    log(f"[boot] MuJoCo duck up on port {server.port}, "
        f"capabilities: {', '.join(await duck.discover())}")
    if n_habits:
        log(f"[boot] loaded {n_habits} habit(s) from {habits_file}")
    log("[boot] MCP stdio server ready — waiting for client")
    try:
        await mcp_server.run_stdio()
    finally:
        await server.stop()


if __name__ == "__main__":
    asyncio.run(main())
