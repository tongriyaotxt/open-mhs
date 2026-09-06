"""Microduck MCP stdio server — boots a mock duck and exposes it to any
MCP-compatible agent (e.g. `kimi` CLI) as tools.

Stack: agent (MCP client) → open-mhs MCP server → cerebellum (walk_to /
look_at / pick_up + reflexes) → MicroduckDevice → MockMicroduckServer
(50 Hz physics, odometry, 8x8 ToF, procedural JPEG camera).

stdout is reserved for JSON-RPC; all diagnostics go to stderr.

Usage:
    python examples/microduck_mcp_server.py
"""

from __future__ import annotations

import asyncio
import os
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

OUT_GIF = Path(os.environ.get(
    "MICRODUCK_GIF",
    Path(__file__).resolve().parent / "out" / "microduck_kimi_mcp_demo.gif"))
FRAMES_PKL = OUT_GIF.with_suffix(".frames.pkl")


def log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


class Recorder:
    """Dashcam: poll odometry + head camera so the run can be replayed."""

    def __init__(self) -> None:
        self.frames = []
        self._task = None
        self._running = False

    async def start(self, duck) -> None:
        self._running = True
        self._task = asyncio.create_task(self._poll(duck))

    async def _poll(self, duck) -> None:
        camera = None
        n = 0
        while self._running:
            try:
                if n % 4 == 0:  # camera at ~5 Hz, odometry at ~20 Hz
                    camera = (await duck.read("camera"))["jpeg"]
                odom = await duck.read("odometry")
                self.frames.append({"odom": odom, "goal": None, "camera": camera})
                if n % 40 == 39:  # checkpoint every ~2 s; the host may kill
                    await asyncio.get_running_loop().run_in_executor(
                        None, self._dump)  # us without notice on shutdown
            except Exception:
                pass
            n += 1
            await asyncio.sleep(0.05)

    def _dump(self) -> None:
        FRAMES_PKL.parent.mkdir(parents=True, exist_ok=True)
        tmp = FRAMES_PKL.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            pickle.dump(self.frames, f)
        tmp.replace(FRAMES_PKL)

    async def stop(self) -> None:
        self._running = False
        if self._task is not None:
            await self._task
        self._dump()

    def render(self, picked: bool, out_path: Path) -> None:
        if not self.frames:
            return
        from microduck_kimi_demo import render_gif  # same scene constants
        step = max(1, len(self.frames) // 600)
        render_gif(self.frames[::step], picked, "Kimi-via-MCP", out_path)


async def main() -> None:
    from openmhs.adapters.robots.microduck import (
        MicroduckDevice, MockMicroduckServer,
    )
    from openmhs.cerebellum import (
        FetchSkill, LookAtSkill, PickUpSkill, Reflex, WalkToSkill,
    )
    from openmhs.mcp.server import MHSMcpServer

    # Same scene as examples/microduck_kimi_demo.py
    server = MockMicroduckServer()
    server.set_object(1.0, 0.35)          # yellow ball, world frame (m)
    server.add_obstacle(0.55, -0.25, 0.15)  # off-path red obstacle

    duck = MicroduckDevice("duck_001", server=server)
    await duck.connect()
    await duck.write("enabled", on=True)

    from openmhs.core.registry import DeviceRegistry
    registry = DeviceRegistry()
    await registry.register(duck)

    mcp_server = MHSMcpServer(registry)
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

    log(f"[boot] mock duck up on port {server.port}, "
        f"capabilities: {', '.join(await duck.discover())}")
    log("[boot] MCP stdio server ready — waiting for client")

    recorder = Recorder()
    await recorder.start(duck)
    try:
        await mcp_server.run_stdio()
    finally:
        await recorder.stop()
        log(f"[render] picked={server.object_picked}, "
            f"frames={len(recorder.frames)}")
        recorder.render(server.object_picked, OUT_GIF)


if __name__ == "__main__":
    asyncio.run(main())
