"""Test visualization: record what a test *did* and replay it as a GIF.

Every behavioural test can wrap its run in a viz recorder; the GIF lands in
tests/artifacts/<test_name>.gif so a human can *see* the duck walk / the arm
reach, not just read pass/fail. Set MHS_VIZ=0 to disable (CI stays fast).
"""

from __future__ import annotations

import asyncio
import io
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
ENABLED = os.environ.get("MHS_VIZ", "1") != "0"

BLUE = (31, 119, 180)
ORANGE = (255, 127, 14)
RED = (200, 60, 50)
YELLOW = (255, 216, 77)
GRID = (220, 220, 220)
GREEN = (60, 160, 90)


class DuckViz:
    """Top-down trail + duck-eye camera replay for duck (Microduck) tests."""

    def __init__(self, duck: Any, server: Any, name: str,
                 goal: Optional[Tuple[float, float]] = None):
        self.duck = duck
        self.server = server
        self.name = name
        self.goal = goal
        self.frames: List[Image.Image] = []
        self._trail: List[Tuple[float, float]] = []
        self._running = False
        self._task: Optional[asyncio.Task] = None

    async def start(self) -> None:
        if not ENABLED:
            return
        self._running = True
        self._task = asyncio.create_task(self._poll())

    async def _poll(self) -> None:
        while self._running:
            try:
                odom = await self.duck.read("odometry")
                self._trail.append((odom["x"], odom["y"]))
                self.frames.append(self._draw(odom))
            except Exception:
                pass
            await asyncio.sleep(0.15)

    async def finish(self) -> Optional[Path]:
        if not ENABLED:
            return None
        self._running = False
        if self._task is not None:
            await self._task
            self._task = None
        if not self.frames:
            return None
        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        out = ARTIFACTS / f"{self.name}.gif"
        step = max(1, len(self.frames) // 150)
        frames = self.frames[::step]
        frames[0].save(out, save_all=True, append_images=frames[1:],
                       duration=120, loop=0)
        return out

    # -- drawing ------------------------------------------------------------

    def _draw(self, odom: Dict[str, Any]) -> Image.Image:
        W, H = 640, 280
        img = Image.new("RGB", (W, H), "white")
        d = ImageDraw.Draw(img)

        # left: top-down map, world x∈[-0.3,1.5] y∈[-0.9,0.9]
        def px(wx: float, wy: float) -> Tuple[float, float]:
            return (20 + (wx + 0.3) / 1.8 * 340, 150 - wy / 0.9 * 120)

        for gx in range(-1, 9):
            x0 = px(gx * 0.2, 0)[0]
            d.line([(x0, 20), (x0, 280)], fill=GRID)
        for gy in range(-4, 5):
            y0 = px(0, gy * 0.2)[1]
            d.line([(20, y0), (360, y0)], fill=GRID)
        d.text((24, 4), f"{self.name}  ({odom['x']:.2f}, {odom['y']:.2f})",
               fill="black")

        for ox, oy, orad in getattr(self.server, "obstacles", []):
            cx, cy = px(ox, oy)
            r = orad / 1.8 * 340
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=RED)
        obj = getattr(self.server, "object", None)
        if obj and not obj.get("picked"):
            cx, cy = px(obj["x"], obj["y"])
            d.ellipse([cx - 8, cy - 8, cx + 8, cy + 8], fill=YELLOW,
                      outline=(150, 120, 0))
        if self.goal:
            gx, gy = px(*self.goal)
            d.text((gx - 6, gy - 10), "*", fill=RED)
        if len(self._trail) > 1:
            d.line([px(x, y) for x, y in self._trail], fill=BLUE, width=2)
        # duck heading arrow
        x0, y0 = px(odom["x"], odom["y"])
        yaw = odom.get("yaw", 0.0)
        x1, y1 = px(odom["x"] + 0.12 * math.cos(yaw),
                    odom["y"] + 0.12 * math.sin(yaw))
        d.line([(x0, y0), (x1, y1)], fill=ORANGE, width=3)
        d.ellipse([x0 - 3, y0 - 3, x0 + 3, y0 + 3], fill=ORANGE)

        # right: duck-eye camera (perception cache — zero extra render cost)
        frame = self.server.latest_frame() if hasattr(self.server, "latest_frame") else None
        if frame:
            cam = Image.open(io.BytesIO(frame)).resize((260, 195))
            img.paste(cam, (375, 60))
        d.text((375, 30), "duck eye", fill="black")
        return img


class ArmViz:
    """Top-down (X-Y) + side (X-Z) trajectory replay for SimArmDevice tests."""

    def __init__(self, arm: Any, name: str,
                 goal: Optional[Tuple[float, float, float]] = None):
        self.arm = arm
        self.name = name
        self.goal = goal
        self.frames: List[Image.Image] = []
        self._trail: List[Tuple[float, float, float]] = []
        self._running = False
        self._task: Optional[asyncio.Task] = None

    async def start(self) -> None:
        if not ENABLED:
            return
        self._running = True
        self._task = asyncio.create_task(self._poll())

    async def _poll(self) -> None:
        while self._running:
            try:
                pos = await self.arm.read("cartesian_position")
                self._trail.append((pos["x"], pos["y"], pos["z"]))
                self.frames.append(self._draw(pos))
            except Exception:
                pass
            await asyncio.sleep(0.1)

    async def finish(self) -> Optional[Path]:
        if not ENABLED:
            return None
        self._running = False
        if self._task is not None:
            await self._task
            self._task = None
        if not self.frames:
            return None
        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        out = ARTIFACTS / f"{self.name}.gif"
        step = max(1, len(self.frames) // 150)
        frames = self.frames[::step]
        frames[0].save(out, save_all=True, append_images=frames[1:],
                       duration=100, loop=0)
        return out

    def _draw(self, pos: Dict[str, Any]) -> Image.Image:
        W, H = 640, 300
        img = Image.new("RGB", (W, H), "white")
        d = ImageDraw.Draw(img)
        d.text((10, 4), f"{self.name}  x={pos['x']:.0f} y={pos['y']:.0f} "
                        f"z={pos['z']:.0f} mm", fill="black")

        panels = [("top (x→, y↑)", 20, "xy"), ("side (x→, z↑)", 340, "xz")]
        for title, ox0, mode in panels:
            def px(a: float, b: float, ox0=ox0, mode=mode) -> Tuple[float, float]:
                if mode == "xy":  # a=x∈[0,600]mm, b=y∈[-300,300]mm
                    return (ox0 + a / 600 * 280, 260 - (b + 300) / 600 * 240)
                return (ox0 + a / 600 * 280, 260 - b / 400 * 240)
            d.text((ox0, 20), title, fill="gray")
            obs = getattr(self.arm, "_obstacle", None)
            if obs:
                cx, cy = px(obs[0], obs[1] if mode == "xy" else obs[2])
                r = obs[3] / 600 * 280
                d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=RED, width=2)
            if self.goal:
                gx, gy = px(self.goal[0],
                            self.goal[1] if mode == "xy" else self.goal[2])
                d.text((gx - 5, gy - 8), "*", fill=RED)
            if len(self._trail) > 1:
                d.line([px(t[0], t[1] if mode == "xy" else t[2])
                        for t in self._trail], fill=BLUE, width=2)
            ex, ey = px(pos["x"], pos["y"] if mode == "xy" else pos["z"])
            d.ellipse([ex - 4, ey - 4, ex + 4, ey + 4], fill=ORANGE)
        grip_force = getattr(self.arm, "_gripper_force", 0.0)
        d.text((10, 285), f"grip force: {grip_force:.0f}%", fill=GREEN)
        return img
