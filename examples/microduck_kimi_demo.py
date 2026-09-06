"""Microduck × Kimi × camera — end-to-end "see target → walk up → pick it up".

Brain (Moonshot Kimi, tool-calling) → open-mhs cerebellum (walk_to / look_at /
pick_up + reflexes) → MicroduckDevice → MockMicroduckServer (the real duck's
JSON-RPC protocol, simulated 50 Hz physics + ToF + procedural JPEG camera).

Run:
    python examples/microduck_kimi_demo.py            # scripted fallback brain
    set MOONSHOT_API_KEY=sk-...                       # then Kimi is the brain
    python examples/microduck_kimi_demo.py

Optional env: KIMI_MODEL (default kimi-k2-0711-preview; use a *-vision-preview
model to also attach camera frames), MICRODUCK_GIF (output path).

Renders examples/out/microduck_kimi_demo.gif: top-view map with the duck's
odometry trail, plus the actual camera frames the brain saw.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import Circle
from PIL import Image

from openmhs.adapters.robots.microduck import MicroduckDevice, MockMicroduckServer
from openmhs.cerebellum import (
    Cerebellum, LookAtSkill, PickUpSkill, Reflex, WalkToSkill,
)
from openmhs.core.registry import DeviceRegistry

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

OUT = Path(os.environ.get(
    "MICRODUCK_GIF",
    Path(__file__).resolve().parent / "out" / "microduck_kimi_demo.gif"))

OBJECT_XY = (1.0, 0.35)          # yellow ball, world frame (m)
OBSTACLE = (0.55, -0.25, 0.15)   # off-path red obstacle


# ---------------------------------------------------------------------------
# Perception: color-blob detection on the camera JPEG
# ---------------------------------------------------------------------------


def find_target_in_frame(jpeg: bytes, odom: Dict[str, Any],
                         hfov: float = math.radians(70.0)) -> Optional[Dict[str, float]]:
    """Detect the yellow ball in a camera frame; return bearing + world pose."""
    img = Image.open(io.BytesIO(jpeg)).convert("RGB")
    w, h = img.size
    px = img.load()
    xs = []
    for yy in range(0, h, 2):
        for xx in range(0, w, 2):
            r, g, b = px[xx, yy]
            if r > 180 and g > 160 and b < 110:
                xs.append((xx, yy))
    if len(xs) < 6:
        return None
    cx = sum(p[0] for p in xs) / len(xs)
    # blob radius in pixels -> range estimate (ball radius 0.05 m)
    r_px = max(2.0, math.sqrt(len(xs) * 4.0 / math.pi))
    focal = (w / 2.0) / math.tan(hfov / 2.0)
    rng = 0.05 * focal / r_px
    bearing = math.atan((cx - w / 2.0) / focal)  # + = left of optical axis
    yaw = odom["yaw"] + bearing
    return {
        "bearing_deg": round(math.degrees(bearing), 1),
        "range_m": round(rng, 2),
        "world_x": round(odom["x"] + rng * math.cos(yaw), 2),
        "world_y": round(odom["y"] + rng * math.sin(yaw), 2),
        "confidence": min(1.0, len(xs) / 200.0),
    }


# ---------------------------------------------------------------------------
# Tool layer between the brain and the cerebellum
# ---------------------------------------------------------------------------


class DuckTools:
    def __init__(self, duck: MicroduckDevice, cerebellum: Cerebellum,
                 recorder: "Recorder"):
        self.duck = duck
        self.cerebellum = cerebellum
        self.recorder = recorder
        self.log: List[str] = []

    async def see_scene(self) -> Dict[str, Any]:
        cam = await self.duck.read("camera")
        odom = await self.duck.read("odometry")
        hit = find_target_in_frame(cam["jpeg"], odom)
        self.recorder.note_camera(cam["jpeg"])
        result: Dict[str, Any] = {"odom": {k: round(odom[k], 2) for k in "xy"},
                                  "yaw_deg": round(math.degrees(odom["yaw"]), 1)}
        if hit:
            result["target"] = hit
            self.log.append(f"[see] 看到目标: bearing {hit['bearing_deg']}°, "
                            f"range {hit['range_m']} m → world "
                            f"({hit['world_x']}, {hit['world_y']})")
        else:
            result["target"] = None
            self.log.append("[see] 视野里没有黄色目标")
        return result

    async def look_at(self, x: float, y: float, z: float = 0.0) -> Dict[str, Any]:
        r = await self.cerebellum.run("look_at", "duck_001", x=x, y=y, z=z,
                                      timeout=10.0)
        self.log.append(f"[look] look_at({x}, {y}) → {r.status.name}")
        return {"status": r.status.name, "detail": r.detail}

    async def walk_to(self, x: float, y: float) -> Dict[str, Any]:
        self.recorder.set_goal(x, y)
        r = await self.cerebellum.run("walk_to", "duck_001", x=x, y=y,
                                      timeout=40.0)
        self.log.append(f"[walk] walk_to({x}, {y}) → {r.status.name} {r.detail}")
        return {"status": r.status.name, "detail": r.detail,
                "aborted_by": r.aborted_by}

    async def pick_up(self, x: float, y: float) -> Dict[str, Any]:
        self.recorder.set_goal(x, y)
        r = await self.cerebellum.run("pick_up", "duck_001", x=x, y=y,
                                      timeout=40.0)
        self.log.append(f"[pick] pick_up({x}, {y}) → {r.status.name} {r.detail}")
        return {"status": r.status.name, "detail": r.detail,
                "aborted_by": r.aborted_by}


KIMI_TOOLS = [
    {"type": "function", "function": {
        "name": "see_scene",
        "description": "Look through the head camera: runs yellow-ball detection "
                       "on the frame and returns the target's bearing, range and "
                       "world position (metres), or null if not visible.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "look_at",
        "description": "Gaze the head at a world-frame point.",
        "parameters": {"type": "object", "properties": {
            "x": {"type": "number"}, "y": {"type": "number"},
            "z": {"type": "number", "default": 0.0}},
            "required": ["x", "y"]}}},
    {"type": "function", "function": {
        "name": "walk_to",
        "description": "Walk to a world-frame (x, y) in metres, closed-loop on "
                       "odometry. May be aborted by safety reflexes.",
        "parameters": {"type": "object", "properties": {
            "x": {"type": "number"}, "y": {"type": "number"}},
            "required": ["x", "y"]}}},
    {"type": "function", "function": {
        "name": "pick_up",
        "description": "Walk up to a ground object at (x, y) and pick it up with "
                       "the scripted ground_pick policy. Object must be within "
                       "0.3 m for the pick itself.",
        "parameters": {"type": "object", "properties": {
            "x": {"type": "number"}, "y": {"type": "number"}},
            "required": ["x", "y"]}}},
]

SYSTEM_PROMPT = (
    "你是 microduck（一只 25 cm 开源双足鸭子机器人）的大脑。任务：找到地上的黄色小球，"
    "走过去，把它捡起来。你只能通过工具行动：see_scene 看摄像头（内置黄色目标检测，"
    "返回目标的世界坐标）、walk_to 走路、look_at 注视、pick_up 捡拾（需要离目标 "
    "0.3 m 以内）。坐标系：米，世界系，鸭子从原点出发朝 +x。安全反射（摔倒、前方 "
    "30 cm 内有障碍）会直接中止技能，被中止就先 see_scene 重新评估。"
    "一步步来：先 see_scene，再规划。完成后用一句话总结并停止调用工具。"
)


# ---------------------------------------------------------------------------
# Brains
# ---------------------------------------------------------------------------


async def run_kimi_brain(tools: DuckTools) -> bool:
    """Moonshot Kimi tool-calling loop. Returns False if no API key."""
    api_key = os.environ.get("MOONSHOT_API_KEY")
    if not api_key:
        return False
    from openai import AsyncOpenAI

    model = os.environ.get("KIMI_MODEL", "kimi-k2-0711-preview")
    client = AsyncOpenAI(api_key=api_key, base_url="https://api.moonshot.cn/v1")
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "开始任务：找到黄色小球并捡起来。"},
    ]
    dispatch = {"see_scene": tools.see_scene, "look_at": tools.look_at,
                "walk_to": tools.walk_to, "pick_up": tools.pick_up}
    print(f"[brain] Kimi ({model}) is the brain")
    for _round in range(10):
        resp = await client.chat.completions.create(
            model=model, messages=messages, tools=KIMI_TOOLS, temperature=0.3)
        msg = resp.choices[0].message
        messages.append(msg.model_dump(exclude_none=True))
        if not msg.tool_calls:
            print(f"[brain] Kimi: {msg.content}")
            return True
        for call in msg.tool_calls:
            name = call.function.name
            args = json.loads(call.function.arguments or "{}")
            print(f"[brain] Kimi → {name}({args})")
            fn = dispatch.get(name)
            result = (await fn(**args)) if fn else {"error": f"unknown tool {name}"}
            messages.append({"role": "tool", "tool_call_id": call.id,
                             "content": json.dumps(result, ensure_ascii=False)})
    print("[brain] Kimi hit the round limit")
    return True


async def run_scripted_brain(tools: DuckTools) -> None:
    """Deterministic fallback: see → look → walk close → pick."""
    print("[brain] no MOONSHOT_API_KEY — scripted fallback brain")
    scene = await tools.see_scene()
    target = scene.get("target") or {}
    tx, ty = target.get("world_x", OBJECT_XY[0]), target.get("world_y", OBJECT_XY[1])
    await tools.look_at(tx, ty, 0.0)
    scene = await tools.see_scene()  # re-localize after the gaze settles
    target = scene.get("target") or {}
    tx, ty = target.get("world_x", tx), target.get("world_y", ty)
    await tools.walk_to(tx - 0.2 * math.cos(0), ty - 0.2 * math.sin(0))
    await tools.pick_up(tx, ty)


# ---------------------------------------------------------------------------
# Recorder + GIF rendering
# ---------------------------------------------------------------------------


class Recorder:
    def __init__(self) -> None:
        self.frames: List[Dict[str, Any]] = []
        self.goal: Optional[Tuple[float, float]] = None
        self.camera_jpeg: Optional[bytes] = None
        self.running = False
        self._task: Optional[asyncio.Task] = None

    def set_goal(self, x: float, y: float) -> None:
        self.goal = (x, y)

    def note_camera(self, jpeg: bytes) -> None:
        self.camera_jpeg = jpeg

    async def start(self, duck: MicroduckDevice) -> None:
        self.running = True
        self._task = asyncio.create_task(self._poll(duck))

    async def _poll(self, duck: MicroduckDevice) -> None:
        while self.running:
            try:
                odom = await duck.read("odometry")
            except Exception:
                await asyncio.sleep(0.05)
                continue
            self.frames.append({"odom": odom, "goal": self.goal,
                                "camera": self.camera_jpeg})
            await asyncio.sleep(0.05)

    async def hold(self, seconds: float, duck: MicroduckDevice) -> None:
        end = asyncio.get_running_loop().time() + seconds
        while asyncio.get_running_loop().time() < end:
            await asyncio.sleep(0.05)

    async def stop(self) -> None:
        self.running = False
        if self._task is not None:
            await self._task


def render_gif(frames: List[Dict[str, Any]], picked: bool, brain_name: str,
               out_path: Path) -> None:
    if not frames:
        print("no frames recorded; skipping GIF")
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(10.0, 5.0), dpi=85)
    gs = fig.add_gridspec(1, 2, width_ratios=[3, 2])
    ax_map = fig.add_subplot(gs[0])
    ax_cam = fig.add_subplot(gs[1])

    def draw(i: int):
        f = frames[i]
        odom = f["odom"]
        ax_map.clear()
        ax_map.set_xlim(-0.3, 1.5)
        ax_map.set_ylim(-0.8, 0.8)
        ax_map.set_aspect("equal")
        ax_map.set_title(f"microduck × {brain_name} × camera — "
                         f"{'✅ picked!' if picked and i > len(frames) * 0.8 else 'see → walk → pick'}")
        ax_map.set_xlabel("x (m)")
        ax_map.set_ylabel("y (m)")
        # trail
        xs = [fr["odom"]["x"] for fr in frames[: i + 1]]
        ys = [fr["odom"]["y"] for fr in frames[: i + 1]]
        ax_map.plot(xs, ys, "-", color="#1f77b4", lw=1.5)
        # duck as heading arrow
        ax_map.annotate("", xy=(odom["x"] + 0.12 * math.cos(odom["yaw"]),
                                odom["y"] + 0.12 * math.sin(odom["yaw"])),
                        xytext=(odom["x"], odom["y"]),
                        arrowprops=dict(arrowstyle="-|>", color="#ff7f0e", lw=3))
        # obstacle + object
        ox, oy, orad = OBSTACLE
        ax_map.add_patch(Circle((ox, oy), orad, color="red", alpha=0.4))
        if not (picked and i > len(frames) * 0.6):
            ax_map.add_patch(Circle(OBJECT_XY, 0.05, color="#FFD84D",
                                    ec="#B89A00"))
        if f["goal"]:
            ax_map.plot(*f["goal"], marker="*", color="red", markersize=14)
        ax_map.grid(alpha=0.3)

        ax_cam.clear()
        ax_cam.axis("off")
        ax_cam.set_title("head camera (what the brain sees)")
        if f["camera"]:
            img = Image.open(io.BytesIO(f["camera"]))
            ax_cam.imshow(img)

    anim = animation.FuncAnimation(fig, draw, frames=len(frames), interval=50)
    anim.save(str(out_path), writer=animation.PillowWriter(fps=20))
    plt.close(fig)
    print(f"[render] wrote {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


async def main() -> None:
    registry = DeviceRegistry()
    server = MockMicroduckServer()
    server.set_object(*OBJECT_XY)
    server.add_obstacle(*OBSTACLE)
    duck = MicroduckDevice("duck_001", server=server)
    await duck.connect()
    print("[boot] mock duck up on port", server.port)
    print("[boot] capabilities:", ", ".join(await duck.discover()))
    await duck.write("enabled", on=True)
    await registry.register(duck)

    cerebellum = Cerebellum(registry, rate_hz=20.0)
    for cls in (WalkToSkill, LookAtSkill, PickUpSkill):
        cerebellum.register_skill(cls)
    cerebellum.add_reflex(Reflex(
        "fallen_guard", "duck_001", "safety", "fallen", ">=", 1.0,
        action="abort", description="摔倒时中止一切技能（fallen 只报告，由小脑层 gate）"))
    cerebellum.add_reflex(Reflex(
        "obstacle_guard", "duck_001", "depth", "min_distance", "<", 0.12,
        action="abort", description="前方 12 cm 内出现障碍（撞击即将发生）时急停行走"))

    recorder = Recorder()
    await recorder.start(duck)
    # grab an initial camera frame so the GIF has imagery from frame 0
    recorder.note_camera((await duck.read("camera"))["jpeg"])
    tools = DuckTools(duck, cerebellum, recorder)

    used_kimi = await run_kimi_brain(tools)
    if not used_kimi:
        await run_scripted_brain(tools)

    await recorder.hold(1.0, duck)
    await recorder.stop()

    print("\n=== brain action log ===")
    for line in tools.log:
        print(" ", line)
    print(f"\n[result] object picked: {server.object_picked}")
    print(f"[result] final odom: {await duck.read('odometry')}")
    print(f"[result] battery: {await duck.read('battery')}")
    await registry.close_all()

    render_gif(recorder.frames, server.object_picked,
               "Kimi" if used_kimi else "scripted-brain", OUT)


if __name__ == "__main__":
    asyncio.run(main())
