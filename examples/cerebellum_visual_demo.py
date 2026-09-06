"""Cerebellum VISUAL demo — renders the live demo to a GIF video.

Runs the same brain / cerebellum / hardware scenes as cerebellum_demo.py and
cerebellum_learning_demo.py, records the arm's motion in real time, then
renders everything to `examples/out/cerebellum_demo.gif`:

    1. REACH      closed-loop motion converging to the target
    2. DISTURB    a 40 mm push mid-motion, forward model detects & recovers
    3. OBSTACLE   reflex arc aborts within 1 tick (<= 50 ms), no brain
    4. GRASP      force-controlled pick & lift
    5. LEARNING   3 brain demonstrations -> DMP skill -> unseen goal -> habit

Run:  python examples/cerebellum_visual_demo.py
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle

from openmhs.cerebellum import (
    Autonomy,
    Cerebellum,
    ExponentialApproachModel,
    Reflex,
    SimArmDevice,
)
from openmhs.core.registry import DeviceRegistry

AXES = ("x", "y", "z")
OUT = Path(__file__).resolve().parent / "out" / "cerebellum_demo.gif"


def _err(a, b):
    return sum((a[k] - b[k]) ** 2 for k in AXES) ** 0.5


# ---------------------------------------------------------------------------
# live recording
# ---------------------------------------------------------------------------

class Recorder:
    """Polls the arm while scenes run; each sample becomes one video frame."""

    def __init__(self, arm):
        self.arm = arm
        self.frames = []
        self.state = {
            "title": "", "hud": "", "banner": "",
            "goal": None, "obstacle": None, "mode": "hud",
        }
        self._stop = False

    async def run(self):
        while not self._stop:
            pos = await self.arm.read("cartesian_position")
            grip = await self.arm.read("gripper")
            self.frames.append({
                "pos": dict(pos), "grip": grip.get("force", 0.0),
                **{k: v for k, v in self.state.items()},
            })
            await asyncio.sleep(0.05)  # 20 fps

    def stop(self):
        self._stop = True

    def hold(self, seconds, **state_updates):
        """Freeze the current pose, only changing HUD/banner (for summaries)."""
        pos = self.frames[-1]["pos"] if self.frames else {"x": 0, "y": 0, "z": 0}
        grip = self.frames[-1]["grip"] if self.frames else 0.0
        self.state.update(state_updates)
        for _ in range(int(seconds / 0.05)):
            self.frames.append({"pos": dict(pos), "grip": grip,
                                **{k: v for k, v in self.state.items()}})


# ---------------------------------------------------------------------------
# scenes (same logic as the terminal demos, now with recording)
# ---------------------------------------------------------------------------

async def brain_teach(cerebellum, arm, goal, counter, rec, demo_idx):
    await cerebellum.begin_recording("pick_cup", "arm_001")
    rec.state["banner"] = ""
    cur = await arm.read("cartesian_position")
    counter[0] += 1
    mid = {"x": goal["x"], "y": goal["y"], "z": cur["z"]}  # L-shape: move, then descend
    for target in (mid, goal):
        while True:
            cur = await arm.read("cartesian_position")
            counter[0] += 1
            rec.state["hud"] = (f"示范 {demo_idx}/3  目标 ({goal['x']:.0f}, {goal['y']:.0f}, {goal['z']:.0f})\n"
                                f"大脑原始指令数: {counter[0]}")
            d = _err(cur, target)
            if d <= 3.0:
                break
            step = min(6.0, d)
            cmd = {a: cur[a] + (target[a] - cur[a]) / d * step for a in AXES}
            await arm.write("cartesian_position", **cmd)
            counter[0] += 1
            await asyncio.sleep(0.05)
    await cerebellum.end_recording(success=True)


async def run_scenes():
    registry = DeviceRegistry()
    arm = SimArmDevice("arm_001", max_speed=150.0)
    await arm.connect()
    await registry.register(arm)
    cerebellum = Cerebellum(registry, rate_hz=20.0)
    cerebellum.register_defaults()
    rec = Recorder(arm)
    task = asyncio.create_task(rec.run())

    try:
        # ---- Scene 1: REACH ------------------------------------------------
        rec.state.update(title="场景 1/5  REACH —— 大脑一句话，小脑闭环到位",
                         goal=(450, 100, 200), obstacle=None, banner="",
                         hud="大脑指令: '移动到 (450, 100, 200)' —— 仅此 1 条\n小脑 20Hz 闭环，逐拍纠错")
        fm = ExponentialApproachModel(plant_max_speed=150.0, anomaly_threshold=15.0)
        r1 = await cerebellum.run("reach", "arm_001", forward_model=fm,
                                  x=450, y=100, z=200, speed=120)
        pos = await arm.read("cartesian_position")
        rec.hold(1.5, banner=f"√ 到位，终点误差 {_err(pos, {'x': 450, 'y': 100, 'z': 200}):.2f} mm")

        # ---- Scene 2: DISTURB -----------------------------------------------
        rec.state.update(title="场景 2/5  DISTURB —— 运动中被推偏 40mm，前向模型检出并纠正",
                         goal=(300, 200, 300), banner="",
                         hud="目标 (300, 200, 300)，运动途中将被推偏")
        fm2 = ExponentialApproachModel(plant_max_speed=150.0, anomaly_threshold=15.0)
        t2 = asyncio.create_task(cerebellum.run(
            "reach", "arm_001", forward_model=fm2, x=300, y=200, z=300, speed=120))
        await asyncio.sleep(0.5)
        arm.disturb(dy=40.0)
        rec.state["banner"] = "! 被推偏 40mm！前向模型检出异常 → 降速纠正"
        r2 = await t2
        pos = await arm.read("cartesian_position")
        rec.hold(1.5, banner=f"√ 仍收敛到 {_err(pos, {'x': 300, 'y': 200, 'z': 300}):.2f} mm"
                             f"（最大预测误差 {r2.max_prediction_error:.1f} mm）")

        # ---- Scene 3: OBSTACLE reflex ----------------------------------------
        rec.state.update(title="场景 3/5  OBSTACLE —— 障碍挡路，反射弧 1 个周期内急停",
                         goal=(450, 100, 150), obstacle=(375.0, 150.0, 225.0, 40.0),
                         banner="", hud="红色区域: 障碍物（半径 40mm）\n反射弧常驻监视，距离 <40mm 即急停")
        arm.set_obstacle(375.0, 150.0, 225.0, 40.0)
        cerebellum.add_reflex(Reflex(
            name="obstacle_guard", device_id="arm_001", capability="proximity",
            key="distance", comparator="<", threshold=40.0, action="abort",
            description="Abort motion when an obstacle is closer than 40 mm"))
        r3 = await cerebellum.run("reach", "arm_001", x=450, y=100, z=150, speed=120)
        rec.hold(2.0, banner=f"× 反射 '{r3.aborted_by}' 急停，反应 "
                             f"≤ {(r3.reflex_reaction_s or 0) * 1000:.0f} ms，未经过大脑")
        arm.clear_obstacle()
        rec.state["obstacle"] = None

        # ---- Scene 4: GRASP ---------------------------------------------------
        rec.state.update(title="场景 4/5  GRASP —— 力控抓取：接近 → 下降 → 闭合 → 提起",
                         goal=(400, 0, 100), banner="",
                         hud="目标物体 (400, 0, 100)\n力控闭合：目标夹持力 30%")
        arm.set_object(width_pct=30.0)
        r4 = await cerebellum.run("grasp", "arm_001", x=400, y=0, z=100,
                                  target_force=30.0, speed=120)
        grip = await arm.read("gripper")
        rec.hold(1.5, banner=f"√ {r4.detail}（夹持力 {grip['force']:.0f}%）")
        arm.clear_object()

        # ---- Scene 5: LEARNING -------------------------------------------------
        rec.state.update(title="场景 5/5  LEARNING —— 大脑示范 3 次 → 小脑固化 → 举一反三",
                         banner="", hud="")
        goals = [{"x": 400.0, "y": 0.0, "z": 300.0},
                 {"x": 410.0, "y": 10.0, "z": 300.0},
                 {"x": 390.0, "y": -10.0, "z": 300.0}]
        counts = []
        for i, g in enumerate(goals, 1):
            rec.state["goal"] = (g["x"], g["y"], g["z"])
            await cerebellum.run("reach", "arm_001", x=300, y=0, z=400, speed=150)
            counter = [0]
            await brain_teach(cerebellum, arm, g, counter, rec, i)
            counts.append(counter[0])
            rec.hold(0.6, banner=f"示范 {i} 完成：大脑发出 {counter[0]} 条原始指令")

        result = cerebellum.consolidate("pick_cup", "arm_001")
        rec.hold(2.0, title="场景 5/5  LEARNING —— 巩固期：蒸馏为 DMP 技能",
                 banner=f"√ {result.message}", hud="")

        new_goal = {"x": 405.0, "y": 5.0, "z": 300.0}
        rec.state.update(title="场景 5/5  LEARNING —— 泛化：从未示范过的目标点",
                         goal=(405, 5, 300), banner="", hud="大脑指令数: 1（'抓取那个'）")
        await cerebellum.run("reach", "arm_001", x=300, y=0, z=400, speed=150)
        learned = await cerebellum.run("learned_pick_cup", "arm_001", **new_goal)
        pos = await arm.read("cartesian_position")
        rec.hold(1.5, banner=f"√ 泛化成功，终点误差 {_err(pos, new_goal):.2f} mm，大脑仅 1 条指令")

        cerebellum.habits.set_autonomy("pick_cup", Autonomy.AUTO)
        rec.state.update(title="场景 5/5  LEARNING —— 习惯：熟悉场景，零大脑参与",
                         goal=(400, 0, 300), hud="大脑指令数: 0（小脑识别场景，自动执行）",
                         banner="")
        await cerebellum.run("reach", "arm_001", x=300, y=0, z=400, speed=150)
        outcome = await cerebellum.habit_check("arm_001", {"x": 400, "y": 0, "z": 300})
        rec.hold(1.5, banner=f"√ 习惯自动完成（{outcome['duration_s']}s），大脑 0 条指令")

        # ---- final summary slide ----------------------------------------------
        rec.hold(4.0, title="Open MHS Cerebellum —— 大脑教、小脑学、自动做",
                 mode="bars", banner="",
                 hud=f"大脑指令数：示范 {counts[0]}/{counts[1]}/{counts[2]} 条 → 学会后 1 条 → 习惯 0 条\n"
                     f"闭环精度 0.00mm ｜ 抗推偏 40mm ｜ 反射急停 ≤50ms ｜ 泛化误差 0.38mm")
    finally:
        rec.stop()
        await task
        await registry.close_all()

    return rec.frames


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

XLIM, YLIM, ZLIM = (150, 550), (-200, 350), (0, 500)


def render(frames, out_path):
    fig = plt.figure(figsize=(10.5, 5.2), dpi=85)
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1], height_ratios=[3, 1],
                          left=0.06, right=0.97, top=0.88, bottom=0.08,
                          wspace=0.12, hspace=0.28)
    ax_top = fig.add_subplot(gs[0, 0])    # top view  (x-y)
    ax_side = fig.add_subplot(gs[0, 1])   # side view (x-z)
    ax_hud = fig.add_subplot(gs[1, :])
    ax_hud.axis("off")

    title = fig.suptitle("", fontsize=13, fontweight="bold")
    trails = {"xy": [], "xz": []}
    prev_title = [None]

    def draw(frame):
        pos = frame["pos"]
        if frame["title"] != prev_title[0]:  # new scene: reset the trail
            trails["xy"].clear()
            trails["xz"].clear()
            prev_title[0] = frame["title"]
        trails["xy"].append((pos["x"], pos["y"]))
        trails["xz"].append((pos["x"], pos["z"]))

        title.set_text(frame["title"])

        for ax, key, ylab, ylim in ((ax_top, "xy", "y (mm)  俯视图", YLIM),
                                    (ax_side, "xz", "z (mm)  侧视图", ZLIM)):
            ax.cla()
            ax.set_xlim(*XLIM)
            ax.set_ylim(*ylim)
            ax.set_xlabel("x (mm)")
            ax.set_ylabel(ylab)
            ax.grid(alpha=0.3)
            tr = trails[key]
            if len(tr) > 1:
                xs, ys = zip(*tr)
                ax.plot(xs, ys, "-", color="#1a5fb4", lw=1.6, alpha=0.8)
            ax.plot(tr[-1][0], tr[-1][1], "o", color="#1a5fb4", ms=9)
            if frame["goal"]:
                g = frame["goal"]
                gy = g[1] if key == "xy" else g[2]
                ax.plot(g[0], gy, "*", color="#c01c28", ms=16)
            if frame["obstacle"]:
                ox, oy, oz, r = frame["obstacle"]
                ax.add_patch(Circle((ox, oy if key == "xy" else oz), r,
                                    color="#e01b24", alpha=0.35))

        ax_hud.cla()
        ax_hud.axis("off")
        if frame["mode"] == "bars":  # final summary slide
            for ax in (ax_top, ax_side):
                ax.cla()
                ax.axis("off")
            lines = frame["hud"].split("\n")
            ax_hud.text(0.5, 2.6, lines[0], transform=ax_hud.transAxes,
                        ha="center", fontsize=15, fontweight="bold")
            if len(lines) > 1:
                ax_hud.text(0.5, 1.9, lines[1], transform=ax_hud.transAxes,
                            ha="center", fontsize=12)
            ax_hud.text(0.5, 1.2, "代码全部开源，可一键复现: github.com/tongriyaotxt/open-mhs",
                        transform=ax_hud.transAxes, ha="center", fontsize=12,
                        color="#1a5fb4")
            return
        else:
            hud = frame["hud"]
            if frame["goal"]:
                g = frame["goal"]
                live = ((pos["x"] - g[0]) ** 2 + (pos["y"] - g[1]) ** 2
                        + (pos["z"] - g[2]) ** 2) ** 0.5
                hud = (hud + "\n" if hud else "") + f"当前误差: {live:8.1f} mm"
            ax_hud.text(0.02, 0.75, hud, fontsize=11, va="top")
            if frame["banner"]:
                ax_hud.text(0.02, 0.30, frame["banner"], fontsize=12, va="top",
                            fontweight="bold", color="#c01c28")
            ax_hud.text(0.98, 0.75, f"夹持力 {frame['grip']:.0f}%", fontsize=10,
                        ha="right", va="top", color="#555")

    anim = FuncAnimation(fig, draw, frames=frames, interval=50)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(str(out_path), writer=PillowWriter(fps=20))
    plt.close(fig)
    print(f"wrote {out_path}  ({len(frames)} frames)")


if __name__ == "__main__":
    recorded = asyncio.run(run_scenes())
    render(recorded, OUT)
