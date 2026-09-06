"""Cerebellum learning demo — watch the cerebellum LEARN from the brain.

The story of motor learning, running live:

1. TEACHING   — the brain (LLM) clumsily hand-controls the arm through raw
                writes. Every trajectory is recorded transparently.
2. CONSOLIDATION — after enough consistent demos, the cerebellum distills
                them into a DMP-based skill ("学会"). Inconsistent practice
                is rejected: 不熟不固化.
3. GENERALIZATION — the learned skill reaches a goal it was NEVER taught.
4. HABIT      — a familiar request arrives; the cerebellum handles it with
                zero brain involvement (autonomy: suggest -> auto).

Run:  python examples/cerebellum_learning_demo.py
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from openmhs.cerebellum import Autonomy, Cerebellum, SimArmDevice
from openmhs.core.registry import DeviceRegistry

AXES = ("x", "y", "z")


def _err(a, b):
    return sum((a[k] - b[k]) ** 2 for k in AXES) ** 0.5


async def brain_teach(registry, cerebellum, goal, counter):
    """The brain hand-controls the arm: raw reads + writes, no skills."""
    await cerebellum.begin_recording("pick_cup", "arm_001")
    device = registry.get_device("arm_001")
    cur = await device.read("cartesian_position")
    counter[0] += 1
    mid = {"x": goal["x"], "y": goal["y"], "z": cur["z"]}  # L 形：先平移再下降
    for target in (mid, goal):
        while True:
            cur = await device.read("cartesian_position")
            counter[0] += 1
            d = _err(cur, target)
            if d <= 3.0:
                break
            step = min(6.0, d)
            cmd = {a: cur[a] + (target[a] - cur[a]) / d * step for a in AXES}
            await device.write("cartesian_position", **cmd)
            counter[0] += 1
            await asyncio.sleep(0.05)
    await cerebellum.end_recording(success=True)


async def main() -> None:
    registry = DeviceRegistry()
    arm = SimArmDevice("arm_001", max_speed=150.0)
    await arm.connect()
    await registry.register(arm)
    cerebellum = Cerebellum(registry, rate_hz=20.0)
    cerebellum.register_defaults()
    counter = [0]

    print("=" * 66)
    print("Cerebellum Learning Demo - 大脑手把手教，小脑学会后自动完成")
    print("=" * 66)

    # --- 1. teaching -----------------------------------------------------------
    print("\n[1] TEACHING: brain hand-controls the arm (raw writes, no skills)")
    goals = [
        {"x": 400.0, "y": 0.0, "z": 300.0},
        {"x": 410.0, "y": 10.0, "z": 300.0},
        {"x": 390.0, "y": -10.0, "z": 300.0},
    ]
    for i, g in enumerate(goals, 1):
        await cerebellum.run("reach", "arm_001", x=300, y=0, z=400, speed=150)
        counter[0] = 0
        await brain_teach(registry, cerebellum, g, counter)
        print(f"    demo {i}: goal={g['x']:.0f},{g['y']:.0f},{g['z']:.0f} "
              f"- brain issued {counter[0]} raw commands")

    # --- 2. consolidation -------------------------------------------------------
    print("\n[2] CONSOLIDATION: distill demos into a skill")
    result = cerebellum.consolidate("pick_cup", "arm_001")
    print(f"    -> {result.message}")
    assert result.success

    # --- 3. generalization -------------------------------------------------------
    print("\n[3] GENERALIZATION: a goal the brain NEVER demonstrated")
    new_goal = {"x": 405.0, "y": 5.0, "z": 300.0}
    await cerebellum.run("reach", "arm_001", x=300, y=0, z=400, speed=150)
    learned = await cerebellum.run("learned_pick_cup", "arm_001", **new_goal)
    pos = await arm.read("cartesian_position")
    print(f"    -> {learned.status.name}, final error "
          f"{_err(pos, new_goal):.2f} mm, brain commands this time: 1")

    # --- 4. habit ------------------------------------------------------------------
    print("\n[4] HABIT: same kind of request, zero brain involvement")
    await cerebellum.run("reach", "arm_001", x=300, y=0, z=400, speed=150)
    print("    autonomy=SUGGEST:")
    suggestion = await cerebellum.habit_check("arm_001", {"x": 400, "y": 0, "z": 300})
    print(f"    -> cerebellum proposes: {suggestion['suggestion']}")
    cerebellum.habits.set_autonomy("pick_cup", Autonomy.AUTO)
    print("    autonomy=AUTO:")
    outcome = await cerebellum.habit_check("arm_001", {"x": 400, "y": 0, "z": 300})
    print(f"    -> cerebellum just did it: {outcome['status']} "
          f"in {outcome['duration_s']}s, brain commands: 0")

    # --- summary ---------------------------------------------------------------------
    print("\n" + "=" * 66)
    print("SUMMARY - the learning curve:")
    print("  - teaching:   3 demos x ~70 raw brain commands each")
    print("  - learned:    1 command ('do the thing')")
    print("  - habitual:   0 commands (cerebellum recognized the scene)")
    print("  - the skill is a DMP: converges to goals it never saw,")
    print("    and reflexes can still abort it at any tick")
    print("=" * 66)

    await registry.close_all()


if __name__ == "__main__":
    asyncio.run(main())
