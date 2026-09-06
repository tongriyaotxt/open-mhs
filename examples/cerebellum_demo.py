"""Cerebellum demo — brain / cerebellum / hardware in action.

Four scenes, one story:

1. REACH      — closed-loop motion converges to the target
2. DISTURB    — someone pushes the arm mid-motion; the forward model
                detects the prediction error spike and the cerebellum
                slows down, corrects, and still converges
3. OBSTACLE   — an obstacle appears on the path; a reflex arc aborts the
                skill within one tick, without involving the brain
4. GRASP      — approach → descend → force-controlled close → lift

Run:  python examples/cerebellum_demo.py
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from openmhs.cerebellum import Cerebellum, ExponentialApproachModel, Reflex, SimArmDevice
from openmhs.core.registry import DeviceRegistry


async def main() -> None:
    registry = DeviceRegistry()
    arm = SimArmDevice("arm_001", max_speed=150.0)
    await arm.connect()
    await registry.register(arm)

    cerebellum = Cerebellum(registry, rate_hz=20.0)
    cerebellum.register_defaults()
    fm = ExponentialApproachModel(plant_max_speed=150.0, anomaly_threshold=15.0)

    print("=" * 64)
    print("Open MHS Cerebellum Demo — 大脑下令，小脑执行，反射兜底")
    print("=" * 64)

    # --- Scene 1: clean reach ------------------------------------------------
    print("\n[1] REACH: brain says 'go to (450, 100, 200)'")
    r1 = await cerebellum.run("reach", "arm_001", forward_model=fm,
                              x=450, y=100, z=200, speed=120)
    pos = await arm.read("cartesian_position")
    err = ((pos["x"] - 450) ** 2 + (pos["y"] - 100) ** 2 + (pos["z"] - 200) ** 2) ** 0.5
    print(f"    → {r1.status.name}, {r1.ticks} ticks in {r1.duration_s:.2f}s, "
          f"final error {err:.2f} mm, max prediction error "
          f"{r1.max_prediction_error:.2f} mm")

    # --- Scene 2: disturbance mid-motion --------------------------------------
    print("\n[2] DISTURB: the arm gets pushed 40 mm off course mid-motion")
    fm2 = ExponentialApproachModel(plant_max_speed=150.0, anomaly_threshold=15.0)
    task = asyncio.create_task(
        cerebellum.run("reach", "arm_001", forward_model=fm2,
                       x=300, y=200, z=300, speed=120)
    )
    await asyncio.sleep(0.5)
    arm.disturb(dy=40.0)  # the push
    print("    → pushed! cerebellum keeps controlling...")
    r2 = await task
    pos = await arm.read("cartesian_position")
    err2 = ((pos["x"] - 300) ** 2 + (pos["y"] - 200) ** 2 + (pos["z"] - 300) ** 2) ** 0.5
    print(f"    → {r2.status.name}, final error {err2:.2f} mm, "
          f"max prediction error {r2.max_prediction_error:.2f} mm, "
          f"corrections applied: {r2.corrections_applied}")

    # --- Scene 3: obstacle reflex ----------------------------------------------
    print("\n[3] OBSTACLE: an obstacle sits on the path; reflex must fire")
    arm.set_obstacle(375.0, 150.0, 225.0, 40.0)
    cerebellum.add_reflex(Reflex(
        name="obstacle_guard",
        device_id="arm_001",
        capability="proximity",
        key="distance",
        comparator="<",
        threshold=40.0,
        action="abort",
        description="Abort motion when an obstacle is closer than 40 mm",
    ))
    r3 = await cerebellum.run("reach", "arm_001",
                              x=450, y=100, z=150, speed=120)
    reaction_ms = (r3.reflex_reaction_s or 0) * 1000
    print(f"    → {r3.status.name} by reflex '{r3.aborted_by}', "
          f"reaction ≤ {reaction_ms:.0f} ms (1 tick), brain not involved")
    arm.clear_obstacle()

    # --- Scene 4: grasp ----------------------------------------------------------
    print("\n[4] GRASP: pick the object at (400, 0, 100) with force feedback")
    arm.set_object(width_pct=30.0)
    r4 = await cerebellum.run("grasp", "arm_001", x=400, y=0, z=100,
                              target_force=30.0, speed=120)
    grip = await arm.read("gripper")
    print(f"    → {r4.status.name} in {r4.duration_s:.2f}s, "
          f"grip force {grip['force']:.0f}% — {r4.detail}")

    # --- Summary -----------------------------------------------------------------
    print("\n" + "=" * 64)
    print("SUMMARY — what the cerebellum bought us:")
    print(f"  - accuracy:        final error {err:.2f} mm (closed-loop)")
    print(f"  - robustness:      40 mm push absorbed, still converged "
          f"({r2.corrections_applied} corrections)")
    print(f"  - safety latency:  reflex abort <= {reaction_ms:.0f} ms, "
          f"no LLM round-trip")
    print(f"  - brain workload:  4 high-level calls instead of "
          f"{r1.ticks + r2.ticks + r3.ticks + r4.ticks} raw commands")
    print("=" * 64)

    await registry.close_all()


if __name__ == "__main__":
    asyncio.run(main())
