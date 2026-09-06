"""The Cerebellum control-loop engine.

Runs skills as closed-loop tasks at a fixed tick rate. Every tick:

1. evaluate reflexes (they can abort before the skill acts — brain not involved)
2. let the skill sense & act through the MHS device interface
3. score the outcome with the forward model; on anomaly, slow the skill down

The brain (LLM) only calls `run("grasp", ...)` and waits for the result.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Dict, List, Optional, Type

from openmhs.core import BaseDevice
from openmhs.core.registry import DeviceRegistry

from openmhs.cerebellum.dmp import Demo
from openmhs.cerebellum.forward import ForwardModel
from openmhs.cerebellum.habit import Autonomy, Habit, HabitEngine
from openmhs.cerebellum.learn import ConsolidationResult, consolidate as _consolidate
from openmhs.cerebellum.learned_skill import make_learned_skill
from openmhs.cerebellum.record import RecordingDevice, RecordingSession
from openmhs.cerebellum.reflex import Reflex, ReflexLayer
from openmhs.cerebellum.skill import Skill, SkillResult, SkillStatus, SkillTick


class Cerebellum:
    """Closed-loop motor layer between the brain (LLM) and MHS devices."""

    def __init__(self, registry: Optional[DeviceRegistry] = None, rate_hz: float = 20.0):
        self.registry = registry or DeviceRegistry()
        self.rate_hz = float(rate_hz)
        self.reflexes = ReflexLayer()
        self._skill_classes: Dict[str, Type[Skill]] = {}
        self._current: Optional[Skill] = None
        self._stop_requested = False
        # learning state
        self._demos: Dict[str, List[Demo]] = {}
        self._recording: Optional[RecordingSession] = None
        self._recording_device: Optional[str] = None
        self.habits = HabitEngine()

    # -- skill library ------------------------------------------------------

    def register_skill(self, skill_class: Type[Skill]) -> Type[Skill]:
        if not skill_class.name:
            raise ValueError("Skill class must define a non-empty 'name'")
        self._skill_classes[skill_class.name] = skill_class
        return skill_class

    def register_defaults(self) -> None:
        """Register the built-in skill set."""
        from openmhs.cerebellum.skills import GraspSkill, ReachSkill

        self.register_skill(ReachSkill)
        self.register_skill(GraspSkill)

    def list_skills(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": cls.name,
                "description": cls.description,
                "parameters": cls.params_schema,
                "required_capabilities": cls.required_capabilities,
            }
            for cls in self._skill_classes.values()
        ]

    # -- reflexes -------------------------------------------------------------

    def add_reflex(self, reflex: Reflex) -> None:
        self.reflexes.add(reflex)

    def stop_current(self) -> None:
        """Ask the running skill to abort (external stop from the brain)."""
        self._stop_requested = True

    # -- learning: record → consolidate → habit -------------------------------

    async def begin_recording(self, label: str, device_id: str,
                              observe_capability: str = "cartesian_position") -> None:
        """Start watching the brain teach a task on `device_id`.

        The device is transparently swapped for a recording proxy; the
        brain's control path (Python/CLI/MCP) needs no changes.
        """
        if self._recording is not None:
            raise RuntimeError("A recording session is already active")
        device = self.registry.get_device(device_id)
        if device is None:
            raise ValueError(f"Device '{device_id}' not found in registry")
        proxy = RecordingDevice(device)  # type: ignore[arg-type]
        self.registry._devices[device_id] = proxy  # intentional swap
        session = RecordingSession(label, device, observe_capability,
                                   rate_hz=max(self.rate_hz, 50.0))
        await session.start()
        self._recording = session
        self._recording_device = device_id

    async def end_recording(self, success: bool = True) -> Optional[Dict[str, Any]]:
        """Stop teaching; store the demo if it was successful."""
        if self._recording is None or self._recording_device is None:
            raise RuntimeError("No active recording session")
        session = self._recording
        device_id = self._recording_device
        demo = await session.stop(success=success)
        # restore the real device
        proxy = self.registry._devices.get(device_id)
        if isinstance(proxy, RecordingDevice):
            self.registry._devices[device_id] = proxy._inner
        self._recording = None
        self._recording_device = None
        if demo is None:
            return None
        self._demos.setdefault(session.label, []).append(demo)
        n = len(self._demos[session.label])
        return {
            "label": session.label,
            "samples": len(demo.positions),
            "demos_recorded": n,
        }

    def consolidate(self, label: str, device_id: str,
                    min_demos: int = 3,
                    variance_threshold: float = 25.0) -> ConsolidationResult:
        """Try to crystallize recorded demos into a learned skill + habit."""
        demos = self._demos.get(label, [])
        result = _consolidate(label, demos, min_demos, variance_threshold)
        if result.success and result.dmp is not None:
            skill_class = make_learned_skill(label, result.dmp, result.goal_envelope)
            self.register_skill(skill_class)
            self.habits.add(Habit(
                label=label,
                skill_name=skill_class.name,
                device_id=device_id,
                goal_envelope=result.goal_envelope,
                autonomy=Autonomy.SUGGEST,
            ))
        return result

    async def habit_check(self, device_id: str,
                          goal: Dict[str, float]) -> Optional[Dict[str, Any]]:
        """The unconscious pathway: handle a request without the brain.

        Returns None if no habit covers this goal; a suggestion dict on
        SUGGEST; the execution summary on AUTO.
        """
        habit = self.habits.match(device_id, goal)
        if habit is None:
            return None
        if habit.autonomy == Autonomy.SUGGEST:
            return {
                "suggestion": f"这个目标和已学会的技能 '{habit.label}' 很像",
                "skill": habit.skill_name,
                "autonomy": habit.autonomy.value,
                "goal": goal,
            }
        # AUTO: just do it
        habit.times_triggered += 1
        result = await self.run(habit.skill_name, device_id, **goal)
        return {
            "auto_executed": True,
            "skill": habit.skill_name,
            "status": result.status.name,
            "detail": result.detail,
            "duration_s": round(result.duration_s, 3),
        }

    # -- main entry -----------------------------------------------------------

    async def run(self, skill_name: str, device_id: str,
                  forward_model: Optional[ForwardModel] = None,
                  timeout: float = 60.0, **params: Any) -> SkillResult:
        """Run a skill to completion and return its result."""
        skill_class = self._skill_classes.get(skill_name)
        if skill_class is None:
            raise ValueError(
                f"Unknown skill '{skill_name}'. Available: {sorted(self._skill_classes)}"
            )
        device = self.registry.get_device(device_id)
        if device is None:
            raise ValueError(f"Device '{device_id}' not found in registry")

        skill = skill_class(device, **params)
        await skill.setup()
        skill._check_capabilities()
        skill._begin()

        self._current = skill
        self._stop_requested = False

        trace: List[SkillTick] = []
        max_error = 0.0
        corrections = 0
        aborted_by: Optional[str] = None
        reflex_reaction_s: Optional[float] = None
        dt = 1.0 / self.rate_hz
        devices: Dict[str, BaseDevice] = {device_id: device}

        start = time.time()
        try:
            while skill.status == SkillStatus.RUNNING:
                tick_start = time.time()

                if time.time() - start > timeout:
                    skill.status = SkillStatus.FAILED
                    aborted_by = "timeout"
                    break

                # 1. reflexes first — they outrank any skill output
                triggered = await self.reflexes.check(devices)
                if triggered is not None:
                    skill.status = SkillStatus.ABORTED
                    aborted_by = triggered.name
                    reflex_reaction_s = dt  # detected within one tick
                    break
                if self._stop_requested:
                    skill.status = SkillStatus.ABORTED
                    aborted_by = "external_stop"
                    break

                # 2. let the skill sense & act
                prev_obs = getattr(skill, "last_observation", None)
                prev_cmd = getattr(skill, "last_command", None)
                status = await skill.tick(dt)
                skill.status = status

                # 3. forward model: compare prediction vs reality
                error = 0.0
                if forward_model is not None and prev_obs is not None and prev_cmd is not None:
                    predicted = forward_model.predict(prev_obs, prev_cmd, dt)
                    error = forward_model.error(predicted, skill.last_observation)
                    max_error = max(max_error, error)
                    if forward_model.is_anomaly(error):
                        if skill._correction >= 1.0:
                            corrections += 1
                        skill.set_correction(0.4)  # anomaly → slow down
                    elif skill._correction < 1.0 and error < forward_model.anomaly_threshold / 3:
                        skill.set_correction(1.0)  # settled → full speed

                trace.append(
                    SkillTick(
                        t=tick_start - start,
                        observation=dict(getattr(skill, "last_observation", {}) or {}),
                        command=getattr(skill, "last_command", None),
                        prediction_error=error,
                        correction=skill._correction,
                    )
                )

                # 4. hold the tick rate
                elapsed = time.time() - tick_start
                await asyncio.sleep(max(0.0, dt - elapsed))
        finally:
            await skill.teardown()
            self._current = None

        return SkillResult(
            skill=skill_name,
            status=skill.status,
            duration_s=time.time() - start,
            ticks=len(trace),
            max_prediction_error=max_error,
            corrections_applied=corrections,
            aborted_by=aborted_by,
            reflex_reaction_s=reflex_reaction_s,
            detail=getattr(skill, "result_detail", ""),
            trace=trace,
        )
