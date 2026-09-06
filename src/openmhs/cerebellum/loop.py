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
        self._episodes: Dict[str, List[str]] = {}
        self._habits_path = "demos/habits.json"
        self._recording: Optional[RecordingSession] = None
        self._recording_device: Optional[str] = None
        self._recording_full = False
        self._episode_recorder = None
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
                              observe_capability: str = "cartesian_position",
                              full: bool = False,
                              out_dir: Optional[str] = None) -> None:
        """Start watching the brain teach a task on `device_id`.

        The device is transparently swapped for a recording proxy; the
        brain's control path (Python/CLI/MCP) needs no changes.

        With ``full=True``, an EpisodeRecorder additionally captures every
        sensory channel (odometry, depth, safety, vision + camera frames)
        and every action — an RL-style trajectory dataset without rewards.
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
        self._recording_full = False
        if full:
            from openmhs.cerebellum.episode import EpisodeRecorder
            self._episode_recorder = EpisodeRecorder(
                label, device, out_dir or "demos",
                action_log=proxy.action_log)
            await self._episode_recorder.start()
            self._recording_full = True
            self._habits_path = str(
                __import__("pathlib").Path(out_dir or "demos") / "habits.json")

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
        episode_info = None
        if getattr(self, "_recording_full", False):
            episode_info = await self._episode_recorder.stop(success=success)
            self._recording_full = False
            self._episode_recorder = None
            if episode_info is not None:
                self._episodes.setdefault(session.label, []).append(
                    episode_info["episode_dir"])
        if demo is not None:
            self._demos.setdefault(session.label, []).append(demo)
        if demo is None and episode_info is None:
            return None
        n = len(self._demos.get(session.label, []))
        result: Dict[str, Any] = {
            "label": session.label,
            "demos_recorded": n,
        }
        if demo is not None:
            result["samples"] = len(demo.positions)
        if episode_info is not None:
            result["episode"] = episode_info
        return result

    # -- habit persistence ------------------------------------------------------

    def save_habits(self, path: Optional[str] = None) -> None:
        """Persist habits so a later process (e.g. a fresh MCP server) boots
        with everything it ever learned."""
        import json
        from pathlib import Path
        p = Path(path or self._habits_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        data = [
            {
                "label": h.label,
                "skill_name": h.skill_name,
                "device_id": h.device_id,
                "goal_envelope": h.goal_envelope,
                "autonomy": h.autonomy.value,
                "times_triggered": h.times_triggered,
                "scene_precondition": h.scene_precondition,
            }
            for h in self.habits._habits.values()
        ]
        p.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                     encoding="utf-8")

    def load_habits(self, path: Optional[str] = None) -> int:
        """Load previously persisted habits; returns how many were loaded."""
        import json
        from pathlib import Path
        p = Path(path or self._habits_path)
        if not p.exists():
            return 0
        for d in json.loads(p.read_text(encoding="utf-8")):
            self.habits.add(Habit(
                label=d["label"],
                skill_name=d["skill_name"],
                device_id=d["device_id"],
                goal_envelope={k: tuple(v) for k, v in
                               d.get("goal_envelope", {}).items()},
                autonomy=Autonomy(d.get("autonomy", "suggest")),
                times_triggered=d.get("times_triggered", 0),
                scene_precondition=d.get("scene_precondition"),
            ))
        return len(self.habits._habits)

    def consolidate_episode_habit(
            self, label: str, device_id: str, skill_name: str = "fetch",
            autonomy: Autonomy = Autonomy.SUGGEST) -> Dict[str, Any]:
        """Crystallize full-sensory episodes into a scene-gated habit.

        Imitation without rewards: the episodes showed *when* the task works
        (a matching scene in the camera) and *how* (the motor primitive). We
        keep the hand-built primitive (``fetch``) and learn the trigger:
        a scene precondition distilled from what the camera saw when the
        demonstrations started.
        """
        from openmhs.cerebellum.episode import load_episode_summary
        eps = [load_episode_summary(d) for d in self._episodes.get(label, [])]
        eps = [e for e in eps if e and e["meta"].get("success", True)]
        if not eps:
            return {"success": False,
                    "message": f"'{label}' 没有可用的全模态示范（需要至少 1 次成功录制）"}
        bearings, ranges = [], []
        for e in eps:
            vision = ((e["first"] or {}).get("obs") or {}).get("vision") or {}
            target = vision.get("target")
            if target is None:
                return {"success": False,
                        "message": f"'{label}' 的示范开始时相机里看不到目标，无法学习场景前置条件"}
            bearings.append(abs(float(target.get("bearing_deg", 0.0))))
            ranges.append(float(target.get("range_m", 0.0)))
        precondition = {
            "require_target": True,
            "bearing_tol_deg": max(35.0, max(bearings) + 10.0),
            "range_max_m": max(2.0, max(ranges) + 0.5),
        }
        self.habits.add(Habit(
            label=label,
            skill_name=skill_name,
            device_id=device_id,
            goal_envelope={},
            autonomy=autonomy,
            scene_precondition=precondition,
        ))
        self.save_habits()
        return {"success": True,
                "message": (f"'{label}' 已固化为习惯：{len(eps)} 次全模态示范，"
                            f"场景前置条件 {precondition}，"
                            f"自主级别 {autonomy.value}"),
                "episodes_used": len(eps),
                "scene_precondition": precondition,
                "skill_name": skill_name}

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
        # scene-gated habits (learned from full-sensory episodes) only fire
        # when the camera currently sees a matching scene
        if habit.scene_precondition:
            device = self.registry.get_device(device_id)
            try:
                vision = await device.read("vision")  # type: ignore[union-attr]
            except Exception:
                vision = None
            if not habit.matches_scene(vision):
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
