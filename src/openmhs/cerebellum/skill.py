"""Skill (motor primitive) abstraction for the cerebellum layer.

A Skill is a parameterized, closed-loop motor primitive: it reads sensors
through the standard MHS device interface, computes corrections every tick,
and writes commands back. The LLM "brain" only picks which skill to run and
with what parameters — it never micro-manages joints.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Dict, List, Optional

from openmhs.core import BaseDevice


class SkillStatus(Enum):
    """Lifecycle states of a skill execution."""

    IDLE = auto()
    RUNNING = auto()
    SUCCEEDED = auto()
    FAILED = auto()
    ABORTED = auto()  # killed by a reflex or an external stop


@dataclass
class SkillTick:
    """One control-loop iteration, recorded for traces/debugging."""

    t: float
    observation: Dict[str, Any]
    command: Optional[Dict[str, Any]] = None
    prediction_error: float = 0.0
    correction: float = 1.0


@dataclass
class SkillResult:
    """Outcome of a finished skill execution."""

    skill: str
    status: SkillStatus
    duration_s: float
    ticks: int
    max_prediction_error: float = 0.0
    corrections_applied: int = 0
    aborted_by: Optional[str] = None  # reflex name, if aborted
    reflex_reaction_s: Optional[float] = None
    detail: str = ""
    trace: List[SkillTick] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status == SkillStatus.SUCCEEDED


class Skill:
    """Base class for motor primitives.

    Subclasses implement `setup` and `tick`. Everything goes through the
    standard MHS device read/write interface, so a skill works on any
    hardware exposing the required capabilities.

    Attributes:
        name: Skill name used by the library/MCP.
        description: Human/agent-readable description.
        params_schema: JSON-schema-ish parameter description for agents.
        required_capabilities: Device capabilities the skill needs.
    """

    name: str = ""
    description: str = ""
    params_schema: Dict[str, Any] = {}
    required_capabilities: List[str] = []

    def __init__(self, device: BaseDevice, **params: Any):
        self.device = device
        self.params = params
        self.status = SkillStatus.IDLE
        self._correction = 1.0  # speed scale applied on prediction anomaly
        self._start_time = 0.0

    async def setup(self) -> None:
        """Called once before the first tick. Validate params/caps here."""

    async def tick(self, dt: float) -> SkillStatus:
        """Advance the skill by one control step. Must return status."""
        raise NotImplementedError

    async def teardown(self) -> None:
        """Called once after the skill leaves RUNNING (any end state)."""

    def progress(self) -> float:
        """0.0 - 1.0, best effort."""
        return 0.0

    def set_correction(self, scale: float) -> None:
        """Cerebellum calls this when the forward model detects an anomaly.

        scale < 1.0 means "slow down and be careful"; 1.0 restores full speed.
        """
        self._correction = max(0.0, min(1.0, scale))

    # -- helpers for subclasses -------------------------------------------

    def _begin(self) -> None:
        self.status = SkillStatus.RUNNING
        self._start_time = time.time()

    def _check_capabilities(self) -> None:
        available = {c.name for c in self.device.metadata.capabilities}
        missing = [c for c in self.required_capabilities if c not in available]
        if missing:
            raise ValueError(
                f"Skill '{self.name}' requires capabilities {missing} "
                f"but device '{self.device.metadata.device_id}' has {sorted(available)}"
            )
