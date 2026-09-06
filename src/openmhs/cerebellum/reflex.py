"""Reflex arcs for the cerebellum.

Reflexes are always-on monitors evaluated *every tick before* the skill's
output is applied. They bypass the brain entirely — like pulling your hand
off a hot stove before you consciously feel the heat.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional

from openmhs.core import BaseDevice

_COMPARATORS: Dict[str, Callable[[float, float], bool]] = {
    ">": operator.gt,
    ">=": operator.ge,
    "<": operator.lt,
    "<=": operator.le,
    "==": operator.eq,
    "!=": operator.ne,
}


@dataclass
class Reflex:
    """A threshold rule on a device reading.

    Example: Reflex("obstacle_guard", "arm_001", "proximity", "distance",
                     "<", 50.0, action="abort")
    → abort the running skill when the obstacle distance drops below 50 mm.
    """

    name: str
    device_id: str
    capability: str
    key: str  # key inside the read result dict
    comparator: str
    threshold: float
    action: str = "abort"  # "abort" the running skill, or "estop" everything
    description: str = ""

    def is_triggered(self, reading: Dict[str, Any]) -> bool:
        if self.key not in reading:
            return False
        try:
            value = float(reading[self.key])
        except (TypeError, ValueError):
            return False
        cmp_fn = _COMPARATORS.get(self.comparator)
        if cmp_fn is None:
            raise ValueError(f"Unknown comparator: {self.comparator}")
        return cmp_fn(value, self.threshold)


class ReflexLayer:
    """Evaluates all reflexes against the latest sensor readings."""

    def __init__(self) -> None:
        self._reflexes: list[Reflex] = []

    def add(self, reflex: Reflex) -> None:
        self._reflexes.append(reflex)

    def clear(self) -> None:
        self._reflexes.clear()

    @property
    def reflexes(self) -> list[Reflex]:
        return list(self._reflexes)

    async def check(self, devices: Dict[str, BaseDevice],
                    cache: Optional[Dict[str, Dict[str, Any]]] = None) -> Optional[Reflex]:
        """Return the first triggered reflex, or None.

        `cache` maps reflex name → fresh reading, so callers that already
        read sensors this tick can avoid duplicate I/O.
        """
        for reflex in self._reflexes:
            reading: Optional[Dict[str, Any]] = None
            if cache is not None and reflex.name in cache:
                reading = cache[reflex.name]
            else:
                device = devices.get(reflex.device_id)
                if device is None:
                    continue
                try:
                    reading = await device.read(reflex.capability)
                except Exception:
                    continue  # unreadable sensor must not crash the loop
            if reading is not None and reflex.is_triggered(reading):
                return reflex
        return None
