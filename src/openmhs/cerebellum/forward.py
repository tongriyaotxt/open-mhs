"""Forward models for the cerebellum.

The biological cerebellum predicts the sensory consequences of motor
commands and uses the *prediction error* to correct movement online.
This module provides that function with small, fast, local models —
one per skill — instead of a single large learned world model.

Why local forward models instead of a big world model:
- a world model must predict *everything*; we only predict what the
  current skill cares about (e.g. end-effector position)
- tiny models run at control-loop rates and are trivially inspectable
- prediction error is a first-class signal: it drives speed correction
  and can abort skills before damage happens
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Protocol, runtime_checkable


@runtime_checkable
class ForwardModel(Protocol):
    """Predicts the next observation given the command that was sent."""

    def predict(self, observation: Dict[str, Any], command: Optional[Dict[str, Any]],
                dt: float) -> Dict[str, Any]:
        """Predict the observation after applying `command` for `dt` seconds."""
        ...

    def error(self, predicted: Dict[str, Any], actual: Dict[str, Any]) -> float:
        """Scalar prediction error between predicted and actual observation."""
        ...


def _dist3(a: Dict[str, float], b: Dict[str, float]) -> float:
    return math.sqrt(
        (a.get("x", 0.0) - b.get("x", 0.0)) ** 2
        + (a.get("y", 0.0) - b.get("y", 0.0)) ** 2
        + (a.get("z", 0.0) - b.get("z", 0.0)) ** 2
    )


class ExponentialApproachModel:
    """First-order velocity-limited approach model for point-to-point motion.

    Given the current position, a commanded step direction and a speed cap
    (mm/s), predicts where the end-effector will be after `dt` seconds,
    assuming the plant moves toward the command at up to `plant_max_speed`.
    """

    def __init__(self, plant_max_speed: float, anomaly_threshold: float = 15.0):
        self.plant_max_speed = float(plant_max_speed)
        self.anomaly_threshold = float(anomaly_threshold)
        self.errors: List[float] = []

    def predict(self, observation: Dict[str, Any], command: Optional[Dict[str, Any]],
                dt: float) -> Dict[str, Any]:
        pos = dict(observation)
        if not command:
            return pos
        step = min(_dist3(command, pos), self.plant_max_speed * dt)
        d = _dist3(command, pos)
        if d < 1e-9:
            return pos
        ratio = step / d
        return {
            "x": pos.get("x", 0.0) + (command["x"] - pos.get("x", 0.0)) * ratio,
            "y": pos.get("y", 0.0) + (command["y"] - pos.get("y", 0.0)) * ratio,
            "z": pos.get("z", 0.0) + (command["z"] - pos.get("z", 0.0)) * ratio,
        }

    def error(self, predicted: Dict[str, Any], actual: Dict[str, Any]) -> float:
        e = _dist3(predicted, actual)
        self.errors.append(e)
        return e

    # -- statistics -------------------------------------------------------

    @property
    def max_error(self) -> float:
        return max(self.errors) if self.errors else 0.0

    @property
    def mean_error(self) -> float:
        return sum(self.errors) / len(self.errors) if self.errors else 0.0

    def is_anomaly(self, error: float) -> bool:
        return error > self.anomaly_threshold
