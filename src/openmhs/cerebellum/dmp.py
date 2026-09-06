"""Dynamic Movement Primitives (DMP) — how the cerebellum internalizes a demo.

A DMP stores a demonstrated trajectory as a spring-damper system plus a
learned forcing term. Unlike raw trajectory replay, a DMP:

- always converges to the goal (the spring term dominates as s -> 0)
- generalizes to new start/goal positions (forcing term scales with g - p0)
- can be time-scaled (tau) without changing the shape

This is the classic Learning-from-Demonstration model — a good fit for
"cerebellar" skill memory: small, local, and shaped by repetition.

Pure stdlib: per-basis locally-weighted regression has a closed form,
so no numpy / linear solver is needed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

# Canonical system + transformation system constants (Schaal form)
ALPHA_S = 3.0          # canonical phase decay: s runs 1 -> e^-3 over tau
ALPHA_Z = 25.0         # transformation damping gain
BETA_Z = ALPHA_Z / 4.0  # critically damped
N_BASIS = 20           # gaussian basis functions per dimension
S_END = 0.01           # phase value considered "finished"
_EPS = 1e-6

AXES = ("x", "y", "z")


@dataclass
class Demo:
    """A recorded demonstration: positions over time."""

    label: str
    dt: float                      # sample interval (s)
    positions: List[Dict[str, float]]  # [{"x":..,"y":..,"z":..}, ...]
    goal: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.goal and self.positions:
            self.goal = dict(self.positions[-1])


def _gauss(s: float, c: float, h: float) -> float:
    return math.exp(-h * (s - c) ** 2)


class _DmpAxis:
    """One dimension of a DMP."""

    def __init__(self, weights: List[float], centers: List[float],
                 widths: List[float], p0: float, g: float):
        self.weights = weights
        self.centers = centers
        self.widths = widths
        self.p0 = p0
        self.g = g

    def forcing(self, s: float) -> float:
        num = 0.0
        den = 0.0
        for w, c, h in zip(self.weights, self.centers, self.widths):
            psi = _gauss(s, c, h)
            num += w * psi
            den += psi
        if den < _EPS:
            return 0.0
        return num / den * s

    @property
    def scale(self) -> float:
        d = self.g - self.p0
        return d if abs(d) > _EPS else 1.0


class DMP:
    """A multi-dimensional (xyz) discrete DMP learned from a demo."""

    def __init__(self, axes: Dict[str, _DmpAxis], tau: float, label: str = ""):
        self.axes = axes
        self.tau = tau
        self.label = label
        self.train_goal = {a: axes[a].g for a in axes}
        self.train_start = {a: axes[a].p0 for a in axes}

    # -- learning -----------------------------------------------------------

    @classmethod
    def fit(cls, demo: Demo, label: str = "") -> "DMP":
        """Fit a DMP to a single (canonicalized) demonstration."""
        pts = demo.positions
        n = len(pts)
        if n < 5:
            raise ValueError("demo too short to fit a DMP")
        dt = demo.dt
        tau = dt * (n - 1)

        centers = [math.exp(-ALPHA_S * i / (N_BASIS - 1)) for i in range(N_BASIS)]
        # widths set so adjacent bases overlap ~50%
        widths = []
        for i, c in enumerate(centers):
            if i + 1 < len(centers):
                widths.append(1.0 / max((c - centers[i + 1]) ** 2, _EPS))
            else:
                widths.append(widths[-1])

        axes: Dict[str, _DmpAxis] = {}
        for axis in AXES:
            p = [pt.get(axis, 0.0) for pt in pts]
            v = [(p[i + 1] - p[i]) / dt for i in range(n - 1)] + [0.0]
            a = [(v[i + 1] - v[i]) / dt for i in range(n - 1)] + [0.0]
            p0, g = p[0], p[-1]
            scale = g - p0 if abs(g - p0) > _EPS else 1.0

            # target forcing term at each sample
            f_target: List[float] = []
            phases: List[float] = []
            for i in range(n):
                u = i / (n - 1)               # 0 → 1 over the demo
                s = math.exp(-ALPHA_S * u)      # canonical phase 1 → ~0.05
                phases.append(s)
                ft = (tau * tau * a[i] - ALPHA_Z * (BETA_Z * (g - p[i]) - tau * v[i]))
                f_target.append(ft / scale)

            # closed-form locally weighted regression per basis:
            # minimize Σ psi * (f_t - w*s)^2  →  w = Σ psi*s*f / Σ psi*s^2
            weights = []
            for c, h in zip(centers, widths):
                num = 0.0
                den = 0.0
                for s, ft in zip(phases, f_target):
                    psi = _gauss(s, c, h)
                    num += psi * s * ft
                    den += psi * s * s
                weights.append(num / den if den > _EPS else 0.0)

            axes[axis] = _DmpAxis(weights, centers, widths, p0, g)
        return cls(axes, tau, label or demo.label)

    # -- execution ------------------------------------------------------------

    def rollout(self, start: Dict[str, float], goal: Dict[str, float],
                dt: float, max_ticks: int = 10000
                ) -> List[Dict[str, float]]:
        """Integrate the DMP from `start` toward new `goal`. Returns the path."""
        p = {a: float(start.get(a, 0.0)) for a in AXES}
        v = {a: 0.0 for a in AXES}
        s = 1.0
        # forcing term scales with THIS rollout's (goal - start), so the
        # learned shape transfers to goals/starts never demonstrated
        scales = {}
        for a in AXES:
            d = float(goal.get(a, self.axes[a].g)) - p[a]
            scales[a] = d if abs(d) > _EPS else 1.0
        path = [dict(p)]
        for _ in range(max_ticks):
            if s < S_END:
                break
            for a in AXES:
                ax = self.axes[a]
                g = float(goal.get(a, ax.g))
                f = ax.forcing(s)
                acc = (ALPHA_Z * (BETA_Z * (g - p[a]) - v[a]) + scales[a] * f) / self.tau
                v[a] += acc * dt
                p[a] += v[a] * dt / self.tau
            s += (-ALPHA_S * s) * dt / self.tau
            path.append(dict(p))
        return path


# -- consolidation helpers -----------------------------------------------------

def resample(demo: Demo, n_points: int = 100) -> Demo:
    """Time-normalize a demo onto a fixed grid (linear interpolation)."""
    pts = demo.positions
    n = len(pts)
    if n == n_points:
        return demo
    out: List[Dict[str, float]] = []
    for k in range(n_points):
        u = k / (n_points - 1) * (n - 1)
        i = min(int(u), n - 2)
        frac = u - i
        out.append({
            a: pts[i].get(a, 0.0) * (1 - frac) + pts[i + 1].get(a, 0.0) * frac
            for a in AXES
        })
    duration = demo.dt * (n - 1)
    return Demo(label=demo.label, dt=duration / (n_points - 1), positions=out,
                goal=dict(demo.goal))


def trajectory_variance(demos: Sequence[Demo], n_points: int = 100) -> float:
    """Mean per-point euclidean std across aligned demos (mm)."""
    aligned = [resample(d, n_points).positions for d in demos]
    k = len(aligned)
    total = 0.0
    for j in range(n_points):
        for a in AXES:
            mean = sum(aligned[i][j].get(a, 0.0) for i in range(k)) / k
            total += sum((aligned[i][j].get(a, 0.0) - mean) ** 2 for i in range(k)) / k
    return math.sqrt(total / n_points)


def mean_demo(demos: Sequence[Demo], n_points: int = 100) -> Demo:
    """Average aligned demos into one canonical demo."""
    aligned = [resample(d, n_points) for d in demos]
    k = len(aligned)
    positions = [
        {a: sum(d.positions[j].get(a, 0.0) for d in aligned) / k for a in AXES}
        for j in range(n_points)
    ]
    dt = sum(d.dt for d in aligned) / k
    goal = {
        a: sum(d.goal.get(a, 0.0) for d in aligned) / k for a in AXES
    }
    return Demo(label=demos[0].label, dt=dt, positions=positions, goal=goal)
