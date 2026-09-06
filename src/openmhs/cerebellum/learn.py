"""Consolidation — turning repeated demonstrations into a skill.

Not every demo deserves to become a habit. Consolidation only happens when
the brain has demonstrated the task enough times AND the demonstrations are
consistent (low trajectory variance). Rough, inconsistent attempts stay in
"practice" — the same way a biological cerebellum doesn't memorize noise.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from openmhs.cerebellum.dmp import AXES, DMP, Demo, mean_demo, trajectory_variance


@dataclass
class ConsolidationResult:
    label: str
    success: bool
    message: str
    demos_used: int = 0
    variance: float = 0.0
    dmp: Optional[DMP] = None
    goal_envelope: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    practice_remaining: int = 0


def goal_envelope(demos: Sequence[Demo], margin: float = 0.15
                  ) -> Dict[str, Tuple[float, float]]:
    """Axis-aligned bounding box of demonstrated goals, with a margin.

    Used as the habit's precondition: a request is 'familiar territory'
    if its goal falls inside the envelope of what was practiced.
    """
    env: Dict[str, Tuple[float, float]] = {}
    for a in AXES:
        vals = [d.goal.get(a, 0.0) for d in demos]
        lo, hi = min(vals), max(vals)
        pad = max((hi - lo) * margin, 20.0)  # at least ±20mm of slack
        env[a] = (lo - pad, hi + pad)
    return env


def consolidate(label: str, demos: Sequence[Demo], min_demos: int = 3,
                variance_threshold: float = 25.0) -> ConsolidationResult:
    """Distill demos into a DMP, or explain why more practice is needed."""
    if len(demos) < min_demos:
        return ConsolidationResult(
            label=label,
            success=False,
            demos_used=len(demos),
            practice_remaining=min_demos - len(demos),
            message=(
                f"'{label}' 还不够熟练：{len(demos)}/{min_demos} 次成功示范，"
                f"还需练习 {min_demos - len(demos)} 次"
            ),
        )

    var = trajectory_variance(demos)
    if var > variance_threshold:
        return ConsolidationResult(
            label=label,
            success=False,
            demos_used=len(demos),
            variance=var,
            message=(
                f"'{label}' 的 {len(demos)} 次示范差异太大"
                f"（轨迹标准差 {var:.1f}mm > {variance_threshold:.1f}mm），"
                f"动作还不稳定，继续练习"
            ),
        )

    canonical = mean_demo(demos)
    dmp = DMP.fit(canonical, label=label)
    return ConsolidationResult(
        label=label,
        success=True,
        demos_used=len(demos),
        variance=var,
        dmp=dmp,
        goal_envelope=goal_envelope(demos),
        message=(
            f"'{label}' 已固化为技能：{len(demos)} 次示范，"
            f"轨迹标准差 {var:.1f}mm，时长 {dmp.tau:.2f}s"
        ),
    )
