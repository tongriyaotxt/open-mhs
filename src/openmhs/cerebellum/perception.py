"""Color-blob scene perception for the duck's head camera.

Shared by the mock and MuJoCo servers (continuous perception cache) and by
cerebellum skills (visual servo). Deliberately simple — a color-threshold
blob detector with a pinhole range estimate — but it runs every tick, which
is what lets skills (and eventually learned habits) close the loop on vision
instead of the LLM's snapshot-and-guess cycle.
"""

from __future__ import annotations

import io
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:  # pragma: no cover
    HAS_PIL = False

DEFAULT_HFOV = math.radians(70.0)


@dataclass(frozen=True)
class ColorSpec:
    """A detectable object colour + its physical radius (for range)."""
    name: str
    kind: str                 # "target" | "obstacle"
    radius_m: float
    min_rgb: Tuple[int, int, int]
    max_rgb: Tuple[int, int, int]

    def matches(self, r: int, g: int, b: int) -> bool:
        return (self.min_rgb[0] <= r <= self.max_rgb[0]
                and self.min_rgb[1] <= g <= self.max_rgb[1]
                and self.min_rgb[2] <= b <= self.max_rgb[2])


# Scene colours shared by MockMicroduckServer's PIL renderer and the MuJoCo
# scene_openmhs.xml materials.
YELLOW_BALL = ColorSpec("yellow_ball", "target", 0.04,
                        min_rgb=(180, 150, 0), max_rgb=(255, 255, 120))
RED_OBSTACLE = ColorSpec("red_obstacle", "obstacle", 0.15,
                         min_rgb=(140, 0, 0), max_rgb=(255, 110, 100))

DEFAULT_SPECS: Tuple[ColorSpec, ...] = (YELLOW_BALL, RED_OBSTACLE)


@dataclass
class Blob:
    """One detected object in camera space (+ world pose if odom given)."""
    kind: str
    name: str
    bearing_deg: float        # + = left of the optical axis
    range_m: float
    confidence: float
    world_x: Optional[float] = None
    world_y: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "kind": self.kind,
            "name": self.name,
            "bearing_deg": round(self.bearing_deg, 1),
            "range_m": round(self.range_m, 2),
            "confidence": round(self.confidence, 2),
        }
        if self.world_x is not None:
            d["world_x"] = round(self.world_x, 2)
            d["world_y"] = round(self.world_y, 2)
        return d


def detect_blobs(jpeg: bytes, spec: ColorSpec,
                 hfov: float = DEFAULT_HFOV,
                 min_pixels: int = 6) -> Optional[Blob]:
    """Find the largest blob matching `spec` in a JPEG frame."""
    if not HAS_PIL:
        return None
    img = Image.open(io.BytesIO(jpeg)).convert("RGB")
    w, h = img.size
    px = img.load()
    xs: List[Tuple[int, int]] = []
    for yy in range(0, h, 2):
        for xx in range(0, w, 2):
            r, g, b = px[xx, yy]
            if spec.matches(r, g, b):
                xs.append((xx, yy))
    if len(xs) < min_pixels:
        return None
    cx = sum(p[0] for p in xs) / len(xs)
    r_px = max(2.0, math.sqrt(len(xs) * 4.0 / math.pi))
    focal = (w / 2.0) / math.tan(hfov / 2.0)
    rng = spec.radius_m * focal / r_px
    # pinhole camera: an object left of the optical axis (+bearing, robot's
    # left) projects to the LEFT half of the image (cx < w/2)
    bearing = math.atan((w / 2.0 - cx) / focal)
    return Blob(kind=spec.kind, name=spec.name,
                bearing_deg=math.degrees(bearing), range_m=rng,
                confidence=min(1.0, len(xs) / 200.0))


def analyze_scene(jpeg: bytes, odom: Optional[Dict[str, Any]] = None,
                  specs: Tuple[ColorSpec, ...] = DEFAULT_SPECS,
                  hfov: float = DEFAULT_HFOV) -> Dict[str, Any]:
    """Full scene read-out: target + obstacles, with world poses if odom given."""
    out: Dict[str, Any] = {"target": None, "obstacles": []}
    for spec in specs:
        blob = detect_blobs(jpeg, spec, hfov)
        if blob is None:
            continue
        if odom is not None:
            yaw = odom.get("yaw", 0.0) + math.radians(blob.bearing_deg)
            blob.world_x = odom.get("x", 0.0) + blob.range_m * math.cos(yaw)
            blob.world_y = odom.get("y", 0.0) + blob.range_m * math.sin(yaw)
        if spec.kind == "target" and out["target"] is None:
            out["target"] = blob.to_dict()
        else:
            out["obstacles"].append(blob.to_dict())
    return out
