"""Full-sensory episode recording — RL-style trajectories without reward.

Classic RL logs (obs_t, action_t, reward, obs_{t+1}). Drop the reward and
you get imitation data: everything the robot sensed (odometry, depth,
safety, *vision* — including the camera frames the policy saw) paired with
everything the teacher did (drive intents, head moves, skill triggers).

The recorder rides the same device proxy as RecordingSession, so any control
path (Python, CLI, MCP, an LLM brain) is captured verbatim. Camera frames
are sampled from the server's perception cache — recording never adds render
load to the physics loop.

Layout on disk:

    demos/<label>/ep_<timestamp>/
        meta.json            label, device, duration, success, counts
        transitions.jsonl    one {"t", "obs", "action", "next_obs"} per line
        frames/NNNN.jpg      camera frames referenced from obs.camera_frame
"""

from __future__ import annotations

import asyncio
import base64
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

# Everything readable that fits JSON cheaply. The camera is handled
# separately (frames on disk, references in the log).
OBS_CAPABILITIES = ("odometry", "depth", "safety", "vision")


class EpisodeRecorder:
    """One full-sensory teaching episode on a single device."""

    def __init__(self, label: str, device: Any, out_dir: Any,
                 action_log: Optional[List[Dict[str, Any]]] = None,
                 sample_hz: float = 10.0):
        self.label = label
        self.device = device
        self.out_dir = Path(out_dir)
        self.action_log = action_log if action_log is not None else []
        self.sample_hz = sample_hz
        self.transitions: List[Dict[str, Any]] = []
        self._frames: List[bytes] = []
        self._frame_refs: List[int] = []  # transition index -> frame index
        self._last_vision_seq = -1
        self._start = 0.0
        self._task: Optional[asyncio.Task] = None
        self._action_cursor = 0

    async def start(self) -> None:
        self._start = time.time()
        self._task = asyncio.create_task(self._sample_loop())

    async def stop(self, success: bool = True) -> Optional[Dict[str, Any]]:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        if not self.transitions:
            return None

        ep_dir = self.out_dir / self.label / f"ep_{int(self._start)}"
        frames_dir = ep_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        for i, jpeg in enumerate(self._frames):
            (frames_dir / f"{i:04d}.jpg").write_bytes(jpeg)

        with open(ep_dir / "transitions.jsonl", "w", encoding="utf-8") as f:
            for i, tr in enumerate(self.transitions):
                tr = dict(tr)
                if i in self._frame_refs:
                    tr["obs"]["camera_frame"] = (
                        f"frames/{self._frame_refs.index(i):04d}.jpg")
                f.write(json.dumps(tr, ensure_ascii=False) + "\n")

        meta = {
            "label": self.label,
            "duration_s": round(time.time() - self._start, 2),
            "success": success,
            "transitions": len(self.transitions),
            "camera_frames": len(self._frames),
            "actions": len(self.action_log),
            "format": "rl-transition-no-reward/v1",
        }
        (ep_dir / "meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"episode_dir": str(ep_dir), **meta}

    # -- sampling -----------------------------------------------------------

    async def _sample_loop(self) -> None:
        prev_obs: Optional[Dict[str, Any]] = None
        while True:
            obs = await self._read_obs()
            now = time.time() - self._start
            # actions logged by the proxy since the last sample
            actions = [dict(a, t=round(a["t"] - self._start, 3))
                       for a in self.action_log[self._action_cursor:]]
            self._action_cursor = len(self.action_log)
            if prev_obs is not None:
                self.transitions.append({
                    "t": round(now, 3),
                    "obs": prev_obs,
                    "action": actions,
                    "next_obs": obs,
                })
                if obs.pop("_new_frame", False):
                    self._frame_refs.append(len(self.transitions) - 1)
            prev_obs = obs
            await asyncio.sleep(1.0 / self.sample_hz)

    async def _read_obs(self) -> Dict[str, Any]:
        obs: Dict[str, Any] = {}
        for cap in OBS_CAPABILITIES:
            try:
                obs[cap] = _jsonable(await self.device.read(cap))
            except Exception:
                pass
        # camera: fetch only when the perception cache produced a new frame
        vision = obs.get("vision") or {}
        seq = vision.get("seq")
        if isinstance(seq, int) and seq != self._last_vision_seq:
            self._last_vision_seq = seq
            try:
                frame = await self.device.read("camera_frame")
                jpeg = frame.get("jpeg")
                if jpeg:
                    self._frames.append(jpeg)
                    obs["_new_frame"] = True
            except Exception:
                pass
        return obs


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()
                if not isinstance(v, (bytes, bytearray))}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, float):
        return round(value, 4)
    return value


def load_episode_summary(ep_dir: Any) -> Optional[Dict[str, Any]]:
    """Lightweight episode read-back used by consolidation."""
    ep_dir = Path(ep_dir)
    meta_path = ep_dir / "meta.json"
    trans_path = ep_dir / "transitions.jsonl"
    if not meta_path.exists() or not trans_path.exists():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    first = last = None
    with open(trans_path, encoding="utf-8") as f:
        for line in f:
            tr = json.loads(line)
            if first is None:
                first = tr
            last = tr
    return {"meta": meta, "first": first, "last": last, "dir": str(ep_dir)}
