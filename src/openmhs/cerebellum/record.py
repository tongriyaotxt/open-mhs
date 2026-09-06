"""Recording layer — watches the brain teach, without the brain noticing.

During a recording session the real device is swapped for a transparent
proxy in the DeviceRegistry. All reads/writes (Python API, CLI, MCP —
any path) pass through unchanged, while a background sampler captures the
actual position trajectory. The brain's control loop needs zero changes.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Dict, List, Optional

from openmhs.core import BaseDevice, DeviceMetadata, DeviceState
from openmhs.cerebellum.dmp import AXES, Demo


class RecordingDevice(BaseDevice):
    """Transparent proxy that forwards everything and records nothing itself.

    The trajectory sampling lives in RecordingSession; this proxy exists so
    that command traffic could be logged/audited later, and so the swap is
    explicit in the registry.
    """

    def __init__(self, inner: BaseDevice):
        self._inner = inner
        super().__init__(inner.metadata)
        # every write the teacher issues, in order — the "action" channel of
        # full-sensory episode recording (see cerebellum/episode.py)
        self.action_log: List[Dict[str, Any]] = []

    @property
    def state(self) -> DeviceState:  # type: ignore[override]
        return self._inner.state

    async def _do_read(self, capability: str, **params: Any) -> Dict[str, Any]:
        return await self._inner.read(capability, **params)

    async def _do_write(self, capability: str, **params: Any) -> Dict[str, Any]:
        self.action_log.append({"t": time.time(), "capability": capability,
                                "params": {k: v for k, v in params.items()}})
        return await self._inner.write(capability, **params)

    async def close(self) -> None:
        # never close the real device through the proxy
        pass


class RecordingSession:
    """One teaching episode: brain controls, cerebellum watches."""

    def __init__(self, label: str, device: BaseDevice,
                 observe_capability: str = "cartesian_position",
                 rate_hz: float = 50.0):
        self.label = label
        self.device = device
        self.observe_capability = observe_capability
        self.rate_hz = rate_hz
        self.samples: List[Dict[str, float]] = []
        self._start = 0.0
        self._task: Optional[asyncio.Task] = None

    async def start(self) -> None:
        self._start = time.time()
        self._task = asyncio.create_task(self._sample_loop())

    async def stop(self, success: bool = True) -> Optional[Demo]:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        if not success or len(self.samples) < 5:
            return None
        dt = 1.0 / self.rate_hz
        return Demo(label=self.label, dt=dt, positions=list(self.samples))

    async def _sample_loop(self) -> None:
        while True:
            try:
                obs = await self.device.read(self.observe_capability)
                self.samples.append({a: float(obs.get(a, 0.0)) for a in AXES})
            except Exception:
                pass
            await asyncio.sleep(1.0 / self.rate_hz)
