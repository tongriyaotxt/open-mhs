"""Microduck (Pollen Robotics biped duck) adapter for MHS.

Protocol contract, confirmed against `duck-ipc-proto` in
https://github.com/pollen-robotics/microduck:

- Transport: JSON-RPC 2.0, NDJSON framing (one message per line). On the real
  robot the control socket is a unix socket (`/run/robotd.sock`) and the camera
  is served by `mediad` over WebSocket (`get_frame` -> JPEG). This adapter uses
  TCP NDJSON so the same code path works cross-platform against the mock.
- Intents (notifications or requests): `robot.move` {vx, vy, vyaw} (m/s, rad/s,
  trunk frame, right-handed: x forward, y left, z up, +vyaw turns left),
  `robot.head` {neck_pitch, head_pitch, head_yaw, head_roll} (radians),
  `robot.pose` {z, roll, pitch, active}, `robot.mouth` {open},
  `robot.do` {skill: ground_pick|kick_left|kick_right|sit_toggle|roulade}.
- Requests: `robot.stop`, `robot.enable` {on}, `robot.init`, `robot.relax`,
  `robot.subscribe` {hz?} -> `robot.state` stream, `robot.health`,
  `tof.stream` -> `tof.frame` stream (8x8, **millimetres**, row-major,
  parallel `status` bytes), `get_frame` -> JPEG.
- Safety semantics: deadman (intent stops -> applied velocity decays to zero,
  the duck stands), `fallen` is *reported, never gated* by the robot, intents
  are not raw motor writes — the 50 Hz RL policy owns the joints.

`MockMicroduckServer` is a high-fidelity in-process stand-in: the same
JSON-RPC protocol over TCP NDJSON, a 50 Hz physics loop with odometry
integration, deadman / fallen / enable semantics, an 8x8 ToF depth model and
a procedurally generated JPEG camera (color-blob scene rendered with PIL).
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import math
import time
from typing import Any, Callable, Coroutine, Dict, List, Optional, Tuple

from openmhs.core.device import (
    BaseDevice, DeviceCapability, DeviceMetadata, DeviceState, SafetyLimit,
)
from openmhs.core.driver import Driver, DriverConfig, register_driver

try:
    from PIL import Image, ImageDraw

    HAS_PIL = True
except ImportError:  # pragma: no cover - PIL is a hard dep for the mock camera
    HAS_PIL = False

# Policy-level speed limits of the walking policy (mock clamp, reported via
# `limited_by` exactly like the real `robot.state` does).
MAX_VX = 0.5   # m/s forward
MAX_VY = 0.3   # m/s lateral
MAX_VYAW = 2.0  # rad/s


# ---------------------------------------------------------------------------
# NDJSON JSON-RPC 2.0 peer (client side)
# ---------------------------------------------------------------------------


class NdjsonRpcError(Exception):
    """JSON-RPC error returned by the peer."""

    def __init__(self, code: int, message: str):
        super().__init__(f"RPC error {code}: {message}")
        self.code = code
        self.message = message


class NdjsonRpcClient:
    """Minimal async JSON-RPC 2.0 client over NDJSON streams.

    Requests carry an incrementing `id`; notifications none. Notifications
    from the peer are dispatched to handlers registered with `on()`.
    """

    def __init__(self) -> None:
        self._reader: Optional[asyncio.StreamReader] = None
        self._writer: Optional[asyncio.StreamWriter] = None
        self._pending: Dict[int, asyncio.Future] = {}
        self._handlers: Dict[str, Callable[[Dict[str, Any]], None]] = {}
        self._next_id = 0
        self._reader_task: Optional[asyncio.Task] = None
        self._write_lock = asyncio.Lock()

    async def connect(self, host: str, port: int) -> None:
        self._reader, self._writer = await asyncio.open_connection(host, port)
        self._reader_task = asyncio.create_task(self._read_loop())

    def on(self, method: str, handler: Callable[[Dict[str, Any]], None]) -> None:
        self._handlers[method] = handler

    async def call(self, method: str, params: Optional[Dict[str, Any]] = None,
                   timeout: float = 5.0) -> Any:
        if self._writer is None:
            raise ConnectionError("RPC client not connected")
        self._next_id += 1
        msg_id = self._next_id
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self._pending[msg_id] = fut
        await self._send({"jsonrpc": "2.0", "id": msg_id, "method": method,
                          "params": params or {}})
        try:
            return await asyncio.wait_for(fut, timeout)
        finally:
            self._pending.pop(msg_id, None)

    async def notify(self, method: str, params: Optional[Dict[str, Any]] = None) -> None:
        if self._writer is None:
            raise ConnectionError("RPC client not connected")
        await self._send({"jsonrpc": "2.0", "method": method, "params": params or {}})

    async def _send(self, msg: Dict[str, Any]) -> None:
        assert self._writer is not None
        async with self._write_lock:
            self._writer.write(json.dumps(msg).encode("utf-8") + b"\n")
            await self._writer.drain()

    async def _read_loop(self) -> None:
        assert self._reader is not None
        try:
            async for raw in self._reader:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if "id" in msg and ("result" in msg or "error" in msg):
                    fut = self._pending.pop(msg["id"], None)
                    if fut is not None and not fut.done():
                        if "error" in msg:
                            err = msg["error"]
                            fut.set_exception(NdjsonRpcError(
                                err.get("code", -32000), err.get("message", "unknown")))
                        else:
                            fut.set_result(msg.get("result"))
                elif "method" in msg:
                    handler = self._handlers.get(msg["method"])
                    if handler is not None:
                        try:
                            handler(msg.get("params") or {})
                        except Exception:
                            pass  # a bad notification must not kill the stream
        except (asyncio.IncompleteReadError, ConnectionResetError, OSError):
            pass
        finally:
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_exception(ConnectionError("RPC connection closed"))
            self._pending.clear()

    async def close(self) -> None:
        if self._reader_task is not None:
            self._reader_task.cancel()
            try:
                await self._reader_task
            except (asyncio.CancelledError, Exception):
                pass
            self._reader_task = None
        if self._writer is not None:
            try:
                self._writer.close()
                await self._writer.wait_closed()
            except (OSError, RuntimeError):
                pass
            self._writer = None


# ---------------------------------------------------------------------------
# MHS device
# ---------------------------------------------------------------------------


class MicroduckDevice(BaseDevice):
    """MHS device wrapping a Microduck robot's intent-level JSON-RPC API.

    All motion is *intent* (velocity twists, head joint targets, named skill
    triggers) — the robot's 50 Hz RL policy owns the joints. The device keeps
    local caches of the `robot.state` / `tof.frame` streams so reads are
    non-blocking.
    """

    def __init__(self, device_id: str = "duck_001",
                 host: str = "127.0.0.1", port: Optional[int] = None,
                 server: Optional["MockMicroduckServer"] = None):
        capabilities = [
            DeviceCapability(
                "drive", "Send a velocity twist intent (robot.move)",
                {"vx": "m/s forward", "vy": "m/s left", "vyaw": "rad/s, + turns left"}),
            DeviceCapability(
                "head", "Set head joint targets in radians (robot.head)",
                {"neck_pitch": "rad", "head_pitch": "rad",
                 "head_yaw": "rad", "head_roll": "rad"}),
            DeviceCapability(
                "posture", "Standing body-pose offsets (robot.pose)",
                {"z": "m, negative crouches (-0.025..0.010)",
                 "roll": "rad (+-0.26)", "pitch": "rad (+-0.26)", "active": "bool"}),
            DeviceCapability(
                "skill", "Trigger a one-shot policy skill (robot.do)",
                {"name": "ground_pick|kick_left|kick_right|sit_toggle|roulade"}),
            DeviceCapability(
                "mouth", "Mouth opening 0..1 (robot.mouth)", {"open": "0 closed, 1 open"}),
            DeviceCapability(
                "enabled", "Enable/disable the walking policy (robot.enable)",
                {"on": "bool"}),
            DeviceCapability(
                "stop", "Immediately zero the applied velocity (robot.stop)", {}),
            DeviceCapability(
                "odometry", "Trunk pose from contact odometry",
                {}, read_only=True),
            DeviceCapability(
                "safety", "Safety state (fallen/limp/gravity/gain)",
                {}, read_only=True),
            DeviceCapability(
                "battery", "Motor-bus voltage and pack fraction (robot.health)",
                {}, read_only=True),
            DeviceCapability(
                "depth", "Latest 8x8 ToF depth frame",
                {}, read_only=True),
            DeviceCapability(
                "camera", "One JPEG frame from the head camera (get_frame)",
                {}, read_only=True),
            DeviceCapability(
                "vision", "Cached scene perception: target/obstacle bearing "
                "and range from continuous color-blob detection on the camera",
                {}, read_only=True),
            DeviceCapability(
                "camera_frame", "The perception loop's latest camera JPEG "
                "(cached, no fresh render)",
                {}, read_only=True),
            DeviceCapability(
                "state", "Latest full robot.state frame",
                {}, read_only=True),
        ]
        metadata = DeviceMetadata(
            device_id=device_id,
            device_type="biped_robot",
            manufacturer="Pollen Robotics / Hugging Face",
            model="Microduck",
            capabilities=capabilities,
            safety_limits=[
                SafetyLimit("vx", -MAX_VX, MAX_VX, "m/s", "Forward speed limit"),
                SafetyLimit("vy", -MAX_VY, MAX_VY, "m/s", "Lateral speed limit"),
                SafetyLimit("vyaw", -MAX_VYAW, MAX_VYAW, "rad/s", "Turn rate limit"),
                SafetyLimit("open", 0.0, 1.0, "", "Mouth opening range"),
            ],
            tags=["robot", "biped", "duck", "microduck", "rl-policy"],
            natural_language_description=(
                "A ~25 cm open-source biped duck robot. Controlled by intent-level "
                "velocity twists and head targets; a 50 Hz reinforcement-learning "
                "policy (the robot's own cerebellum) turns intents into joint "
                "commands. Sensors: contact odometry, head ToF depth (8x8), head "
                "camera (JPEG), battery, fallen/limp safety state."
            ),
            driver_class="microduck",
            connection_info={"host": host, "port": port},
        )
        super().__init__(metadata)
        self._host = host
        self._port = port
        self._server = server  # owned mock, if any (started on connect)
        self._rpc = NdjsonRpcClient()
        self._state_cache: Dict[str, Any] = {}
        self._tof_cache: Dict[str, Any] = {}
        self._tof_info: Dict[str, Any] = {}

    # -- lifecycle ------------------------------------------------------------

    async def connect(self) -> bool:
        if self._server is not None and self._port is None:
            await self._server.start()
            self._port = self._server.port
            self._metadata.connection_info["port"] = self._port
        if self._port is None:
            raise ConnectionError("MicroduckDevice needs a port or a mock server")
        self._rpc.on("robot.state", self._on_state)
        self._rpc.on("tof.frame", self._on_tof)
        await self._rpc.connect(self._host, self._port)
        await self._rpc.call("robot.subscribe", {"hz": 20})
        try:
            self._tof_info = await self._rpc.call("tof.stream", {"hz": 10})
        except NdjsonRpcError:
            self._tof_info = {}  # no ToF on this unit
        self._set_state(DeviceState.ONLINE)
        return True

    def _on_state(self, params: Dict[str, Any]) -> None:
        self._state_cache = params

    def _on_tof(self, params: Dict[str, Any]) -> None:
        self._tof_cache = params

    async def close(self) -> None:
        await self._rpc.close()
        if self._server is not None:
            await self._server.stop()
        self._set_state(DeviceState.OFFLINE)

    # -- reads ------------------------------------------------------------------

    async def _do_read(self, capability: str, **params: Any) -> Dict[str, Any]:
        if capability == "odometry":
            odom = self._state_cache.get("odom") or {}
            pos = odom.get("position", [0.0, 0.0, 0.0])
            return {"x": pos[0], "y": pos[1], "z": pos[2],
                    "yaw": odom.get("yaw", 0.0), "unit": "m/rad"}
        if capability == "safety":
            safety = self._state_cache.get("safety") or {}
            return {
                "fallen": 1.0 if safety.get("fallen") else 0.0,
                "limp": 1.0 if safety.get("limp") else 0.0,
                "gravity": safety.get("gravity", [0.0, 0.0, -1.0]),
                "gain": safety.get("gain"),
            }
        if capability == "battery":
            health = await self._rpc.call("robot.health", {})
            battery = health.get("battery") or {}
            return {"volts": battery.get("volts", 0.0),
                    "percent": battery.get("percent", 0.0),
                    "healthy": health.get("healthy", False)}
        if capability == "depth":
            frame = self._tof_cache
            if not frame:
                return {"available": False, "min_distance": math.inf}
            rows, cols = frame.get("rows", 8), frame.get("cols", 8)
            dist_mm = frame.get("distance_mm", [])
            status = frame.get("status", [])
            matrix = [dist_mm[r * cols:(r + 1) * cols] for r in range(rows)]
            valid = [d / 1000.0 for d, s in zip(dist_mm, status) if s == 0 and d > 0]
            return {
                "available": True,
                "rows": rows,
                "cols": cols,
                "distance_mm": matrix,  # raw, millimetres, row-major (proto-native)
                "min_distance": min(valid) if valid else math.inf,  # metres, for reflexes
                "seq": frame.get("seq", 0),
            }
        if capability == "camera":
            result = await self._rpc.call("get_frame", {})
            jpeg = base64.b64decode(result["jpeg_b64"])
            return {"jpeg": jpeg, "width": result.get("width", 0),
                    "height": result.get("height", 0),
                    "seq": result.get("seq", 0), "encoding": "jpeg"}
        if capability == "state":
            return dict(self._state_cache)
        if capability == "vision":
            return await self._rpc.call("vision.state", {})
        if capability == "camera_frame":
            result = await self._rpc.call("vision.frame", {})
            b64 = result.get("jpeg_b64")
            return {"jpeg": base64.b64decode(b64) if b64 else None,
                    "seq": result.get("seq", 0), "encoding": "jpeg"}
        if capability == "head":
            head = self._state_cache.get("head", [0.0, 0.0, 0.0, 0.0])
            return {"neck_pitch": head[0], "head_pitch": head[1],
                    "head_yaw": head[2], "head_roll": head[3], "unit": "rad"}
        return {"error": f"Unknown capability: {capability}"}

    # -- writes -----------------------------------------------------------------

    async def _do_write(self, capability: str, **params: Any) -> Dict[str, Any]:
        if capability == "drive":
            intent = {"vx": float(params.get("vx", 0.0)),
                      "vy": float(params.get("vy", 0.0)),
                      "vyaw": float(params.get("vyaw", 0.0))}
            await self._rpc.notify("robot.move", intent)
            return {"requested": intent}
        if capability == "head":
            intent = {k: float(params.get(k, 0.0))
                      for k in ("neck_pitch", "head_pitch", "head_yaw", "head_roll")}
            await self._rpc.notify("robot.head", intent)
            return {"requested": intent}
        if capability == "posture":
            intent = {"z": float(params.get("z", 0.0)),
                      "roll": float(params.get("roll", 0.0)),
                      "pitch": float(params.get("pitch", 0.0)),
                      "active": bool(params.get("active", True))}
            await self._rpc.notify("robot.pose", intent)
            return {"requested": intent}
        if capability == "mouth":
            await self._rpc.notify("robot.mouth",
                                   {"open": float(params.get("open", 0.0))})
            return {"requested": {"open": float(params.get("open", 0.0))}}
        if capability == "skill":
            return await self._rpc.call("robot.do", {"skill": params["name"]})
        if capability == "enabled":
            return await self._rpc.call("robot.enable", {"on": bool(params.get("on", True))})
        if capability == "stop":
            return await self._rpc.call("robot.stop", {})
        return {"error": f"Unknown capability: {capability}"}


# ---------------------------------------------------------------------------
# High-fidelity mock server
# ---------------------------------------------------------------------------


class MockMicroduckServer:
    """In-process stand-in for robotd+mediad+tofd, speaking the same protocol.

    - 50 Hz physics loop: deadman on `robot.move`, policy-level speed clamps
      (reported via `limited_by`), contact-odometry integration, head glide.
    - Safety semantics: `fallen` is reported, never gated; a fallen duck simply
      cannot move (physics, not policy). `robot.enable{on:true}` is *refused*
      while fallen; `robot.init` stands the duck back up.
    - Sensors: 8x8 ToF (`tof.stream` -> `tof.frame`, millimetres + status) from
      a 2D obstacle world, and a procedurally rendered JPEG camera.

    Scenario hooks (test/demo only, not part of the protocol):
    `set_object()`, `add_obstacle()`, `knock_over()`.
    """

    CAMERA_W = 320
    CAMERA_H = 240
    CAMERA_HFOV = math.radians(70.0)
    TRUNK_HEIGHT = 0.12  # m, floor is about 0.12 m below the trunk origin
    PICK_REACH = 0.30    # m, ground_pick succeeds within this range

    def __init__(self, deadman_s: float = 0.5, loop_hz: float = 50.0):
        self.deadman_s = deadman_s
        self.loop_hz = loop_hz
        # world state
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.head = [0.0, 0.0, 0.0, 0.0]  # neck_pitch, head_pitch, head_yaw, head_roll
        self.head_target = [0.0, 0.0, 0.0, 0.0]
        self.requested = [0.0, 0.0, 0.0]
        self.applied = [0.0, 0.0, 0.0]
        self.limited_by: List[str] = []
        self.last_intent_at = 0.0
        self.enabled = False
        self.limp = True
        self.fallen = False
        self.battery_volts = 8.4
        self.missed = 0
        self.start_time = time.monotonic()
        # scene
        self.obstacles: List[Tuple[float, float, float]] = []  # x, y, radius (m)
        self.object: Optional[Dict[str, Any]] = None  # {"x","y","picked"}
        self.mouth_open = 0.0
        # io
        self._server: Optional[asyncio.AbstractServer] = None
        self._physics_task: Optional[asyncio.Task] = None
        self._clients: List[asyncio.StreamWriter] = []
        self._state_subs: List[Tuple[asyncio.StreamWriter, float]] = []
        self._tof_subs: List[Tuple[asyncio.StreamWriter, float]] = []
        self._seq = 0
        self._frame_seq = 0
        self._tof_seq = 0
        self._running = False
        # continuous perception cache (see _update_vision)
        self._vision_cache: Dict[str, Any] = {"target": None, "obstacles": [],
                                              "at": 0.0}
        self._vision_seq = 0
        self._last_frame: Optional[bytes] = None
        self.vision_period_s = 0.3

    @property
    def port(self) -> int:
        assert self._server is not None
        return self._server.sockets[0].getsockname()[1]

    # -- scenario hooks ---------------------------------------------------------

    def set_object(self, x: float, y: float, kind: str = "ball") -> None:
        self.object = {"x": x, "y": y, "kind": kind, "picked": False}

    @property
    def object_picked(self) -> bool:
        return bool(self.object and self.object["picked"])

    def add_obstacle(self, x: float, y: float, radius: float = 0.15) -> None:
        self.obstacles.append((x, y, radius))

    def knock_over(self) -> None:
        """Simulate a fall: reported via safety.fallen, never gates intents."""
        self.fallen = True

    # -- lifecycle ------------------------------------------------------------

    async def start(self, host: str = "127.0.0.1", port: int = 0) -> None:
        self._server = await asyncio.start_server(self._handle_client, host, port)
        self._running = True
        self._physics_task = asyncio.create_task(self._physics_loop())

    async def stop(self) -> None:
        self._running = False
        if self._physics_task is not None:
            self._physics_task.cancel()
            try:
                await self._physics_task
            except asyncio.CancelledError:
                pass
            self._physics_task = None
        for writer in list(self._clients):
            try:
                writer.close()
            except OSError:
                pass
        self._clients.clear()
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    # -- connection handling ----------------------------------------------------

    async def _handle_client(self, reader: asyncio.StreamReader,
                             writer: asyncio.StreamWriter) -> None:
        self._clients.append(writer)
        try:
            async for raw in reader:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    await self._reply(writer, None, error={
                        "code": -32700, "message": "Parse error"})
                    continue
                await self._dispatch(writer, msg)
        except (asyncio.IncompleteReadError, ConnectionResetError, OSError):
            pass
        finally:
            self._clients = [w for w in self._clients if w is not writer]
            self._state_subs = [s for s in self._state_subs if s[0] is not writer]
            self._tof_subs = [s for s in self._tof_subs if s[0] is not writer]
            try:
                writer.close()
            except OSError:
                pass

    async def _reply(self, writer: asyncio.StreamWriter, msg_id: Any,
                     result: Any = None, error: Optional[Dict] = None) -> None:
        if msg_id is None:
            return  # notification: no response
        resp: Dict[str, Any] = {"jsonrpc": "2.0", "id": msg_id}
        if error is not None:
            resp["error"] = error
        else:
            resp["result"] = result
        writer.write(json.dumps(resp).encode("utf-8") + b"\n")
        await writer.drain()

    async def _dispatch(self, writer: asyncio.StreamWriter, msg: Dict[str, Any]) -> None:
        method = msg.get("method", "")
        params = msg.get("params") or {}
        msg_id = msg.get("id")

        # -- continuous intents (notifications on the real robot too) ----------
        if method == "robot.move":
            self.requested = [float(params.get("vx", 0.0)),
                              float(params.get("vy", 0.0)),
                              float(params.get("vyaw", 0.0))]
            self.last_intent_at = time.monotonic()
            await self._reply(writer, msg_id, {"accepted": True})
        elif method == "robot.head":
            self.head_target = [float(params.get("neck_pitch", 0.0)),
                                float(params.get("head_pitch", 0.0)),
                                float(params.get("head_yaw", 0.0)),
                                float(params.get("head_roll", 0.0))]
            await self._reply(writer, msg_id, {"accepted": True})
        elif method == "robot.pose":
            await self._reply(writer, msg_id, {"accepted": True})
        elif method == "robot.mouth":
            self.mouth_open = max(0.0, min(1.0, float(params.get("open", 0.0))))
            await self._reply(writer, msg_id, {"accepted": True})

        # -- discrete intents -----------------------------------------------------
        elif method == "robot.stop":
            self.requested = [0.0, 0.0, 0.0]
            self.last_intent_at = time.monotonic()
            await self._reply(writer, msg_id, {"accepted": True})
        elif method == "robot.enable":
            on = bool(params.get("on", True))
            if on and self.fallen:
                await self._reply(writer, msg_id,
                                  {"accepted": False, "reason": "fallen"})
            else:
                self.enabled = on
                self.limp = not on
                await self._reply(writer, msg_id, {"accepted": True})
        elif method == "robot.init":
            # stand up and power the joints
            self.fallen = False
            self.enabled = True
            self.limp = False
            await self._reply(writer, msg_id, {"accepted": True})
        elif method == "robot.relax":
            self.enabled = False
            self.limp = True
            self.requested = [0.0, 0.0, 0.0]
            await self._reply(writer, msg_id, {"accepted": True})
        elif method == "robot.do":
            skill = str(params.get("skill", ""))
            known = ("ground_pick", "kick_left", "kick_right",
                     "sit_toggle", "roulade")
            if skill not in known:
                await self._reply(writer, msg_id, {
                    "accepted": False, "reason": f"unknown skill '{skill}'"})
            elif skill == "ground_pick" and self.object is not None:
                dist = math.hypot(self.object["x"] - self.x,
                                  self.object["y"] - self.y)
                if dist <= self.PICK_REACH and not self.object["picked"]:
                    self.object["picked"] = True
                    await self._reply(writer, msg_id, {"accepted": True})
                elif self.object["picked"]:
                    await self._reply(writer, msg_id, {
                        "accepted": False, "reason": "object already picked"})
                else:
                    await self._reply(writer, msg_id, {
                        "accepted": False, "reason": f"nothing in reach ({dist:.2f} m)"})
            else:
                await self._reply(writer, msg_id, {"accepted": True})

        # -- streams ------------------------------------------------------------
        elif method == "robot.subscribe":
            hz = float(params.get("hz") or 20)
            self._state_subs.append((writer, min(hz, self.loop_hz)))
            await self._reply(writer, msg_id, {
                "accepted": True,
                "walk": "walk_policy.onnx",
                "stand": "stand_policy.onnx",
                "skills": ["ground_pick.onnx", "kick.onnx"],
            })
        elif method == "tof.stream":
            hz = float(params.get("hz") or 10)
            self._tof_subs.append((writer, hz))
            await self._reply(writer, msg_id,
                              {"sensor": "vl53l5cx", "rows": 8, "cols": 8, "hz": 10})

        elif method == "vision.state":
            v = dict(self._vision_cache)
            at = v.pop("at", 0.0)
            v["age_s"] = round(time.monotonic() - at, 2) if at else None
            await self._reply(writer, msg_id, v)
        elif method == "vision.frame":
            # the perception loop's latest camera JPEG (no fresh render)
            await self._reply(writer, msg_id, {
                "jpeg_b64": (base64.b64encode(self._last_frame).decode("ascii")
                             if self._last_frame else None),
                "seq": self._vision_seq})

        # -- on-demand ------------------------------------------------------------
        elif method == "robot.health":
            await self._reply(writer, msg_id, self._health())
        elif method == "get_frame":
            # Real mediad answers this over WebSocket with a binary JPEG frame;
            # NDJSON cannot carry bytes, so the mock base64s it.
            jpeg = self.render_camera_frame()
            self._frame_seq += 1
            await self._reply(writer, msg_id, {
                "jpeg_b64": base64.b64encode(jpeg).decode("ascii"),
                "width": self.CAMERA_W, "height": self.CAMERA_H,
                "seq": self._frame_seq, "encoding": "jpeg"})
        else:
            await self._reply(writer, msg_id, error={
                "code": -32601, "message": f"Method not found: {method}"})

    # -- physics ----------------------------------------------------------------

    def _health(self) -> Dict[str, Any]:
        percent = max(0.0, min(100.0, (self.battery_volts - 6.0) / (8.4 - 6.0) * 100.0))
        return {
            "healthy": not self.fallen,
            "degraded": False,
            "reason": "fallen" if self.fallen else None,
            "battery": {"volts": round(self.battery_volts, 2),
                        "percent": round(percent, 1)},
            "motors": {"hottest": "left_knee", "max_c": 41.2, "mean_c": 36.8},
            "cpu_temp_c": 52.3,
            "control_loop": {"hz": self.loop_hz, "missed": self.missed},
        }

    def _state_frame(self) -> Dict[str, Any]:
        speed = math.hypot(self.applied[0], self.applied[1])
        if not self.enabled or self.limp:
            policy = "held"
        elif speed > 0.02 or abs(self.applied[2]) > 0.05:
            policy = "walk"
        else:
            policy = "stand"
        frame: Dict[str, Any] = {
            "t": time.monotonic() - self.start_time,
            "move": {"requested": list(self.requested),
                     "applied": list(self.applied),
                     "limited_by": list(self.limited_by)},
            "head": list(self.head),
            "policy": policy,
            "safety": {
                "fallen": self.fallen,
                "limp": self.limp,
                "gravity": ([0.0, 0.0, -1.0] if not self.fallen
                            else [-0.86, 0.0, -0.5]),
                "gain": 32 if self.enabled else None,
            },
            "loop": {"hz": self.loop_hz, "missed": self.missed},
            "episode": {"active": bool(getattr(self, "_pick_active", False)),
                        "phase": round(getattr(self, "_pick_phase", 0.0), 2)},
            "joints": [0.0] * 15,
            "targets": [0.0] * 15,
            "odom": {"position": [self.x, self.y, self.TRUNK_HEIGHT],
                     "yaw": self.yaw},
        }
        return frame

    async def _broadcast(self, subs: List[Tuple[asyncio.StreamWriter, float]],
                         method: str, params: Dict[str, Any]) -> None:
        line = json.dumps({"jsonrpc": "2.0", "method": method,
                           "params": params}).encode("utf-8") + b"\n"
        dead = []
        for writer, _hz in subs:
            try:
                writer.write(line)
                await writer.drain()
            except (OSError, RuntimeError):
                dead.append(writer)
        if dead:
            subs[:] = [s for s in subs if s[0] not in dead]

    async def _physics_loop(self) -> None:
        dt = 1.0 / self.loop_hz
        state_period = 1.0 / 20.0
        tof_period = 1.0 / 10.0
        last_state = 0.0
        last_tof = 0.0
        last_vision = 0.0
        while self._running:
            now = time.monotonic()

            # deadman: intents are continuous; when they stop, the duck stands
            if now - self.last_intent_at > self.deadman_s:
                self.requested = [0.0, 0.0, 0.0]

            # policy-level clamps, reported like the real `limited_by`
            vx, vy, vyaw = self.requested
            self.limited_by = []
            if abs(vx) > MAX_VX:
                vx = math.copysign(MAX_VX, vx)
                self.limited_by.append("policy_speed_limit")
            if abs(vy) > MAX_VY:
                vy = math.copysign(MAX_VY, vy)
                self.limited_by.append("policy_speed_limit")
            if abs(vyaw) > MAX_VYAW:
                vyaw = math.copysign(MAX_VYAW, vyaw)
                self.limited_by.append("policy_speed_limit")

            # physics, not gating: limp/disabled or fallen ducks don't move
            if not self.enabled or self.limp or self.fallen:
                vx = vy = vyaw = 0.0
            self.applied = [vx, vy, vyaw]

            # contact odometry: trunk-frame twist -> world frame
            self.yaw += vyaw * dt
            self.x += (vx * math.cos(self.yaw) - vy * math.sin(self.yaw)) * dt
            self.y += (vx * math.sin(self.yaw) + vy * math.cos(self.yaw)) * dt

            # head servos glide toward their targets (~3 rad/s)
            rate = 3.0 * dt
            for i in range(4):
                err = self.head_target[i] - self.head[i]
                self.head[i] += max(-rate, min(rate, err))

            # pack sags a little while walking
            load = math.hypot(vx, vy)
            self.battery_volts = max(6.0, self.battery_volts
                                     - dt * (0.0002 + 0.001 * load))

            if now - last_state >= state_period and self._state_subs:
                self._seq += 1
                await self._broadcast(self._state_subs, "robot.state",
                                      self._state_frame())
                last_state = now
            if now - last_tof >= tof_period and self._tof_subs:
                self._tof_seq += 1
                await self._broadcast(self._tof_subs, "tof.frame", self._tof_frame())
                last_tof = now
            if now - last_vision >= self.vision_period_s:
                self._update_vision()
                last_vision = now

            await asyncio.sleep(dt)

    # -- perception --------------------------------------------------------------

    def _update_vision(self) -> None:
        """Refresh the scene-perception cache (target/obstacle bearing+range)."""
        try:
            self._store_vision(self.render_camera_frame())
        except Exception:
            pass

    def _store_vision(self, frame: bytes) -> None:
        from openmhs.cerebellum.perception import analyze_scene
        self._last_frame = frame
        self._vision_seq += 1
        self._vision_cache = analyze_scene(
            frame, {"x": self.x, "y": self.y, "yaw": self.yaw})
        self._vision_cache["at"] = time.monotonic()
        self._vision_cache["seq"] = self._vision_seq

    def latest_frame(self) -> Optional[bytes]:
        """Most recent camera JPEG (from the perception loop), if any."""
        return self._last_frame

    # -- sensors ----------------------------------------------------------------

    def _obstacle_distance(self) -> float:
        """Forward distance to the nearest obstacle in front of the duck (m).

        The pickable object is deliberately *not* an obstacle — the reflex
        guard exists to stop collisions, and the ball is the thing we're
        allowed (expected) to approach."""
        best = 4.0  # ToF max range
        fx, fy = math.cos(self.yaw), math.sin(self.yaw)
        for ox, oy, r in self.obstacles:
            rel_x, rel_y = ox - self.x, oy - self.y
            forward = rel_x * fx + rel_y * fy
            lateral = abs(-rel_x * fy + rel_y * fx)
            if forward > 0 and lateral <= r + 0.05:
                best = min(best, max(0.0, forward - r))
        return best

    def _tof_frame(self) -> Dict[str, Any]:
        dist = self._obstacle_distance()
        distance_mm: List[int] = []
        status: List[int] = []
        for row in range(8):
            for col in range(8):
                # cone model: centre zones see the obstacle, edges see far
                centre = abs(col - 3.5) + abs(row - 3.5)
                d = dist if centre <= 3.0 else min(4.0, dist + 0.5 * (centre - 3.0))
                if d >= 4.0:
                    distance_mm.append(0)
                    status.append(2)  # nothing in range
                else:
                    distance_mm.append(int(d * 1000))
                    status.append(0)  # valid range
        return {"seq": self._tof_seq,
                "at_us": int((time.monotonic() - self.start_time) * 1e6),
                "rows": 8, "cols": 8,
                "distance_mm": distance_mm, "status": status}

    def render_camera_frame(self) -> bytes:
        """Procedural duck-eye view: sky, ground, obstacles, target ball."""
        if not HAS_PIL:
            raise NdjsonRpcError(-32000, "camera unavailable (PIL missing)")
        w, h = self.CAMERA_W, self.CAMERA_H
        img = Image.new("RGB", (w, h))
        draw = ImageDraw.Draw(img)
        horizon = int(h * 0.45)
        # sky gradient
        for yy in range(horizon):
            t = yy / max(1, horizon)
            draw.line([(0, yy), (w, yy)],
                      fill=(int(135 + 60 * t), int(190 + 40 * t), 235))
        # ground gradient
        for yy in range(horizon, h):
            t = (yy - horizon) / max(1, h - horizon)
            draw.line([(0, yy), (w, yy)],
                      fill=(int(90 + 40 * t), int(150 + 40 * t), int(80 + 30 * t)))
        focal = (w / 2.0) / math.tan(self.CAMERA_HFOV / 2.0)

        def project(wx: float, wy: float, radius: float, color: Tuple[int, int, int],
                    height: float = 0.0) -> None:
            rel_x, rel_y = wx - self.x, wy - self.y
            fwd = rel_x * math.cos(self.yaw) + rel_y * math.sin(self.yaw)
            lat = -rel_x * math.sin(self.yaw) + rel_y * math.cos(self.yaw)
            if fwd <= 0.05:
                return
            bearing = math.atan2(lat, fwd)
            if abs(bearing) > self.CAMERA_HFOV / 2.0:
                return
            # pinhole: left-of-axis (+bearing) lands on the image's left half
            cx = w / 2.0 - math.tan(bearing) * focal
            size = min(w * 2.0, focal * radius / fwd)
            # ground objects sit TRUNK_HEIGHT below the trunk origin
            cy = horizon + focal * (self.TRUNK_HEIGHT - height) / fwd
            draw.ellipse([cx - size, cy - size, cx + size, cy + size], fill=color)

        for ox, oy, r in self.obstacles:
            project(ox, oy, r, (200, 60, 50), height=r)
        if self.object is not None and not self.object["picked"]:
            project(self.object["x"], self.object["y"], 0.05, (255, 220, 40))

        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=70)
        return buf.getvalue()


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


@register_driver
class MicroduckDriver(Driver):
    """Driver for Microduck robots (mock or real NDJSON endpoint)."""

    DRIVER_NAME = "microduck"
    SUPPORTED_DEVICES = ["microduck", "biped_robot", "duck"]

    def __init__(self, config: DriverConfig):
        super().__init__(config)

    async def connect(self) -> bool:
        params = self.config.connection_params
        device_id = params.get("device_id", "duck_001")
        server = None
        port = params.get("port")
        if params.get("mock", port is None):
            server = MockMicroduckServer()
        self._device = MicroduckDevice(
            device_id=device_id,
            host=params.get("host", "127.0.0.1"),
            port=port,
            server=server,
        )
        result = await self._device.connect()
        self._connected = result
        return result
