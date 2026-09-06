"""MuJoCo physics backend for the Microduck mock server.

Same duck-ipc-proto JSON-RPC server as `MockMicroduckServer` (same class
interface: `port`, `set_object`, `add_obstacle`, `object_picked`, `start`),
but the duck is simulated by *real physics*: MuJoCo steps the official
microduck MJCF at 200 Hz while the official ONNX policies
(`alpha_walking`, `alpha_ground_pick` from
huggingface.co/pollen-robotics/microduck-policies) close the loop at 50 Hz —
the exact sim2real stack the robot ships with.

Assets are staged into an ASCII-only temp dir because MuJoCo cannot open
XML files under non-ASCII (e.g. CJK) paths.

- `robot.move` intents become the walking policy's 13D command twist.
- `robot.head` intents become the head command slots (new_cmd_obs layout).
- `robot.do ground_pick` runs the phase-encoded pick policy (~2.8 s); the
  ball is then pinned to the beak (kinematic attach) if it was in reach.
- Odometry is the true trunk pose; `fallen` is detected from the trunk
  up-axis; the camera is a duck-eye free camera at the head site; ToF stays
  the analytic model (driven by the true pose).
"""

from __future__ import annotations

import asyncio
import io
import math
import pickle
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from openmhs.adapters.robots.microduck import (
    MAX_VX, MAX_VY, MAX_VYAW, MockMicroduckServer,
)

try:
    import mujoco
    import mujoco.viewer
    import onnxruntime as ort
    HAS_MUJOCO = True
except ImportError:  # pragma: no cover
    HAS_MUJOCO = False

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:  # pragma: no cover
    HAS_PIL = False

# Reference pose the policies were trained with (STAND2, see infer_policy.py).
DEFAULT_POSE = np.array([
    0.0,      # left_hip_yaw
    -0.0873,  # left_hip_roll
    -0.4579,  # left_hip_pitch
    -0.0049,  # left_knee
    0.4530,   # left_ankle
    0.3491,   # neck_pitch
    0.3491,   # head_pitch
    0.0,      # head_yaw
    0.0,      # head_roll
    0.0,      # right_hip_yaw
    0.0873,   # right_hip_roll
    0.4579,   # right_hip_pitch
    0.0049,   # right_knee
    -0.4530,  # right_ankle
], dtype=np.float32)

# Walking-policy command limits (training ranges, see infer_policy.py main()).
POLICY_MAX_VX = 0.3
POLICY_MAX_VY = 0.2
POLICY_MAX_VYAW = 1.5
HEAD_CMD_MAX = 1.4

PICK_PERIOD_S = 4.0     # ground_pick phase period (manifest: period_s)
PICK_END_PHASE = 0.7    # manifest: end_phase -> one cycle ≈ 2.8 s
TRUNK_START_Z = 0.125


def _stage_assets(src: Path) -> Path:
    """Copy assets to an ASCII-only dir; MuJoCo rejects non-ASCII paths."""
    dst = Path(tempfile.gettempdir()) / "openmhs_mujoco_duck"
    src_resolved = src.resolve()
    if dst.resolve() == src_resolved:
        return src  # already ASCII-safe
    marker = dst / ".src"
    if not (marker.exists() and marker.read_text() == str(src_resolved)):
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(src_resolved, dst)
        marker.write_text(str(src_resolved))
    return dst


def _quat_rotate_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    w = q[0]
    xyz = q[1:4]
    t = np.cross(xyz, v) * 2.0
    return v - w * t + np.cross(xyz, t)


def _yaw_of_quat(qw: float, qx: float, qy: float, qz: float) -> float:
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


class MujocoMicroduckServer(MockMicroduckServer):
    """MockMicroduckServer protocol with a MuJoCo + ONNX physics core."""

    def __init__(self, assets_dir: Any, walking_onnx: str = "alpha_walking.onnx",
                 ground_pick_onnx: str = "alpha_ground_pick.onnx",
                 viewer: bool = False, record_video: bool = False,
                 video_path: Optional[str] = None, video_hz: float = 2.0,
                 deadman_s: float = 0.5, loop_hz: float = 50.0):
        if not HAS_MUJOCO:
            raise ImportError("mujoco and onnxruntime are required")
        super().__init__(deadman_s=deadman_s, loop_hz=loop_hz)
        self.assets_dir = _stage_assets(Path(assets_dir))
        self._walking_path = str(self.assets_dir / "policies" / walking_onnx)
        self._pick_path = (str(self.assets_dir / "policies" / ground_pick_onnx)
                           if ground_pick_onnx else None)
        self._want_viewer = viewer
        self._record_video = record_video
        self._video_period = 1.0 / max(0.1, video_hz)

        # --- MuJoCo model ---
        xml = self.assets_dir / "robot" / "scene_openmhs.xml"
        self.model = mujoco.MjModel.from_xml_path(str(xml))
        self.model.opt.timestep = 0.005
        self.decimation = 4  # 200 Hz physics / 50 Hz control
        self.data = mujoco.MjData(self.model)

        m = self.model
        self._trunk_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT,
                                            "trunk_base_freejoint")
        self._qpos_adr = int(m.jnt_qposadr[self._trunk_jid])
        self._trunk_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "trunk_base")
        self._gyro_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "imu_ang_vel")
        self._gyro_adr = int(m.sensor_adr[self._gyro_id])
        self._head_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "head_camera")
        self._mouth_site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "mouth_tip")
        self._ball_jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "ball_free")
        self._ball_qpos_adr = int(m.jnt_qposadr[self._ball_jid])
        self._ball_qvel_adr = int(m.jnt_dofadr[self._ball_jid])
        self._ball_geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "ball_geom")
        self._obstacle_body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY,
                                                "openmhs_obstacle")
        self._joint_qpos_idx = [int(m.jnt_qposadr[m.actuator_trnid[i, 0]])
                                for i in range(m.nu)]
        self._joint_qvel_idx = [int(m.jnt_dofadr[m.actuator_trnid[i, 0]])
                                for i in range(m.nu)]
        self._default_pose = DEFAULT_POSE[:m.nu]

        # --- policies ---
        self._walk_sess = ort.InferenceSession(self._walking_path)
        self._walk_in = self._walk_sess.get_inputs()[0].name
        self._pick_sess = (ort.InferenceSession(self._pick_path)
                           if self._pick_path else None)
        self._pick_in = (self._pick_sess.get_inputs()[0].name
                         if self._pick_sess else None)

        self._last_action = np.zeros(m.nu, dtype=np.float32)
        self._pick_active = False
        self._pick_phase = 0.0
        self._pick_attach = False

        # --- rendering ---
        self._renderer: Optional[Any] = None
        self._vision_renderer: Optional[Any] = None  # small, for perception
        self._viewer: Optional[Any] = None
        self.video_frames: List[bytes] = []  # JPEG, third-person chase cam
        self._video_pkl = (Path(video_path) if video_path else
                           Path(tempfile.gettempdir()) /
                           "openmhs_mujoco_video.frames.pkl")

    # -- scene hooks (called before start()) ----------------------------------

    def _apply_scene(self) -> None:
        if self.obstacles and self._obstacle_body >= 0:
            ox, oy, _r = self.obstacles[0]
            self.model.body_pos[self._obstacle_body][0] = ox
            self.model.body_pos[self._obstacle_body][1] = oy
        if self.object is not None:
            a = self._ball_qpos_adr
            self.data.qpos[a:a + 7] = [self.object["x"], self.object["y"],
                                       0.05, 1, 0, 0, 0]

    # -- lifecycle -------------------------------------------------------------

    async def start(self, host: str = "127.0.0.1", port: int = 0) -> None:
        # initial pose (see infer_policy.py main())
        a = self._qpos_adr
        self.data.qpos[a:a + 7] = [0, 0, TRUNK_START_Z, 1, 0, 0, 0]
        for i, qi in enumerate(self._joint_qpos_idx):
            self.data.qpos[qi] = self._default_pose[i]
        self.data.ctrl[:] = self._default_pose
        self._apply_scene()
        mujoco.mj_forward(self.model, self.data)
        self._renderer = mujoco.Renderer(self.model, height=240, width=320)
        self._vision_renderer = mujoco.Renderer(self.model, height=120, width=160)
        if self._want_viewer:
            self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
        await super().start(host, port)

    async def stop(self) -> None:
        await super().stop()
        if self._record_video:
            self._dump_video()
        if self._viewer is not None:
            try:
                self._viewer.close()
            except Exception:
                pass
            self._viewer = None
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:
                pass
            self._renderer = None
        if self._vision_renderer is not None:
            try:
                self._vision_renderer.close()
            except Exception:
                pass
            self._vision_renderer = None

    # -- protocol overrides ------------------------------------------------------

    async def _dispatch(self, writer, msg):
        method = msg.get("method", "")
        params = msg.get("params") or {}
        msg_id = msg.get("id")
        if method == "robot.do" and params.get("skill") == "ground_pick":
            if self._pick_sess is None:
                await self._reply(writer, msg_id, {
                    "accepted": False, "reason": "no ground_pick policy"})
                return
            dist = math.inf
            if self.object is not None:
                dist = math.hypot(self.object["x"] - self.x,
                                  self.object["y"] - self.y)
            if self.object is not None and self.object.get("picked"):
                await self._reply(writer, msg_id, {
                    "accepted": False, "reason": "object already picked"})
            elif dist > self.PICK_REACH:
                await self._reply(writer, msg_id, {
                    "accepted": False,
                    "reason": f"nothing in reach ({dist:.2f} m)"})
            elif self._pick_active:
                await self._reply(writer, msg_id, {
                    "accepted": False, "reason": "ground_pick in progress"})
            else:
                self._pick_active = True
                self._pick_phase = 0.0
                await self._reply(writer, msg_id, {"accepted": True})
            return
        if method == "robot.init" and self.fallen:
            # stand the duck back up at its current (x, y)
            a = self._qpos_adr
            self.data.qpos[a + 2] = TRUNK_START_Z
            yaw = self.yaw
            self.data.qpos[a + 3:a + 7] = [math.cos(yaw / 2), 0, 0,
                                           math.sin(yaw / 2)]
            for i, qi in enumerate(self._joint_qpos_idx):
                self.data.qpos[qi] = self._default_pose[i]
            self.data.qvel[:] = 0.0
            self.data.ctrl[:] = self._default_pose
            mujoco.mj_forward(self.model, self.data)
        await super()._dispatch(writer, msg)

    # -- physics -----------------------------------------------------------------

    def _obs(self, command: np.ndarray) -> np.ndarray:
        gyro = self.data.sensordata[self._gyro_adr:self._gyro_adr + 3]
        grav = _quat_rotate_inverse(self.data.xquat[self._trunk_bid].copy(),
                                    np.array([0.0, 0.0, -1.0]))
        jpos = self.data.qpos[self._joint_qpos_idx] - self._default_pose
        jvel = self.data.qvel[self._joint_qvel_idx]
        return np.concatenate([gyro, grav, jpos, jvel,
                               self._last_action, command]).astype(np.float32)

    def _trunk_state(self) -> None:
        a = self._qpos_adr
        self.x = float(self.data.qpos[a])
        self.y = float(self.data.qpos[a + 1])
        self.yaw = _yaw_of_quat(*self.data.qpos[a + 3:a + 7])
        # fallen: trunk up-axis tilts too far (or trunk too low)
        grav = _quat_rotate_inverse(self.data.xquat[self._trunk_bid].copy(),
                                    np.array([0.0, 0.0, -1.0]))
        if grav[2] > -0.45 or self.data.qpos[a + 2] < 0.055:
            self.fallen = True

    async def _physics_loop(self) -> None:
        dt = 1.0 / self.loop_hz
        state_period = 1.0 / 20.0
        tof_period = 1.0 / 10.0
        last_state = 0.0
        last_tof = 0.0
        last_video = 0.0
        last_dump = 0.0
        last_vision = 0.0
        tick = 0
        while self._running:
            t0 = time.monotonic()
            tick += 1

            # deadman: intents are continuous; when they stop, the duck stands
            if t0 - self.last_intent_at > self.deadman_s:
                self.requested = [0.0, 0.0, 0.0]

            # protocol-level clamps, reported like the real `limited_by`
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
            if not self.enabled or self.limp or self.fallen:
                vx = vy = vyaw = 0.0
            self.applied = [vx, vy, vyaw]

            # 13D unified command: twist + head pose + body pose
            cmd = np.zeros(13, dtype=np.float32)
            cmd[0] = float(np.clip(vx, -POLICY_MAX_VX, POLICY_MAX_VX))
            cmd[1] = float(np.clip(vy, -POLICY_MAX_VY, POLICY_MAX_VY))
            cmd[2] = float(np.clip(vyaw, -POLICY_MAX_VYAW, POLICY_MAX_VYAW))
            for i in range(4):
                cmd[3 + i] = float(np.clip(self.head_target[i],
                                           -HEAD_CMD_MAX, HEAD_CMD_MAX))

            # ground_pick episode: phase encoding owns the twist slots
            if self._pick_active:
                self._pick_phase += dt / PICK_PERIOD_S
                if self._pick_phase >= PICK_END_PHASE:
                    self._pick_active = False
                    if (self.object is not None
                            and not self.object.get("picked", False)):
                        self.object["picked"] = True
                        self._pick_attach = True
                        self.model.geom_contype[self._ball_geom] = 0
                        self.model.geom_conaffinity[self._ball_geom] = 0
                else:
                    cmd[0] = math.cos(2 * math.pi * self._pick_phase)
                    cmd[1] = math.sin(2 * math.pi * self._pick_phase)
                    cmd[2] = 0.0

            # policy inference + physics
            if self._pick_active and self._pick_sess is not None:
                sess, iname = self._pick_sess, self._pick_in
            else:
                sess, iname = self._walk_sess, self._walk_in
            action = sess.run(None, {iname: self._obs(cmd).reshape(1, -1)})[0]
            self._last_action = action.squeeze(0).astype(np.float32)
            self.data.ctrl[:] = self._default_pose + self._last_action
            for _ in range(self.decimation):
                mujoco.mj_step(self.model, self.data)

            # ball pinned to the beak once picked
            if self._pick_attach and self._mouth_site >= 0:
                a = self._ball_qpos_adr
                v = self._ball_qvel_adr
                mouth = self.data.site_xpos[self._mouth_site]
                self.data.qpos[a:a + 7] = [mouth[0], mouth[1], mouth[2],
                                           1, 0, 0, 0]
                self.data.qvel[v:v + 6] = 0.0

            self._trunk_state()
            # logical object position follows the physical ball (it can be
            # nudged by the duck's feet) so reach checks stay honest
            if self.object is not None and not self.object.get("picked"):
                b = self._ball_qpos_adr
                self.object["x"] = float(self.data.qpos[b])
                self.object["y"] = float(self.data.qpos[b + 1])
            self.head = list(self.head_target)
            load = math.hypot(vx, vy)
            self.battery_volts = max(6.0, self.battery_volts
                                     - dt * (0.0002 + 0.001 * load))

            if t0 - last_state >= state_period and self._state_subs:
                self._seq += 1
                await self._broadcast(self._state_subs, "robot.state",
                                      self._state_frame())
                last_state = t0
            if t0 - last_tof >= tof_period and self._tof_subs:
                self._tof_seq += 1
                await self._broadcast(self._tof_subs, "tof.frame",
                                      self._tof_frame())
                last_tof = t0

            if self._viewer is not None and tick % 3 == 0:
                if self._viewer.is_running():
                    self._viewer.sync()
            if self._record_video and t0 - last_video >= self._video_period:
                self.video_frames.append(self._render_third_person())
                last_video = t0
            if t0 - last_vision >= self.vision_period_s:
                self._update_vision()
                last_vision = t0
            if self._record_video and t0 - last_dump >= 2.0:
                await asyncio.get_running_loop().run_in_executor(
                    None, self._dump_video)
                last_dump = t0

            elapsed = time.monotonic() - t0
            await asyncio.sleep(max(0.001, dt - elapsed))

    # -- rendering -----------------------------------------------------------------

    def _render_third_person(self) -> bytes:
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        fwd = np.array([math.cos(self.yaw), math.sin(self.yaw), 0.0])
        cam.lookat = np.array([self.x, self.y, 0.12])
        cam.azimuth = math.degrees(self.yaw) + 130.0
        cam.elevation = -18.0
        cam.distance = 0.85
        self._renderer.update_scene(self.data, camera=cam)
        img = Image.fromarray(self._renderer.render())
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=70)
        return buf.getvalue()

    def _duck_eye_camera(self) -> Any:
        import numpy as _np
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        head_pos = self.data.site_xpos[self._head_site].copy()
        trunk_mat = self.data.xmat[self._trunk_bid].reshape(3, 3)
        fwd = trunk_mat[:, 0]
        # camera sits exactly at the head site and aims at the floor 0.4 m
        # ahead — depression adapts with head height, so the ball stays in
        # view from point-blank to across the room
        lookat = head_pos + fwd * 0.4
        lookat[2] = 0.05
        d = lookat - head_pos
        dist = float(_np.linalg.norm(d))
        cam.lookat = lookat
        cam.azimuth = math.degrees(math.atan2(d[1], d[0]))
        cam.elevation = math.degrees(math.asin(d[2] / dist))
        cam.distance = dist
        return cam

    def _update_vision(self) -> None:
        """Perception at reduced resolution to keep the physics loop fast."""
        try:
            self._vision_renderer.update_scene(
                self.data, camera=self._duck_eye_camera())
            img = Image.fromarray(self._vision_renderer.render())
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=70)
            self._store_vision(buf.getvalue())
        except Exception:
            pass

    def render_camera_frame(self) -> bytes:
        """Duck-eye view from the head site (overrides the PIL mock)."""
        self._renderer.update_scene(self.data, camera=self._duck_eye_camera())
        img = Image.fromarray(self._renderer.render())
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=70)
        frame = buf.getvalue()
        self._last_frame = frame
        return frame

    def _dump_video(self) -> None:
        try:
            self._video_pkl.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._video_pkl.with_suffix(".tmp")
            with open(tmp, "wb") as f:
                pickle.dump({"frames": self.video_frames,
                             "picked": self.object_picked}, f)
            tmp.replace(self._video_pkl)
        except Exception:
            pass
