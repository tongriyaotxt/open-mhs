"""Experiment: walk longer, log velocity; try head-camera orientations."""
import shutil, tempfile
from pathlib import Path

import numpy as np
import mujoco
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
STAGE = Path(tempfile.gettempdir()) / "openmhs_mujoco_duck"
model = mujoco.MjModel.from_xml_path(str(STAGE / "robot" / "scene_openmhs.xml"))
model.opt.timestep = 0.005
data = mujoco.MjData(model)

DEFAULT_POSE = np.array([
    0.0, -0.0873, -0.4579, -0.0049, 0.4530,
    0.3491, 0.3491, 0.0, 0.0,
    0.0, 0.0873, 0.4579, 0.0049, -0.4530,
], dtype=np.float32)

sess = ort.InferenceSession(str(STAGE / "policies" / "alpha_walking.onnx"))
trunk_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "trunk_base_freejoint")
qadr = int(model.jnt_qposadr[trunk_jid])
joint_qpos_idx = [int(model.jnt_qposadr[model.actuator_trnid[i, 0]]) for i in range(model.nu)]
joint_qvel_idx = [int(model.jnt_dofadr[model.actuator_trnid[i, 0]]) for i in range(model.nu)]
trunk_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "trunk_base")
gyro_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_ang_vel")
cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "head_camera")

data.qpos[qadr:qadr + 7] = [0, 0, 0.125, 1, 0, 0, 0]
for i, qi in enumerate(joint_qpos_idx):
    data.qpos[qi] = DEFAULT_POSE[i]
data.ctrl[:] = DEFAULT_POSE
mujoco.mj_forward(model, data)

def quat_rot_inv(q, v):
    w = q[0]; xyz = q[1:4]
    t = np.cross(xyz, v) * 2
    return v - w * t + np.cross(xyz, t)

last_action = np.zeros(model.nu, dtype=np.float32)

def obs(cmd):
    gyro = data.sensordata[model.sensor_adr[gyro_id]:model.sensor_adr[gyro_id] + 3]
    grav = quat_rot_inv(data.xquat[trunk_bid].copy(), np.array([0, 0, -1.0]))
    jpos = data.qpos[joint_qpos_idx] - DEFAULT_POSE
    jvel = data.qvel[joint_qvel_idx]
    return np.concatenate([gyro, grav, jpos, jvel, last_action, cmd]).astype(np.float32)

cmd = np.zeros(13, dtype=np.float32)
cmd[0] = 0.25
prev_x, prev_t = 0.0, 0.0
while data.time < 10.0:
    a = sess.run(None, {sess.get_inputs()[0].name: obs(cmd).reshape(1, -1)})[0].squeeze(0)
    last_action = a.astype(np.float32)
    data.ctrl[:] = DEFAULT_POSE + last_action
    for _ in range(4):
        mujoco.mj_step(model, data)
    if abs(data.time % 1.0) < 0.011:
        vx = (data.qpos[qadr] - prev_x) / max(1e-6, data.time - prev_t)
        print(f"t={data.time:4.1f} x={data.qpos[qadr]:+.3f} y={data.qpos[qadr+1]:+.3f} z={data.qpos[qadr+2]:.3f} vx_avg={vx:+.3f}")
        prev_x, prev_t = float(data.qpos[qadr]), float(data.time)

# camera orientation experiments
renderer = mujoco.Renderer(model, height=240, width=320)
from PIL import Image
import itertools
def quat_mul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2])
base = model.cam_quat[cam_id].copy()
rots = {"orig": [1,0,0,0], "y180": [0,0,1,0], "x90": [0.7071,0.7071,0,0],
        "x-90": [0.7071,-0.7071,0,0], "z180": [0,0,0,1]}
for name, r in rots.items():
    model.cam_quat[cam_id] = quat_mul(base, np.array(r))
    renderer.update_scene(data, camera=cam_id)
    Image.fromarray(renderer.render()).save(str(STAGE / f"cam_{name}.png"))
print("cam experiments saved")
