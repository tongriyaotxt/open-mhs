"""Smoke test: load duck scene, run walking policy 3 s, offscreen-render."""
import shutil, sys, tempfile, time
from pathlib import Path

import numpy as np
import mujoco
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
# MuJoCo cannot open XML under non-ASCII paths -> stage assets in %TEMP%.
STAGE = Path(tempfile.gettempdir()) / "openmhs_mujoco_duck"
shutil.rmtree(STAGE, ignore_errors=True)
shutil.copytree(HERE, STAGE)
model = mujoco.MjModel.from_xml_path(str(STAGE / "robot" / "scene_openmhs.xml"))
model.opt.timestep = 0.005
data = mujoco.MjData(model)

DEFAULT_POSE = np.array([
    0.0, -0.0873, -0.4579, -0.0049, 0.4530,
    0.3491, 0.3491, 0.0, 0.0,
    0.0, 0.0873, 0.4579, 0.0049, -0.4530,
], dtype=np.float32)

sess = ort.InferenceSession(str(STAGE / "policies" / "alpha_walking.onnx"))
print("onnx in:", sess.get_inputs()[0].name, sess.get_inputs()[0].shape,
      "out:", sess.get_outputs()[0].shape)

trunk_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "trunk_base_freejoint")
qadr = int(model.jnt_qposadr[trunk_jid])
joint_qpos_idx = [int(model.jnt_qposadr[model.actuator_trnid[i, 0]]) for i in range(model.nu)]
joint_qvel_idx = [int(model.jnt_dofadr[model.actuator_trnid[i, 0]]) for i in range(model.nu)]
trunk_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "trunk_base")
gyro_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_ang_vel")
ball_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "ball_free")
cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "head_camera")
print("nu:", model.nu, "trunk qpos adr:", qadr, "ball jid:", ball_jid, "cam:", cam_id)

# init pose
data.qpos[qadr:qadr + 7] = [0, 0, 0.125, 1, 0, 0, 0]
for i, qi in enumerate(joint_qpos_idx):
    data.qpos[qi] = DEFAULT_POSE[i]
data.ctrl[:] = DEFAULT_POSE
mujoco.mj_forward(model, data)

def quat_rot_inv(q, v):
    w = q[0]; xyz = q[1:4]
    t = np.cross(xyz, v) * 2
    return v - w * t + np.cross(xyz, t)

def obs(cmd):
    gyro = data.sensordata[model.sensor_adr[gyro_id]:model.sensor_adr[gyro_id] + 3]
    grav = quat_rot_inv(data.xquat[trunk_bid].copy(), np.array([0, 0, -1.0]))
    jpos = data.qpos[joint_qpos_idx] - DEFAULT_POSE
    jvel = data.qvel[joint_qvel_idx]
    return np.concatenate([gyro, grav, jpos, jvel, last_action, cmd]).astype(np.float32)

last_action = np.zeros(model.nu, dtype=np.float32)
renderer = mujoco.Renderer(model, height=240, width=320)

t0 = time.time()
cmd = np.zeros(13, dtype=np.float32)
cmd[0] = 0.15  # walk forward 0.15 m/s
steps = 0
while data.time < 3.0:
    a = sess.run(None, {sess.get_inputs()[0].name: obs(cmd).reshape(1, -1)})[0].squeeze(0)
    last_action = a.astype(np.float32)
    data.ctrl[:] = DEFAULT_POSE + last_action
    for _ in range(4):
        mujoco.mj_step(model, data)
    steps += 1
    if steps % 10 == 0:
        renderer.update_scene(data, camera=cam_id)
        frame = renderer.render()

print(f"sim 3.0 s done, wall {time.time()-t0:.2f}s, trunk x={data.qpos[qadr]:.3f} y={data.qpos[qadr+1]:.3f} z={data.qpos[qadr+2]:.3f}")
from PIL import Image
Image.fromarray(frame).save(str(STAGE / "smoke_camera.png"))
renderer.update_scene(data)  # free camera
Image.fromarray(renderer.render()).save(str(STAGE / "smoke_free.png"))
print("frames saved to", STAGE)
