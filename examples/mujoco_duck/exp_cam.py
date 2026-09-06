"""Duck-eye free camera test: place free camera at head site, look forward."""
import tempfile
from pathlib import Path

import numpy as np
import mujoco
from PIL import Image

STAGE = Path(tempfile.gettempdir()) / "openmhs_mujoco_duck"
model = mujoco.MjModel.from_xml_path(str(STAGE / "robot" / "scene_openmhs.xml"))
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)

site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "head_camera")
trunk_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "trunk_base")

renderer = mujoco.Renderer(model, height=240, width=320)
cam = mujoco.MjvCamera()
cam.type = mujoco.mjtCamera.mjCAMERA_FREE

head_pos = data.site_xpos[site_id].copy()
trunk_mat = data.xmat[trunk_bid].reshape(3, 3)
fwd = trunk_mat[:, 0]  # body X in world
yaw = np.degrees(np.arctan2(fwd[1], fwd[0]))

for name, (dist, elev, ahead) in {
    "eye_a": (0.001, -10, 0.30),
    "eye_b": (0.001, 0, 0.30),
    "eye_c": (0.05, -15, 0.25),
}.items():
    cam.lookat = head_pos + fwd * ahead
    cam.azimuth = yaw
    cam.elevation = elev
    cam.distance = dist
    renderer.update_scene(data, camera=cam)
    Image.fromarray(renderer.render()).save(str(STAGE / f"free_{name}.png"))
    print(name, "lookat", cam.lookat.round(3), "az", yaw)
print("done")
