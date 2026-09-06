# MuJoCo duck assets

Third-party assets enabling the full-physics Microduck simulation:

- `robot/` — MJCF model + STL meshes, from
  [pollen-robotics/microduck_rl](https://github.com/pollen-robotics/microduck_rl)
  (`src/mjlab_microduck/robot/microduck/`), Apache-2.0.
  `scene_openmhs.xml` is our own scene (floor + ball + obstacle) on top.
  `infer_policy.py` (same repo, Apache-2.0) is kept as the reference for the
  policy observation/action layout.
- `policies/` — official ONNX RL policies (`alpha_walking`,
  `alpha_ground_pick`) from
  [pollen-robotics/microduck-policies](https://huggingface.co/pollen-robotics/microduck-policies),
  Apache-2.0.

Used by `openmhs.adapters.robots.microduck_mujoco.MujocoMicroduckServer`.
If this directory is missing, re-download:

```bash
# robot model + meshes
curl -L https://codeload.github.com/pollen-robotics/microduck_rl/tar.gz/refs/heads/main -o /tmp/rl.tar.gz
tar xzf /tmp/rl.tar.gz -C /tmp
cp -r /tmp/microduck_rl-main/src/mjlab_microduck/robot/microduck robot
cp /tmp/microduck_rl-main/scripts/infer_policy.py .

# policies (or https://huggingface.co/... where reachable)
curl -L https://hf-mirror.com/pollen-robotics/microduck-policies/resolve/main/alpha_walking.onnx -o policies/alpha_walking.onnx
curl -L https://hf-mirror.com/pollen-robotics/microduck-policies/resolve/main/alpha_ground_pick.onnx -o policies/alpha_ground_pick.onnx
```
