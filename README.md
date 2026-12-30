# SO-101 for Isaac Lab and IsaacLab-Arena

[![Artefacts CI: natural_gamepad](https://app.artefacts.com/api/artefacts/isaaclab-so101/badges/natural_gamepad.png)](https://app.artefacts.com/artefacts/isaaclab-so101) [![Artefacts CI: joint_sweep](https://app.artefacts.com/api/artefacts/isaaclab-so101/badges/joint_sweep.png)](https://app.artefacts.com/artefacts/isaaclab-so101) [![Artefacts CI: reachability](https://app.artefacts.com/api/artefacts/isaaclab-so101/badges/reachability.png)](https://app.artefacts.com/artefacts/isaaclab-so101)

The [SO-101](https://github.com/TheRobotStudio/SO-ARM100) arm for [Isaac Lab](https://isaac-sim.github.io/IsaacLab/)
and [IsaacLab-Arena](https://github.com/isaac-sim/IsaacLab-Arena): robot configs, Arena embodiments, teleop devices,
LeRobot dataset recording and a cuRobo planning config.

> 🚧 **Under development.** Tested against IsaacLab-Arena v0.4.0 (0170057, the head of `release/0.4.0` since
> 2026-12-11), pinned in
> [`examples/arena/setup.sh`](https://github.com/art-e-fact/isaaclab-so101/blob/main/examples/arena/setup.sh), and
> against Isaac Lab 3.0.0 on its own, pinned in
> [`examples/isaaclab/pyproject.toml`](https://github.com/art-e-fact/isaaclab-so101/blob/main/examples/isaaclab/pyproject.toml).
> Every tested combination is under [Compatibility](#compatibility). A community package, not affiliated with or
> endorsed by NVIDIA.

![The SO-101 in Isaac Sim, reaching for a cube on a table](https://github.com/user-attachments/assets/34f830f5-8955-47f8-ba60-1b45eedd32e9)

## Highlights

- **Four Arena embodiments.** Absolute or relative joint targets, differential IK, or absolute TCP poses, with a wrist
  camera, a third-person camera and Franka-style end-effector observations.
- **Plain Isaac Lab configs.** `SO101_CFG` drops into an Isaac Lab scene or task, no Arena needed.
- **Teleop made for a 5-DOF arm.** A gamepad layout that drives the gripper in the arm's own coordinates and asks only
  for poses the arm can reach. Also a physical leader arm, the keyboard and a SpaceMouse.
- **LeRobot datasets.** Record rollouts straight into a LeRobot v3 dataset, with a video per camera.
- **cuRobo planning.** A cuRobo 0.8 config and URDF that plan for the point between the jaw tips.
- **No dependencies of its own.** Isaac Sim, Isaac Lab and Arena come from your environment, and the robot's constants
  import without them.

## Demos

| Demo | What it shows |
|------|---------------|
| [**Arena**](https://github.com/art-e-fact/isaaclab-so101/blob/main/examples/arena/README.md) | The arm on a table in Arena's lift task: teleoperate it, record demonstrations, or smoke-test every embodiment headless. One `source ./setup.sh` installs Isaac Sim, Isaac Lab and Arena at the tested commit. |
| [**Isaac Lab**](https://github.com/art-e-fact/isaaclab-so101/blob/main/examples/isaaclab/README.md) | Plain Isaac Lab, no Arena: sweep the joints, and train a reach policy with Isaac Lab's own `isaaclab train`. One `uv sync` installs Isaac Sim and Isaac Lab. |
| [**Shape sorting**](https://github.com/art-e-fact/arena-shape-sorting/) | A full Arena environment in its own repository: a procedurally generated shape-sorting task, demonstrations scripted with cuRobo, LeRobot datasets, and policy training and evaluation. |

## Contents

- [Install](#install)
- [Quick start](#quick-start)
  - [Arena](#arena)
  - [Isaac Lab without Arena](#isaac-lab-without-arena)
  - [Constants without Isaac Sim](#constants-without-isaac-sim)
- [Embodiments](#embodiments)
- [Cameras](#cameras)
- [Colour](#colour)
- [Teleoperation](#teleoperation)
  - [Natural gamepad layout](#natural-gamepad-layout)
  - [Leader arm](#leader-arm)
- [Recording LeRobot datasets](#recording-lerobot-datasets)
- [cuRobo planning assets](#curobo-planning-assets)
- [Compatibility](#compatibility)
- [Development](#development)
- [Acknowledgments](#acknowledgments)
- [License](#license)

## Install

Install [IsaacLab-Arena](https://isaac-sim.github.io/IsaacLab-Arena/release/0.4.0/pages/quickstart/installation.html)
0.4.0 or later first, or only [Isaac Lab](https://isaac-sim.github.io/IsaacLab/) for the
[plain Isaac Lab configs](#isaac-lab-without-arena).
Requires Python 3.12 (same as Arena).

```bash
uv add isaaclab-so101
# optional extras: `lerobot` (LeRobot dataset recorder), `leader` (physical leader arm teleop)
uv add "isaaclab-so101[lerobot,leader]"
# or with pip, e.g. inside the Isaac Sim Python
python -m pip install "isaaclab-so101[lerobot,leader]"
# unreleased changes, from git
uv add "isaaclab-so101 @ git+https://github.com/art-e-fact/isaaclab-so101.git"
```

The base package has no Python dependencies; Isaac Sim, Isaac Lab and Arena come from your environment. The extras
pin `lerobot>=0.6.1,<0.7`. If a lerobot upgrade would replace Isaac Sim's `torch`, install with a constraints file
that pins your Isaac Sim `torch`/`torchvision`.

`isaaclab-so101` was `arena-so101` before its first release. Installing it does not remove `arena-so101`, so
uninstall that from the same environment: `python -m pip uninstall arena-so101`.

No Isaac Sim yet? Each of the [demos](#demos) sets up the whole stack with one command.

## Quick start

### Arena

Installing the package is enough: it is an
[Arena plugin](https://isaac-sim.github.io/IsaacLab-Arena/release/0.4.0/pages/arena_in_your_repo/external_tasks_and_embodiments.html#arena-plugins).
On its first registry lookup, Arena imports the package's `isaaclab_arena.plugins` entry points, which register the
embodiments `so101_abs_joint`, `so101_rel_joint`, `so101_ik` and `so101_abs_ik`, the teleop devices `so101_leader` and
`so101_gamepad`, and the retargeters that pair devices with them, Arena's `keyboard` and `spacemouse` included. They
then work by name like Arena's own, for example as an environment spec's `embodiment.registry_name`:

```python
from isaaclab_arena.assets.registries import AssetRegistry

embodiment = AssetRegistry().get_asset_by_name("so101_abs_joint")(enable_cameras=True)
```

An environment of your own can be a plugin too, and Arena then finds it by name. The
[Arena demo](https://github.com/art-e-fact/isaaclab-so101/blob/main/examples/arena/README.md#your-own-environment) is a
minimal one.
[arena-shape-sorting](https://github.com/art-e-fact/arena-shape-sorting/blob/25ea6bfea43a5134570e924fb3cdacb663f59472/arena_envs/src/shape_sorting/shape_sorting_env.py#L131)
is a full one, from before Arena loaded plugins: it registers the SO-101 itself, with `arena_so101.register()` (this
package's old name), which is no longer needed. See the
[IsaacLab-Arena documentation](https://isaac-sim.github.io/IsaacLab-Arena/release/0.4.0/pages/concepts/embodiment/index.html)
for more about embodiments.

To edit a spec with the SO-101 and see its layout without Isaac Sim, use
[arena-composer](https://github.com/art-e-fact/arena-composer): a visual editor, headless renderer and MCP server for
Arena's specs.
[artefacts-arena-template](https://github.com/art-e-fact/artefacts-arena-template) sets up an Arena project with it in
one command.

### Isaac Lab without Arena

`isaaclab_so101.assets` imports only Isaac Lab. Like `isaaclab_assets`, import it after the simulation app starts:

```python
from isaaclab_so101.assets import SO101_CFG  # also SO101_HIGH_PD_CFG (for IK), SO101_WRIST_CAMERA_CFG

robot = SO101_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
```

The arm faces +X: `init_state` yaws its base 90°, so commands sampled in the base frame reach forward along -Y.
The [Isaac Lab demo](https://github.com/art-e-fact/isaaclab-so101/blob/main/examples/isaaclab/README.md) sweeps the
joints with the scene API and trains the arm in Isaac Lab's reach task. Tested with Isaac Lab 3.0.0 on PhysX;
Newton can't load the USD yet (see [Compatibility](#compatibility)).

### Constants without Isaac Sim

Joint names, limits, the home pose, Jaw open/close targets, the TCP offset, the pan axis and asset paths are plain
constants, importable anywhere:

```python
from isaaclab_so101 import (
    SIM_JOINT_NAMES, HOME_JOINT_POS, JAW_OPEN_RAD, TCP_OFFSET, PAN_AXIS_XY, USD_PATH,
)
```

`HOME_JOINT_POS` is read-only; pass `dict(HOME_JOINT_POS)` to configs. `CUROBO_ROBOT_YML` is the shipped cuRobo
config (see [cuRobo planning assets](#curobo-planning-assets)).

## Embodiments

| Name | Actions | Teleop devices |
|------|---------|----------------|
| `so101_abs_joint` | Absolute joint positions | `so101_leader` |
| `so101_rel_joint` | Relative joint positions, for policies | none |
| `so101_ik` | Relative SE(3) differential IK + binary Jaw | `keyboard`, `spacemouse`, `so101_gamepad` (Isaac Lab's SE(3) layout) |
| `so101_abs_ik` | Absolute TCP pose (position + quaternion, base frame) through the same IK + binary Jaw | `so101_gamepad` ([natural layout](#natural-gamepad-layout)) |

- **Observations** (`policy` group): `actions`, `joint_pos`, `joint_vel`, and for Franka parity `eef_pos` / `eef_quat`
  (the TCP in the robot base frame, what `FrankaMimicEnv`-style code reads) and `gripper_pos` (the Jaw angle).
- **Resets.** Every episode reset returns the arm to `init_state.joint_pos`: the home pose, or whatever you set with
  `set_joint_initial_pos`. Pass `reset_joint_noise=<rad>` to the constructor to add uniform noise to each joint.
- **Constructor options.** `initial_joint_pose={"Jaw": 0.5, ...}` overrides the home pose for spawning and resets.
  `color="#d0201f"` paints the arm (see [Colour](#colour)), `external_camera_view={"eye": ..., "target": ...}`
  aims the external camera, and `camera_objective={"diameter": ..., "length": ...}` enlarges the wrist camera's
  objective (both in [Cameras](#cameras)). Other keywords (`collision_mode`, `spawn_cfg_addon`) go to Arena's `EmbodimentBase`.
- **Gripper.** `get_gripper()` returns an Arena `ParallelJawGripper`: `get_jaw_gap_m` from the Jaw angle and the jaw
  geometry, `get_position_w` at the TCP.
- **Placement.** The arm faces +X. `set_initial_pose(Pose(position_xyz=...))` moves it and keeps it facing +X, and so
  do placement relations (`embodiment.add_relation(On(table))`); a `rotation_xyzw` turns it from there. (The USD's
  base link is yawed 90° to face +X; the embodiment composes that yaw into every pose Arena writes, so you never pass
  it yourself.)
- **IK and the TCP.** `so101_ik` is a 5-DOF arm: DLS tracks EE position and does best-effort orientation on the 6D
  pose command. The IK command and `ee_frame` target the TCP between the jaw tips (`TCP_OFFSET`: 10.2 cm along the
  jaws from the wrist-roll axis, in the `gripper` link frame), so rotations pivot about the tips and reach rewards
  measure to them. `so101_abs_ik` is the same IK fed absolute poses, `(x, y, z, qx, qy, qz, qw)` in the base frame,
  for devices that hold a target instead of streaming deltas.
- **Joints.** `Rotation`, `Pitch`, `Elbow`, `Wrist_Pitch`, `Wrist_Roll`, `Jaw`. The robot USD comes from the
  [Sim-to-Real-SO-101-Workshop](https://github.com/isaac-sim/Sim-to-Real-SO-101-Workshop).

## Cameras

`enable_cameras=True` (the Arena demo's `--enable_cameras`) adds two 640×480 RGB cameras, observed in the
`camera_obs` group as `camera_ego_rgb` and `external_camera_rgb`:

- `camera_ego`: the workshop's wrist camera on the gripper (`SO101_WRIST_CAMERA_CFG`).
- `external_camera`: a third-person view attached to the base link, so it moves with the robot. Aim it with
  `embodiment.set_external_camera_view(eye, target)`, or from a spec with the `external_camera_view` param, both
  relative to the robot base with the arm facing +X.
  The default is eye `(0.55, -0.6, 0.45)`, target `(0.12, 0, 0.1)`.

Both carry Arena's camera extrinsics and intrinsics variations. `isaaclab_so101.cameras.look_at_offset(eye, target)`
builds the `CameraCfg.OffsetCfg` for a camera of your own (points in the camera's parent frame).

### A larger wrist camera objective

The USD's wrist camera has an objective (lens barrel) 13 mm across that reaches 13.4 mm out from the camera board.
A real arm's camera may carry a larger one, which reaches things before the rest of the gripper does. The `camera_objective` param, in
metres, adds a collider cylinder of that size on the gripper, along the USD's lens axis from the board's front face
(`CAMERA_BOARD_FRONT`, `CAMERA_OBJECTIVE_AXIS`, 10.9 mm in front of the back of the printed mount):

```yaml
embodiment:                      # environment spec
  registry_name: so101_ik
  params:
    camera_objective: {diameter: 0.018, length: 0.020}
```

In Isaac Lab, spawn `with_camera_objective(SO101_CFG, 0.018, 0.020).replace(prim_path="{ENV_REGEX_NS}/Robot")`.
The cylinder covers the USD's own objective and only collides: it has the `guide` purpose of the USD's colliders, so
neither Kit nor the Warp renderer draws it, and the wrist camera's pose stays as it is. Its config spawns with
`spawn_so101`, which Arena's `prim_physics` spawn addons, taking a plain `UsdFileCfg` only, refuse.

## Colour

<img width="1920" height="1080" alt="so101_colour_grid" src="https://github.com/user-attachments/assets/576d9648-4bbf-4d7a-9b6b-dca2b2b21824" />

The arm's colour is the material of its 3D-printed parts, `PRINTED_MATERIAL` under the robot prim; the servos stay
dark. The SO-101 writes it at runtime through Isaac Lab's `VisualMaterial`, so Kit (RTX cameras and the viewport) and
the Newton Warp renderer show the same colour. A colour is `'#rrggbb'`, sRGB as a colour picker gives it, or
`(r, g, b)` in [0, 1], linear as Isaac Lab's material configs take it.

In Arena, a spec paints the arm with the embodiment's `color` param, and an Experiment draws a colour for each env at
every reset with the `color` variation, recorded per episode like any variation's draws:

```yaml
embodiment:                      # environment spec
  registry_name: so101_ik
  params:
    color: '#d0201f'
```

```yaml
variations:                      # Experiment Run
  so101_ik.color.enabled: true
  so101_ik.color.colors: ['#d0201f', '#202020', [0.9, 0.9, 0.9]]
```

In Isaac Lab, add `SO101_COLOR_CFG` to the scene after the robot (its `prim_path` assumes the robot at
`{ENV_REGEX_NS}/Robot`), then paint with an event term or, from an
evaluation loop, at once:

```python
from isaaclab_so101.assets import SO101_CFG, SO101_COLOR_CFG, color_event, write_color

class SceneCfg(InteractiveSceneCfg):
    robot = SO101_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    robot_color = SO101_COLOR_CFG

class EventCfg:
    paint = color_event(["#d0201f"], mode="startup")  # once; mode="reset" draws from the list at every reset

write_color(env.scene["robot_color"], "#202020")  # every env, or env_ids=...; only after sim.reset()
```

The robot's visuals are instanced, and Kit draws every instance with env_0's material: different colours in different
envs need the robot spawned with `make_uninstanceable=True`, as the `color` variation does. The Warp renderer colours
each env either way. Don't also edit the material through USD once the sim runs: Kit's next write then faults the
GPU. A viewer that opens the USD without running the env shows its own yellow: the colour is written only at runtime.

## Teleoperation

Each device pairs with the embodiments in the [table above](#embodiments). The
[Arena demo](https://github.com/art-e-fact/isaaclab-so101/blob/main/examples/arena/README.md#teleoperate) has the
command lines. A natural layout for the keyboard is planned.

### Natural gamepad layout

`so101_gamepad` with `so101_abs_ik`. The sticks drive the arm in its own coordinates; the gripper's heading, and its
lean when it must, take care of themselves.

| Input | Moves |
|-------|-------|
| Left stick up/down | `reach`: fingertips out along the arm / back in |
| Left stick left/right | `pan`: swing the arm left / right (the fingertips move sideways at the same speed at any reach) |
| RT / LT | fingertips up / down |
| Right stick up/down | `tilt`: lean the gripper along the arm (up: fingertips swing away from the base) |
| Right stick left/right | `roll`: spin the gripper about its own axis (right: clockwise seen from above, jaws pointing down) |
| X | `Jaw` toggle open / close |
| LB (held) | slow: a quarter of the speed |
| D-pad up / down | speed ×1.25 / ÷1.25, between ×0.25 and ×2 |
| Back, or keyboard R | reset the episode: the target returns to the home TCP and the jaw opens |

Speeds are `pos_delta_scale` (m/step at the fingertips, default `0.004`) and `delta_scale` (rad/step, default `0.03`)
on `SO101GamepadCfg`; `SO101NaturalGamepadCfg.signs` flips an axis. With `so101_ik`, `so101_gamepad` uses Isaac Lab's
SE(3) layout instead, which asks for a yaw the arm cannot give.

**Why "natural".** A six-joint arm can put its tool anywhere in its workspace, pointing any way. The SO-101 has five
joints, so one of those six freedoms is missing, and it is a specific one. The shoulder pan swings a vertical plane
and the rest of the arm folds within it, the gripper's own axis included. Seen from above, the gripper therefore
always faces away from the pan axis, out along the arm, wherever the fingertips are: its heading is decided by
*where* it is. Ask for any other heading and the IK can only compromise.

So this layout never asks. You pan the arm, reach out along it and lift; the device works out the one heading the
arm can hold there, and two things stay free: `tilt`, how far the gripper leans up or down within the arm plane (0 is
pointing straight down, negative swings the fingertips away from the base), and `roll`, how it spins about its own
axis. Move the fingertips sideways and the gripper turns with the arm by itself, like a desk lamp whose head
follows the arm: you only lean it and turn it. Every target is one the arm can take, so the IK settles instead of
fighting an impossible orientation.

![Top view: the gripper faces out along the arm and turns by itself when moved sideways. Side view: z, tilt and roll.](https://raw.githubusercontent.com/art-e-fact/isaaclab-so101/main/docs/natural_control.svg)

<details>
<summary>Only what the arm can do: how every target stays reachable</summary>

The device holds a target `(pan, reach, z, tilt, roll)` and moves it one axis at a time, keeping a step only if
`isaaclab_so101.ee_pose.natural_ik`, a closed-form solution of the five joints checked against their limits, can hold
the result. A stick held past the arm's reach stops the target at the edge while the other axes keep moving, instead
of running it away into poses the IK can only fight over (which is what made the arm oscillate). The edge sits 2 cm
inside full stretch (the last centimetres of reach take the last 46° of elbow bend, where the differential IK is
sluggish and can fold the elbow the wrong way, after which it does not recover) and keeps the wrist axis 3 cm above
the table, so the wrist and gripper housings clear it with the jaws horizontal.

One more thing takes care of itself: the SO-101's wrist pitch runs out early (with the jaws pointing straight down the
fingertips cannot rise above about 12 cm), so when a position step is impossible at the current tilt the device leans
the gripper a step forward, or back, to make it possible. Lift from a vertical grasp and the gripper leans as it must;
while a position stick pushes past what the tilt allows, that lean wins over the tilt stick. When an axis has nowhere
left to go the terminal says so, once per push.

</details>

<details>
<summary>In numbers: the gripper's orientation, and how the device holds its target</summary>

`R = Rz(azimuth) · Ry(tilt) · Rz(roll)`, where the azimuth is the direction of the fingertips seen from the pan axis
(`PAN_AXIS_XY`). `isaaclab_so101.ee_pose.natural_ee_quat_xyzw(x, y, tilt, roll)` returns it as a quaternion without
Isaac Sim, and the [arena-shape-sorting](https://github.com/art-e-fact/arena-shape-sorting/) cuRobo policy builds its
grasp and insertion poses the same way. One approximation: the TCP sits 7 mm off the roll axis, which skews the
heading by under 3° beyond 15 cm from the pan axis. The IK absorbs it.

The device integrates the sticks into a held target `(pan, reach, z, tilt, roll)`, starting at the home TCP
(`HOME_NATURAL_POSE`), and emits `(x, y, z, qx, qy, qz, qw, jaw)` in the base frame. It pairs with `so101_abs_ik`
because relative IK adds each delta to where the arm actually is, so a held target would drift as the arm falls
short of it; absolute commands pull it back every step. A reset returns the target to the home TCP, so an arm
started with `initial_joint_pose` is pulled there on the first step. The embodiment's reset event re-seeds the
target as well: when the environment resets itself on task success, the arm does not snap home and lunge back to a
stale target.

</details>

### Leader arm

`so101_leader` reads a physical SO-101 leader arm through LeRobot (the `leader` extra) and emits a (6,) absolute
joint vector, so it pairs only with `so101_abs_joint`. It also works with Arena's `record_demos.py` when the env wires
`--teleop_device so101_leader`.

`SO101LeaderCfg` options: `port`, `leader_id`, `leader_recalibrate`, `calibration_dir`
(default `~/.cache/huggingface/lerobot/calibration/teleoperators/so_leader/`, file `<leader_id>.json`),
`num_read_retries` and `max_consecutive_read_failures`. A failed bus read holds the last pose instead of ending the
session; it raises after `max_consecutive_read_failures` (default 10) in a row.

## Recording LeRobot datasets

`isaaclab_so101.lerobot` (the `lerobot` extra) writes rollouts straight into a LeRobot v3 dataset. `observation.state`
is `policy.joint_pos`; `action` is the absolute joint targets the sim received for that step, so all three
embodiments record the same joint-space action (relative and IK actions end as position targets too); and there is
one video per camera in `cameras` (sim observation term → dataset key; the default is the two embodiment cameras as
`observation.images.ego_view` / `exterior_image`). Frames are uint8 or float in [0, 1], as `camera_obs` gives them.

```python
from isaaclab_so101.lerobot import SO101LeRobotRecorder, camera_shapes, joint_targets

with SO101LeRobotRecorder(
    root="datasets/lift", repo_id="me/so101_lift", fps=round(1 / env.unwrapped.step_dt),
    cameras={"camera_ego_rgb": "observation.images.wrist"}, image_shapes=camera_shapes(env),
) as recorder:
    obs, _ = env.reset()
    for _ in range(200):
        snapshot = recorder.snapshot_observation(obs)  # the env reuses its buffers
        obs, *_ = env.step(policy(obs))
        recorder.add_transition(snapshot, joint_targets(env), task="Lift the cube.")
    recorder.save_episode()  # or discard_episode(); close() drops whatever is pending
```

`resume=True` appends to an existing dataset (same fps and features), `overwrite=True` replaces it.

## cuRobo planning assets

The package ships a cuRobo v0.8 robot config, `so101.yml`, and the URDF it refers to (exported from the workshop
USD), under `embodiments/data/curobo/`. Load it with `robot_cfg()`, which turns the YAML's relative `urdf_path`
into an absolute one (cuRobo would look for a relative path under its own assets):

```python
from curobo.motion_planner import MotionPlanner, MotionPlannerCfg

from isaaclab_so101.curobo import robot_cfg

# Plans target `tcp`, the point between the jaw tips
planner = MotionPlanner(MotionPlannerCfg.create(robot=robot_cfg()))
```

| File | Purpose |
|------|---------|
| `embodiments/data/curobo/so101.yml` | cuRobo `robot_cfg`: collision spheres, self-collision ignore matrix, locked Jaw, home pose; plans target `tcp`, objects attach at `tcp` |
| `embodiments/data/curobo/so101_arena.yml` | The same robot in the frames of Arena's `ik_reachable` check (below) |
| `embodiments/data/curobo/urdf/SO-ARM101-USD.urdf` | Kinematics matching the sim joint names, plus the fixed `tcp` link at `TCP_OFFSET` |
| `embodiments/data/curobo/meshes/` | Link meshes (41 MB), neither shipped nor in git: planning runs without them, a view that draws the robot does not |

cuRobo's `ViserVisualizer` with `add_robot_to_scene` is such a view: give it the `so101.yml` of a checkout where the
[generator](https://github.com/art-e-fact/isaaclab-so101/blob/main/docs/development.md#curobo-assets) has written
`meshes/`.

**Supported cuRobo: 0.8.** `so101.yml` and `robot_cfg()` target the 0.8 API (`curobo.motion_planner`), which is
what the shape-sorting demo plans with and Arena 0.4.0 installs (`78fd485`). Isaac Lab's `isaaclab_mimic` planner
still pins cuRobo 0.7.7 (`ebb7170`): 0.8.0 removed every module it imports, and 0.7.7's loader rejects this YAML
(`tool_frames` instead of `ee_link`, `format_version`), so no environment can hold both.

**Arena's reachability check.** While Arena builds an env, its `ik_reachable` check rejects a random layout in which the
robot cannot grasp an object that the task marks (`PickAndPlaceTask` marks the object and its destination). It is on by
default for a robot with a cuRobo config, and every SO-101 embodiment has one: installing the package is enough.

The check asks for one grasp: from straight above, 2 cm over the object's origin. The SO-101 holds it for objects about
7 to 26 cm from its shoulder axis, measured for a cube on the table top that the arm stands on. Farther out the arm has
to tilt the gripper (by 30° it reaches 35 cm), and the check rejects the layout.

Limit where the objects may land, for example with Arena's `PositionLimitsBox`: the more layouts are out of reach, the
longer the build. On Arena 0.4.0 the check added about 2 s per env with two objects close to the arm, and 9 s with them
anywhere on a 0.7 x 1 m table. Arena solves new layouts, for every env, whenever one env has used up its own. Leave the
check out ([how](https://isaac-sim.github.io/IsaacLab-Arena/release/0.4.0/pages/concepts/object_placement/validation.html#enabling-and-disabling-checks))
to train with many envs, and for a robot whose initial pose is a `PosePerEnv`, which it cannot handle.

To regenerate the URDF and the collision spheres, or to edit the hand-placed jaw spheres, see the
[development notes](https://github.com/art-e-fact/isaaclab-so101/blob/main/docs/development.md#curobo-assets).

## Compatibility

The Arena parts need Arena 0.4.0 or later. The last version for Arena v0.3.1 is
[0.2.0](https://github.com/art-e-fact/isaaclab-so101/releases/tag/v0.2.0), which is on GitHub but not on PyPI: append
`@v0.2.0` to the git URL under [Install](#install).

Tested combinations. Arena tags no releases (v0.4.0 is its `release/0.4.0` branch), so its rows name commits.

| isaaclab-so101 | Arena | Isaac Lab | Isaac Sim | lerobot | cuRobo | Checked by |
|----------------|-------|-----------|-----------|---------|--------|------------|
| 0.3.0 | none | 3.0.0 | 6.2.0.0 | | | [`examples/isaaclab`](https://github.com/art-e-fact/isaaclab-so101/tree/main/examples/isaaclab): joint sweep and SO101-Reach training, PhysX |
| 0.3.0 | v0.4.0 0170057 | 3.0.0, Arena's submodule | 6.2.0.0 | | 0.8, at 78fd485 | [`examples/arena`](https://github.com/art-e-fact/isaaclab-so101/tree/main/examples/arena) smoke test |
| 0.2.0 | v0.3.1 c7edf3a | 91a0906 (before 3.0.0), Arena's submodule | 6.1.0.0 | | | [`examples/arena`](https://github.com/art-e-fact/isaaclab-so101/tree/v0.2.0/examples/arena) smoke test |
| 1a15fba (before 0.1.0) | aa36f19 | bb0c8e1 | 6.1.0.0 | 0.6.1 | 0.8, at 8e734f3 | [arena-shape-sorting](https://github.com/art-e-fact/arena-shape-sorting/): headless policy runs and dataset generation |

Known gaps:

- **cuRobo 0.7.7**, which Isaac Lab's `isaaclab_mimic` pins, cannot load the shipped config (see
  [cuRobo planning assets](#curobo-planning-assets)).
- **Newton** cannot load the USD yet: it carries its own world joint, and Newton won't merge it with the one
  `fix_root_link` adds.

## Development

The tests run without Isaac Sim: Isaac-dependent modules are imported against stubs (the `isaac`
fixture in `tests/conftest.py`), with real `torch` and `numpy`.

```bash
uv venv --python 3.12
uv pip install --torch-backend cpu --group dev -e .  # -e ".[lerobot,leader]" also runs the recorder test
.venv/bin/pytest && .venv/bin/ruff check
```

CI runs both variants on every pull request. Nothing in CI starts Isaac Sim.
[`docs/development.md`](https://github.com/art-e-fact/isaaclab-so101/blob/main/docs/development.md) covers
regenerating the cuRobo assets and releasing.

### Showcase

[`showcase/`](https://github.com/art-e-fact/isaaclab-so101/tree/main/showcase) holds slower, demonstrative tests
that leave videos and pictures for a person to look over, with a JUnit case per thing they check: the natural
gamepad layout played one input at a time in Arena (`test_natural_gamepad.py`), each joint swept in plain Isaac Lab
(`test_joint_sweep.py`), and the reach envelope of the natural layout drawn from `natural_ik` alone
(`test_reachability.py`). `pytest` does not collect them. Each simulation runs in a child process in the
environment it needs (`examples/arena/setup.sh`, or uv in `examples/isaaclab`), so the venv running pytest only
needs this package, pytest and matplotlib (`uv pip install --group showcase -e .`; Arena's venv has all three):

```bash
SO101_SHOWCASE_DIR=/tmp/so101-showcase python -m pytest -s showcase/test_natural_gamepad.py
```

[`artefacts.yaml`](https://github.com/art-e-fact/isaaclab-so101/blob/main/artefacts.yaml) runs each as an
[Artefacts](https://docs.artefacts.com/) job (`artefacts run natural_gamepad`), which uploads the videos, the plots
and the verdict to the dashboard.

## Acknowledgments

We used the SO-101 USD model from the [Sim-to-Real-SO-101-Workshop](https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/index.html),
which is based on [TheRobotStudio's SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) SO-101 model.

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](https://github.com/art-e-fact/isaaclab-so101/blob/main/LICENSE-APACHE))
- MIT license ([LICENSE-MIT](https://github.com/art-e-fact/isaaclab-so101/blob/main/LICENSE-MIT))

at your option.

Exception: `src/isaaclab_so101/embodiments/data/SO-ARM101-USD.usd` is Copyright NVIDIA Corporation & Affiliates, from
the [Sim-to-Real-SO-101-Workshop](https://github.com/isaac-sim/Sim-to-Real-SO-101-Workshop), and is licensed under
Apache-2.0 only. [NOTICE](https://github.com/art-e-fact/isaaclab-so101/blob/main/NOTICE) lists it with the files
generated from it, and the wheel carries NOTICE and both licenses.

Unless you explicitly state otherwise, any contribution intentionally submitted for
inclusion in this work by you, as defined in the Apache-2.0 license, shall be dual
licensed as above, without any additional terms or conditions.
