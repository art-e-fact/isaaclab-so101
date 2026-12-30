# Changelog

Notable changes to `isaaclab-so101`. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html): before 1.0, a minor release may break the API.

## [Unreleased]

## [0.3.0] - 2026-12-30

### Added

- The `camera_objective` param, `{"diameter": m, "length": m}`, and `set_camera_objective` on the embodiments, and
  `with_camera_objective` in `isaaclab_so101.assets` for Isaac Lab: a collider for a wrist camera objective larger
  than the USD's (13 mm across, 13.4 mm long), on the USD's lens axis from the camera board (`CAMERA_BOARD_FRONT`,
  `CAMERA_OBJECTIVE_AXIS`).
- A cuRobo config for Arena's `ik_reachable` placement check, registered for every SO-101 embodiment. The check is on by
  default, so an env that places the objects of a `PickAndPlaceTask` at random now keeps only layouts in which the arm
  can grasp them from straight above, about 7 to 26 cm from its shoulder axis. That takes seconds per env on Arena
  0.4.0; the README says when to leave it out.

### Changed

- The Arena parts need Arena 0.4.0 or later; 0.2.0 is the last version for Arena v0.3.1. Arena 0.4.0 loads plugins, so
  installing the package registers everything and `isaaclab_so101.register()` is no longer needed.
- The Arena example runs on Arena 0.4.0 and is a plugin itself: `--task so101_table` finds it, without
  `--external_environment_class_path`.

### Fixed

- The `color` variation on Arena 0.4.0, where the first reset failed with a `TypeError` from the changed
  `ChoiceSampler.sample`. Recorded colours replay too.
- `isaaclab_so101.assets`, and with it every Arena registry lookup, on Isaac Lab 3.1, which removed the actuators'
  `effort_limit_sim`. The configs set `joint_effort_limit`, its replacement; the limits stay the same.

## [0.2.0] - 2026-11-24

Released on GitHub only, not on PyPI.

### Added

- The arm's colour, written at runtime so that Kit and the Newton Warp renderer show it alike: the embodiments' `color`
  param and `set_color`, a `color` variation that draws a colour per env at every reset (`so101_ik.color.colors`),
  and for Isaac Lab `SO101_COLOR_CFG`, `color_event`, `write_color` and `linear_rgb` in `isaaclab_so101.assets`. A
  colour is `'#rrggbb'` (sRGB) or `(r, g, b)` (linear).
- The `external_camera_view` option, `{"eye": ..., "target": ...}` in the placement frame, which aims the external
  camera as `set_external_camera_view` does: an environment spec can set it in the embodiment's params.
- `isaaclab_arena.plugins` entry points that register the embodiments, the teleop devices and their retargeters, for
  an Arena that loads plugins: installing the package is then enough, also to teleoperate with the SO-101's devices
  or Arena's `keyboard` and `spacemouse`. They import without Kit, so spec tools that run without Isaac Sim load them
  too.

### Fixed

- The embodiments register on Arena after its `registry_name` rename (isaac-sim/IsaacLab-Arena#1507), where 0.1.0
  failed its assert. They set both `registry_name` and `name`, so they register on Arena before and after it.

## [0.1.0] - 2026-10-26

First release on PyPI.

### Added

- Arena embodiments `so101_abs_joint`, `so101_rel_joint`, `so101_ik` and `so101_abs_ik`, and the teleop devices
  `so101_leader` and `so101_gamepad`, all registered by `isaaclab_so101.register()`.
- The natural gamepad layout: with `so101_abs_ik`, the sticks drive the TCP in the arm's own coordinates, and a
  closed-form IK keeps every target reachable.
- `isaaclab_so101.assets` for plain Isaac Lab without Arena: `SO101_CFG`, `SO101_HIGH_PD_CFG` and
  `SO101_WRIST_CAMERA_CFG`.
- A wrist camera and an external camera attached to the base link.
- Franka-parity observations (`eef_pos`, `eef_quat`, `gripper_pos`), an Arena `ParallelJawGripper`, and the
  `initial_joint_pose` and `reset_joint_noise` options.
- `isaaclab_so101.lerobot`, a LeRobot v3 dataset recorder for any embodiment and camera set (the `lerobot` extra).
- A cuRobo 0.8 robot config and URDF that plan for the TCP between the jaw tips, and the generator that rebuilds them.
- Constants that import without Isaac Sim: joint names and limits, the home pose, jaw targets, the TCP offset, the pan
  axis and the asset paths.
- Examples for Isaac Lab (a joint sweep and SO101-Reach training) and for Arena (a minimal environment with a smoke
  test).

### Changed, for installs from earlier git commits

- The distribution is now `isaaclab-so101` and the module `isaaclab_so101`, renamed from `arena-so101` and
  `arena_so101`. Reinstall editable checkouts, and uninstall `arena-so101`: installing `isaaclab-so101` leaves it
  in place.
- The cuRobo YAML's package section is now `isaaclab_so101:`, and the generator writes to
  `~/.cache/isaaclab_so101/curobo` by default.
- The `gamepad` device is now `so101_gamepad`. Its joint-space layout is gone: pair it with `so101_abs_ik`.
- The leader arm no longer pairs with `so101_rel_joint`, where the arm drifted to its limits.
- The `dev` extra is now a `dev` dependency group: `uv pip install --group dev`.
- The license metadata is `(MIT OR Apache-2.0) AND Apache-2.0`, because the shipped NVIDIA SO-101 USD is
  Apache-2.0 only. `NOTICE` carries its attribution.

[Unreleased]: https://github.com/art-e-fact/isaaclab-so101/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/art-e-fact/isaaclab-so101/releases/tag/v0.3.0
[0.2.0]: https://github.com/art-e-fact/isaaclab-so101/releases/tag/v0.2.0
[0.1.0]: https://github.com/art-e-fact/isaaclab-so101/releases/tag/v0.1.0
