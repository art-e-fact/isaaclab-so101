from __future__ import annotations

import dataclasses
import importlib.abc
import math
import sys
from importlib.metadata import entry_points
from pathlib import Path
from types import SimpleNamespace

import pytest

EMBODIMENTS = ("SO101AbsJointEmbodiment", "SO101RelJointEmbodiment", "SO101IKEmbodiment", "SO101AbsIKEmbodiment")


@pytest.mark.parametrize("cls_name", EMBODIMENTS)
def test_ee_frame_name_is_a_scene_entity(isaac, cls_name):
    embodiment = getattr(isaac.so101, cls_name)()
    # Arena tasks resolve it with SceneEntityCfg(name), i.e. env.scene[name].
    scene_entities = {field.name for field in dataclasses.fields(embodiment.scene_config)}
    assert embodiment.get_ee_frame_name(None) in scene_entities


@pytest.mark.parametrize("cls_name", EMBODIMENTS)
def test_reset_returns_the_arm_to_its_initial_pose(isaac, cls_name):
    cls = getattr(isaac.so101, cls_name)

    term = cls().get_events_cfg().reset_robot_joints
    noisy = cls(reset_joint_noise=0.05).get_events_cfg().reset_robot_joints

    # reset_joints_by_offset resets to the articulation's default_joint_pos (= init_state.joint_pos).
    assert term.func is isaac.so101.mdp_isaac_lab.reset_joints_by_offset
    assert term.mode == "reset"
    assert term.params["asset_cfg"].name == "robot"
    assert term.params["position_range"] == (0.0, 0.0)
    assert term.params["velocity_range"] == (0.0, 0.0)
    assert noisy.params["position_range"] == (-0.05, 0.05)


@pytest.mark.parametrize("cls_name", EMBODIMENTS)
def test_only_the_absolute_ik_embodiment_reseeds_the_gamepad_on_reset(isaac, cls_name):
    # The natural gamepad layout, the one that holds an absolute target, drives only so101_abs_ik.
    term = getattr(isaac.so101, cls_name)().get_events_cfg().reseed_gamepad_target
    assert (term is not None) == (cls_name == "SO101AbsIKEmbodiment")


def test_jaw_gap_matches_the_usd_tips(isaac):
    import torch

    world = SimpleNamespace(get_joint_position=lambda scene_key, joint: torch.tensor([math.radians(-10.0), 0.0, math.radians(100.0)]))
    gap = isaac.so101.SO101Gripper().get_jaw_gap_m(world)
    # Tip-to-tip distances measured on the USD meshes (pxr) at the Jaw limits and at zero.
    assert torch.allclose(gap, torch.tensor([0.0068, 0.0204, 0.1400]), atol=1e-3)
    assert torch.equal(isaac.so101.SO101Gripper().get_opening_width_m(world), gap)


@pytest.mark.parametrize("cls_name", EMBODIMENTS)
def test_constructor_forwards_arena_kwargs_and_the_joint_pose(isaac, cls_name):
    embodiment = getattr(isaac.so101, cls_name)(initial_joint_pose={"Jaw": 0.5}, spawn_cfg_addon={"robot": {}})
    assert embodiment.base_kwargs == {"spawn_cfg_addon": {"robot": {}}}
    assert embodiment.joint_initial_pos == {"Jaw": 0.5}
    assert isinstance(embodiment.gripper, isaac.so101.SO101Gripper)


@pytest.mark.parametrize("cls_name", EMBODIMENTS)
def test_external_camera_view_aims_the_external_camera(isaac, cls_name, monkeypatch):
    calls = []
    monkeypatch.setattr(isaac.so101.SO101EmbodimentBase, "set_external_camera_view", lambda self, eye, target: calls.append((eye, target)))
    view = {"eye": (-0.1, -0.12, 0.42), "target": (0.19, 0.0, 0.07)}
    aimed = getattr(isaac.so101, cls_name)(external_camera_view=view)
    getattr(isaac.so101, cls_name)()  # the default aim stays
    assert calls == [(view["eye"], view["target"])]
    assert "external_camera_view" not in aimed.base_kwargs  # Arena's EmbodimentBase doesn't take it


def test_absolute_ik_commands_a_pose_and_leaves_the_relative_one_alone(isaac):
    absolute, relative = isaac.so101.SO101AbsIKEmbodiment(), isaac.so101.SO101IKEmbodiment()
    assert absolute.name == "so101_abs_ik"
    assert absolute.action_config.arm_action.controller.use_relative_mode is False
    assert absolute.action_config.arm_action.scale == 1.0  # it would scale the quaternion too
    # The stubs leave Isaac Lab's defaults as mocks; what matters is that the override stayed on its own instance.
    assert relative.action_config.arm_action.controller.use_relative_mode is not False
    assert relative.action_config.arm_action.scale != 1.0


def test_arena_plugins_register_the_embodiments_and_teleop_devices_without_kit(isaac, monkeypatch):
    # Arena loads every isaaclab_arena.plugins entry point on its first registry lookup, which can come before Isaac
    # Sim starts. Load this package's afresh with Kit's modules unimportable, and record what they register.
    for module in vars(isaac).values():  # imported by the fixture, against the carb and omni stubs
        monkeypatch.delitem(sys.modules, module.__name__)
    for name in ("carb", "omni", "isaacsim"):
        monkeypatch.setitem(sys.modules, name, None)  # importing it raises ImportError
    assets, devices, retargeters = {}, {}, {}
    curobo_cfgs = sys.modules["isaaclab_arena_curobo.embodiment_curobo_registry"]._CUROBO_EMBODIMENT_CFGS
    curobo_cfgs.clear()  # from the fixture's import
    register = sys.modules["isaaclab_arena.assets.register"]
    # Arena keys an asset on its registry_name, a device on its name and a retargeter on its (device, embodiment).
    monkeypatch.setattr(register, "register_asset", lambda cls: assets.setdefault(cls.registry_name, cls))
    monkeypatch.setattr(register, "register_device", lambda cls: devices.setdefault(cls.name, cls))
    monkeypatch.setattr(
        register, "register_retargeter", lambda cls: retargeters.setdefault((cls.device, cls.embodiment), cls)
    )

    for plugin in entry_points(group="isaaclab_arena.plugins"):
        if plugin.dist.name == "isaaclab-so101":  # Arena's environment has examples/arena's plugin too
            plugin.load()

    assert assets.keys() == {"so101_abs_joint", "so101_rel_joint", "so101_ik", "so101_abs_ik"}
    assert devices.keys() == {"so101_gamepad", "so101_leader"}
    assert curobo_cfgs.keys() == {"so101"}
    # Arena builds a device's cfg through the retargeter registered for its (device, embodiment) pair.
    pairs = {("so101_leader", "so101_abs_joint"), ("so101_gamepad", "so101_ik"), ("so101_gamepad", "so101_abs_ik")}
    assert pairs <= retargeters.keys()


@pytest.mark.parametrize(
    ("name", "module"),
    [
        ("so101", "isaaclab_so101.embodiments"),
        ("so101_devices", "isaaclab_so101.devices"),
        ("so101_retargeters", "isaaclab_so101.retargeters"),
    ],
)
def test_arena_plugin_entry_points_name_the_kitless_modules(name, module):
    # Arena imports them on its first registry lookup, which can come before Kit starts.
    (plugin,) = entry_points(group="isaaclab_arena.plugins", name=name)
    assert plugin.value == module


@pytest.mark.parametrize("cls_name", EMBODIMENTS)
def test_registry_key_is_set_for_every_arena(isaac, cls_name):
    cls = getattr(isaac.so101, cls_name)
    # Arena asserts registry_name is set in the class body itself; before isaac-sim/IsaacLab-Arena#1507 it keyed on name.
    assert "registry_name" in vars(cls)
    assert cls.registry_name == cls.name


@pytest.mark.parametrize("cls_name", EMBODIMENTS)
def test_arena_finds_a_curobo_config_for_its_reachability_check(isaac, cls_name):
    registered = sys.modules["isaaclab_arena_curobo.embodiment_curobo_registry"]._CUROBO_EMBODIMENT_CFGS
    # As Arena looks it up: the first class of the embodiment's hierarchy whose own registry_name has a config.
    names = [vars(cls).get("registry_name") for cls in getattr(isaac.so101, cls_name).__mro__]
    cfg = next(registered[name] for name in names if name in registered)
    assert Path(cfg.robot_cfg_template).name == "so101_arena.yml"
    assert Path(cfg.robot_cfg_template).is_file() and Path(cfg.robot_urdf).is_file()


@pytest.mark.parametrize("missing", ["curobo.inverse_kinematics", "isaaclab_arena_curobo"])
def test_embodiments_load_on_an_arena_without_curobo(isaac, monkeypatch, missing):
    # An import error here would break every registry lookup, as Arena imports this module on the first one.
    _hide(monkeypatch, isaac.reachability, missing)
    importlib.import_module("isaaclab_so101.embodiments.reachability")


def test_a_broken_curobo_install_is_reported(isaac, monkeypatch):
    _hide(monkeypatch, isaac.reachability, "yourdfpy")  # one of cuRobo's own dependencies
    with pytest.raises(ModuleNotFoundError, match="yourdfpy"):
        importlib.import_module("isaaclab_so101.embodiments.reachability")


def _hide(monkeypatch, reachability, missing):
    """Make importing Arena's cuRobo extension fail for want of ``missing``, and unload our module that imports it."""

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name.startswith("isaaclab_arena_curobo"):
                raise ModuleNotFoundError(f"No module named '{missing}'", name=missing)

    for name in [name for name in sys.modules if name.startswith("isaaclab_arena_curobo")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.delitem(sys.modules, reachability.__name__)
    monkeypatch.setattr(sys, "meta_path", [Finder(), *sys.meta_path])


@pytest.mark.parametrize("cls_name", EMBODIMENTS)
def test_color_param_paints_the_arm_once_the_env_starts(isaac, cls_name):
    plain = getattr(isaac.so101, cls_name)()
    red = getattr(isaac.so101, cls_name)(color="#ff0000")

    assert plain.scene_config.robot_color is None and plain.get_events_cfg().robot_color is None
    # so101_ik replaces scene_config.robot after the base __init__; the colour lives beside it and stays.
    assert red.scene_config.robot_color is isaac.assets.SO101_COLOR_CFG
    term = red.get_events_cfg().robot_color
    assert term.mode == "startup"
    assert term.params["channels"]["color"]["choices"] == [(1.0, 0.0, 0.0)]
    assert "color" not in red.base_kwargs  # Arena's EmbodimentBase doesn't take it



@pytest.mark.parametrize("cls_name", EMBODIMENTS)
def test_camera_objective_param_reaches_the_robot_the_scene_spawns(isaac, cls_name, monkeypatch):
    cls = getattr(isaac.so101, cls_name)
    calls = []
    monkeypatch.setattr(isaac.so101, "with_camera_objective", lambda cfg, *size: calls.append((cfg, *size)) or "large")

    plain = cls()
    assert plain.get_scene_cfg().robot is plain.scene_config.robot and not calls

    large = cls(camera_objective={"diameter": 0.018, "length": 0.020})
    robot = large.scene_config.robot  # so101_ik's is the high-PD config, set after the base __init__
    assert large.get_scene_cfg().robot == "large"
    assert calls == [(robot, 0.018, 0.020)]
    assert "camera_objective" not in large.base_kwargs  # Arena's EmbodimentBase doesn't take it
    with pytest.raises(AssertionError, match="positive"):
        cls(camera_objective={"diameter": 0.0, "length": 0.020})

@pytest.mark.parametrize("cls_name", EMBODIMENTS)
def test_color_variation_paints_each_resetting_env_a_drawn_colour(isaac, cls_name):
    import torch

    embodiment = getattr(isaac.so101, cls_name)()
    variation = embodiment.variations["color"]
    assert not variation.cfg.enabled and embodiment.scene_config.robot_color is None

    variation.cfg.colors = ["#ff0000", [0.0, 0.0, 0.5]]
    variation._prepare_at_build_time()
    assert embodiment.scene_config.robot_color is isaac.assets.SO101_COLOR_CFG
    # Instanced, the arm would show env_0's colour in every env in Kit.
    assert embodiment.spawn_cfg_addon == {"robot": {"make_uninstanceable": True}}
    name, term = variation.build_event_cfg()
    assert (name, term.mode, term.params["material_cfg"].name) == ("robot_color_variation", "reset", "robot_color")
    assert term.params["sampler"] is variation._sampler  # Arena's recorder listens to it

    writes = []
    material = SimpleNamespace(device="cpu")
    material.write_channels = lambda materials, channels, env_ids: writes.append((materials, channels, env_ids))
    env = SimpleNamespace(scene={"robot_color": material})
    env_ids = torch.tensor([3, 5])
    term.func(env, env_ids, **term.params)

    ((materials, channels, written_ids),) = writes
    assert materials == [material] and written_ids is env_ids
    assert torch.equal(channels["color"], torch.tensor([[[1.0, 0.0, 0.0], [0.0, 0.0, 0.5]]]))


def test_color_variation_replays_only_its_own_colours(isaac):
    variation = isaac.so101.SO101IKEmbodiment().variations["color"]
    variation.cfg.colors = ["#ff0000", [0.0, 0.0, 0.5], (0.5, 0.0, 0.0)]
    # Arena validates the recorded draws, read from JSON, before _prepare_at_build_time.
    variation.validate_replay_samples([[0.0, 0.0, 0.5], "#ff0000", [0.5, 0.0, 0.0]])
    with pytest.raises(AssertionError, match="must belong"):
        variation.validate_replay_samples(["#00ff00"])


def test_color_variation_without_colours_fails_the_build(isaac):
    variation = isaac.so101.SO101IKEmbodiment().variations["color"]
    with pytest.raises(AssertionError, match=r"so101_ik\.color\.colors"):
        variation._prepare_at_build_time()
    variation.cfg.colors = ["#ff00"]
    with pytest.raises(AssertionError, match="rrggbb"):
        variation._prepare_at_build_time()
