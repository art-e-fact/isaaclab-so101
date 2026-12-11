from __future__ import annotations

import dataclasses
import importlib
import sys
from types import SimpleNamespace

import pytest


def test_assets_import_without_arena(isaac, monkeypatch):
    # Plain Isaac Lab users import the robot configs without Arena installed.
    for name in list(sys.modules):
        if name.split(".")[0] == "isaaclab_arena":
            monkeypatch.setitem(sys.modules, name, None)  # a None entry makes importing it raise ImportError
        elif name.startswith("isaaclab_so101."):
            monkeypatch.delitem(sys.modules, name)  # re-import, so an Arena import in any of them fails too

    assets = importlib.import_module("isaaclab_so101.assets")

    assert assets.SO101_CFG is not assets.SO101_HIGH_PD_CFG


def test_linear_rgb_reads_hex_as_srgb_and_triples_as_linear(isaac):
    linear_rgb = isaac.assets.linear_rgb
    assert linear_rgb("#ffffff") == (1.0, 1.0, 1.0)
    assert linear_rgb("000000") == (0.0, 0.0, 0.0)
    assert linear_rgb("#808080") == pytest.approx((0.2158605,) * 3)  # sRGB mid-grey is 22% linear
    assert linear_rgb([1, 0.82, 0.12]) == (1.0, 0.82, 0.12)  # the USD's own yellow, as the material holds it
    for bad in ("#fff", "#gggggg", (1.0, 0.0), (2.0, 0.0, 0.0)):
        with pytest.raises((AssertionError, ValueError)):
            linear_rgb(bad)


def test_color_event_draws_each_env_a_listed_colour_in_linear_rgb(isaac):
    term = isaac.assets.color_event(["#ff0000", (0.0, 0.0, 0.5)], mode="startup")
    assert term.func is isaac.assets.mdp_isaac_lab.randomize_visual_material
    assert term.mode == "startup"
    assert term.params["materials"].name == "robot_color"
    assert term.params["channels"] == {"color": {"choices": [(1.0, 0.0, 0.0), (0.0, 0.0, 0.5)]}}


def test_write_color_writes_one_linear_colour_to_every_env_or_the_given_ones(isaac):
    import torch

    writes = []
    material = SimpleNamespace(num_instances=3, device="cpu")
    material.write_channels = lambda materials, channels, env_ids: writes.append((materials, channels, env_ids))

    isaac.assets.write_color(material, "#ffffff")
    isaac.assets.write_color(material, (0.5, 0.0, 0.0), env_ids=torch.tensor([2]))

    (materials, every, all_envs), (_, one, env_ids) = writes
    assert materials == [material] and all_envs is None
    assert torch.equal(every["color"], torch.ones(1, 3, 3))  # (materials, envs, rgb)
    assert torch.equal(one["color"], torch.tensor([[[0.5, 0.0, 0.0]]]))
    assert env_ids.tolist() == [2]


@dataclasses.dataclass
class _Articulation:
    """ArticulationCfg as far as with_camera_objective reads it."""

    spawn: object
    prim_path: str = ""

    def replace(self, **changes):
        return dataclasses.replace(self, **changes)


def test_with_camera_objective_keeps_the_spawn_settings_and_spawns_the_objective(isaac):
    assets = isaac.assets
    plain = _Articulation(spawn=assets.sim_utils.UsdFileCfg(usd_path="arm.usd", make_uninstanceable=True), prim_path="/R")

    large = assets.with_camera_objective(plain, 0.018, 0.020)

    assert isinstance(large.spawn, assets.SO101UsdFileCfg)
    assert large.spawn.func is assets.spawn_so101 and large.spawn.camera_objective == (0.018, 0.020)
    assert (large.spawn.usd_path, large.spawn.make_uninstanceable, large.prim_path) == ("arm.usd", True, "/R")
    assert plain.spawn.func == "spawn_from_usd"  # the original is left as it was
    assert assets.with_camera_objective(large, 0.02, 0.03).spawn.camera_objective == (0.02, 0.03)


def test_spawn_so101_adds_the_objective_under_the_gripper_only_when_asked(isaac, monkeypatch):
    stage, added = object(), []
    prim = SimpleNamespace(GetStage=lambda: stage)
    monkeypatch.setattr(isaac.assets.sim_utils, "spawn_from_usd", SimpleNamespace(__wrapped__=lambda *args, **kwargs: prim))
    monkeypatch.setattr(isaac.assets, "add_camera_objective", lambda *args: added.append(args))

    assert isaac.assets.spawn_so101("/World/envs/env_0/Robot", isaac.assets.SO101UsdFileCfg()) is prim
    assert not added
    cfg = isaac.assets.SO101UsdFileCfg(camera_objective=(0.018, 0.020))
    assert isaac.assets.spawn_so101("/World/envs/env_0/Robot", cfg) is prim
    assert added == [(stage, "/World/envs/env_0/Robot/gripper", 0.018, 0.020)]


def test_camera_objective_covers_the_usds_and_reaches_its_length_from_the_board(isaac):
    pytest.importorskip("pxr")
    import numpy as np
    from pxr import Usd, UsdGeom, UsdPhysics

    from isaaclab_so101 import CAMERA_BOARD_FRONT, CAMERA_OBJECTIVE_AXIS, USD_PATH

    # A reference in an in-memory stage, so the edit never reaches the USD layer other tests open.
    stage = Usd.Stage.CreateInMemory()
    stage.DefinePrim("/Robot").GetReferences().AddReference(str(USD_PATH))
    gripper = stage.GetPrimAtPath("/Robot/gripper")
    diameter, length = 0.018, 0.020
    cylinder = isaac.assets.add_camera_objective(stage, "/Robot/gripper", diameter, length)

    # Spawning onto a robot that is already there authors it again.
    assert isaac.assets.add_camera_objective(stage, "/Robot/gripper", diameter, length).GetPrim() == cylinder.GetPrim()

    prim = cylinder.GetPrim()
    assert prim.GetParent() == gripper and prim.HasAPI(UsdPhysics.CollisionAPI)
    assert cylinder.GetPurposeAttr().Get() == UsdGeom.Tokens.guide
    radius, height = cylinder.GetRadiusAttr().Get(), cylinder.GetHeightAttr().Get()
    assert (radius, height, cylinder.GetAxisAttr().Get()) == (pytest.approx(diameter / 2), pytest.approx(length), "Z")
    assert np.array(cylinder.GetExtentAttr().Get()).ravel() == pytest.approx([-radius, -radius, -height / 2, radius, radius, height / 2])

    def in_gripper(prim, points):
        to_gripper = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0) * UsdGeom.Xformable(gripper).ComputeLocalToWorldTransform(0).GetInverse()
        return np.array([list(to_gripper.Transform(p)) for p in points])

    board, axis = np.array(CAMERA_BOARD_FRONT), np.array(CAMERA_OBJECTIVE_AXIS)
    back, front = in_gripper(prim, [(0, 0, -height / 2), (0, 0, height / 2)])
    assert sorted([np.linalg.norm(back - board), np.linalg.norm(front - board)]) == pytest.approx([0, length], abs=1e-6)
    assert max(back @ axis, front @ axis) - board @ axis == pytest.approx(length, abs=1e-6)

    # The USD's objective: the points of its camera_mount collider out in front of the board, near the axis.
    stock = UsdGeom.Mesh(stage.GetPrimAtPath("/Robot/gripper/collisions/camera_mount/Cube"))
    points = in_gripper(stock.GetPrim(), stock.GetPointsAttr().Get()) - board
    along = points @ axis
    radial = np.linalg.norm(points - np.outer(along, axis), axis=1)
    lens = (along > 1e-4) & (radial < 0.008)
    assert lens.sum() >= 32
    assert along[lens].max() == pytest.approx(0.0134, abs=2e-4) and radial[lens].max() == pytest.approx(0.0065, abs=1e-4)
    assert (along[lens] <= height).all() and (radial[lens] <= radius).all()


def test_with_camera_objective_refuses_a_spawner_it_would_replace(isaac):
    custom = type("UsdFileCfgPrimPhysicsWrapper", (isaac.assets.sim_utils.UsdFileCfg,), {})
    with pytest.raises(AssertionError, match="plain UsdFileCfg"):
        isaac.assets.with_camera_objective(_Articulation(spawn=custom()), 0.018, 0.020)
