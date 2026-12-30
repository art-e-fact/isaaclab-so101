from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from isaaclab_so101 import JAW_OPEN_RAD, TCP_OFFSET
from isaaclab_so101.generate_curobo_config import add_tcp_link, patch_so101_robot_yaml, write_arena_yaml

URDF = """<robot name="so101"><link name="base"/><link name="gripper"/>
<joint name="Wrist_Roll" type="revolute"><parent link="base"/><child link="gripper"/></joint></robot>"""


def test_add_tcp_link_hangs_off_the_ee_link_once(tmp_path):
    urdf = tmp_path / "so101.urdf"
    urdf.write_text(URDF)

    assert add_tcp_link(urdf, parent="gripper")
    assert not add_tcp_link(urdf, parent="gripper")  # already there

    root = ET.parse(urdf).getroot()
    assert root.find("link[@name='tcp']") is not None
    joint = root.find("joint[@name='tcp_joint']")
    assert joint.get("type") == "fixed"
    assert (joint.find("parent").get("link"), joint.find("child").get("link")) == ("gripper", "tcp")
    assert [float(v) for v in joint.find("origin").get("xyz").split()] == list(TCP_OFFSET)


def test_patch_plans_for_the_tcp_and_attaches_at_the_ee_link(tmp_path):
    yaml = pytest.importorskip("yaml")
    raw = tmp_path / "raw.yml"
    raw.write_text(yaml.safe_dump({"kinematics": {"cspace": {"joint_names": ["Rotation", "Jaw"]}}}))

    out = patch_so101_robot_yaml(
        raw, tmp_path / "so101.yml", urdf_path=tmp_path / "so101.urdf", asset_path=tmp_path,
        tool_frame="tcp", ee_link="gripper", jaw_joint="Jaw",
    )

    data = yaml.safe_load(out.read_text())
    kin = data["robot_cfg"]["kinematics"]
    assert kin["tool_frames"] == ["tcp"]
    assert kin["extra_links"]["attached_object"]["parent_link_name"] == "tcp"  # cuRobo attaches through tool_frames[0]
    assert "attached_object" in kin["self_collision_ignore"]["gripper"]
    assert data["isaaclab_so101"]["ee_link_name"] == "tcp"
    assert data["isaaclab_so101"]["hand_link_names"] == ["gripper"]


def test_patch_writes_paths_relative_to_the_yaml_and_robot_cfg_resolves_them(tmp_path):
    yaml = pytest.importorskip("yaml")
    from isaaclab_so101.curobo import robot_cfg

    raw = tmp_path / "raw.yml"
    raw.write_text(yaml.safe_dump({"kinematics": {}}))
    out = patch_so101_robot_yaml(
        raw, tmp_path / "out" / "so101.yml", urdf_path=tmp_path / "out" / "urdf" / "so101.urdf",
        asset_path=tmp_path / "out" / "meshes", tool_frame="tcp", ee_link="gripper", jaw_joint="Jaw",
    )

    kin = yaml.safe_load(out.read_text())["robot_cfg"]["kinematics"]
    assert (kin["urdf_path"], kin["asset_root_path"]) == ("urdf/so101.urdf", "meshes")  # relocatable
    resolved = robot_cfg(out)["robot_cfg"]["kinematics"]
    assert resolved["urdf_path"] == str(tmp_path / "out" / "urdf" / "so101.urdf")
    assert resolved["asset_root_path"] == str(tmp_path / "out" / "meshes")


def test_shipped_config_plans_for_the_tcp_of_the_shipped_urdf():
    pytest.importorskip("yaml")
    from isaaclab_so101 import CUROBO_ROBOT_YML
    from isaaclab_so101.curobo import robot_cfg

    kin = robot_cfg()["robot_cfg"]["kinematics"]
    urdf = Path(kin["urdf_path"])
    assert urdf.is_file() and urdf.parent.parent == CUROBO_ROBOT_YML.parent  # shipped next to the YAML
    assert kin["tool_frames"] == ["tcp"] and kin["lock_joints"] == {"Jaw": JAW_OPEN_RAD}
    root = ET.parse(urdf).getroot()
    assert root.find("joint[@name='tcp_joint']/parent").get("link") == "gripper"
    assert set(kin["collision_spheres"]) >= {"gripper", "jaw"}  # authored spheres made it in


def test_shipped_arena_config_is_the_shipped_config_in_arenas_frames(tmp_path):
    yaml = pytest.importorskip("yaml")
    from isaaclab_so101 import CUROBO_ROBOT_YML

    copy = tmp_path / CUROBO_ROBOT_YML.name
    copy.write_text(CUROBO_ROBOT_YML.read_text())
    shipped = CUROBO_ROBOT_YML.with_name("so101_arena.yml")
    # A so101.yml changed without its variant would leave the reachability check on the old robot.
    assert yaml.safe_load(write_arena_yaml(copy).read_text()) == yaml.safe_load(shipped.read_text())


def test_arena_config_reads_a_straight_down_grasp_as_arena_does():
    yaml = pytest.importorskip("yaml")
    np = pytest.importorskip("numpy")
    from isaaclab_so101 import CUROBO_ROBOT_YML

    kin = yaml.safe_load(CUROBO_ROBOT_YML.with_name("so101_arena.yml").read_text())["robot_cfg"]["kinematics"]
    joints = {j.find("child").get("link"): j for j in ET.parse(CUROBO_ROBOT_YML.parent / kin["urdf_path"]).iter("joint")}

    def turn(axis, angle):
        a, b = [(1, 2), (2, 0), (0, 1)][axis]
        matrix = np.eye(4)
        matrix[[a, b, a, b], [a, b, b, a]] = np.cos(angle), np.cos(angle), -np.sin(angle), np.sin(angle)
        return matrix

    def offset(link, joint_pos):
        """The transform from ``link``'s parent to ``link``, and the parent."""
        matrix = np.eye(4)
        if extra := kin["extra_links"].get(link):
            matrix[:3, 3] = extra["fixed_transform"][:3]
            w, x, y, z = extra["fixed_transform"][3:]
            cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
            matrix[:3, :3] += 2 * w * cross + 2 * cross @ cross
            return matrix, extra["parent_link_name"]
        origin = joints[link].find("origin")
        matrix[:3, 3] = [float(v) for v in origin.get("xyz").split()]
        roll, pitch, yaw = (float(v) for v in origin.get("rpy").split())
        angle = joint_pos.get(joints[link].get("name"), 0.0)  # every joint turns about its own Z
        return matrix @ turn(2, yaw) @ turn(1, pitch) @ turn(0, roll) @ turn(2, angle), joints[link].find("parent").get("link")

    # A link inserted between two others is the parent of the lower one.
    inserted = {v["child_link_name"]: name for name, v in kin["extra_links"].items() if v.get("child_link_name")}
    grasp, link = np.eye(4), kin["tool_frames"][0]
    while link != kin["base_link"]:
        matrix, parent = offset(link, {"Wrist_Pitch": np.pi / 2})  # forearm level, jaws straight down
        grasp, link = matrix @ grasp, inserted.get(link, parent)

    # Arena's goal for an unrotated object: the tool's axes along -X, +Y and -Z of a base that faces +X.
    assert np.allclose(grasp[:3, :3], np.diag([-1, 1, -1]), atol=1e-3)
    assert np.allclose(grasp[:3, 3], [0.209, 0.021, 0.104], atol=1e-3)  # in front of the arm, at the TCP
