"""The SO-101's cuRobo config for Arena's ``ik_reachable`` placement check.

Arena runs the check while it builds an env, and rejects a layout in which the arm cannot hold a straight-down grasp
at every object its task marks (``PickAndPlaceTask`` marks the object and its destination). It looks the config up by
the ``registry_name`` of the embodiment or of one of its base classes, so ``SO101EmbodimentBase`` covers them all.
"""

from __future__ import annotations

from isaaclab_so101.constants import CUROBO_ROBOT_YML, JAW_CLOSE_RAD, JAW_OPEN_RAD

try:
    from isaaclab_arena_curobo.curobo_embodiment_cfg import CuroboEmbodimentCfg
    from isaaclab_arena_curobo.embodiment_curobo_registry import register_curobo_cfg
except ModuleNotFoundError as error:
    # Arena imports this module on its first registry lookup, so raising here would break every lookup, also for tools
    # that never place anything. An Arena without cuRobo 0.8 has no reachability check to register for.
    if (error.name or "").partition(".")[0] not in ("curobo", "isaaclab_arena_curobo"):
        raise
else:
    SO101_CUROBO_CFG = CuroboEmbodimentCfg(
        # Not so101.yml: Arena expects other base and tool frames, see generate_curobo_config.write_arena_yaml.
        robot_cfg_template=str(CUROBO_ROBOT_YML.with_name("so101_arena.yml")),
        robot_urdf=str(CUROBO_ROBOT_YML.parent / "urdf" / "SO-ARM101-USD.urdf"),
        robot_name="so101",
        ee_link_name="grasp",
        gripper_joint_names=["Jaw"],
        gripper_open_joint_pos={"Jaw": JAW_OPEN_RAD},
        gripper_closed_joint_pos={"Jaw": JAW_CLOSE_RAD},
        hand_link_names=["gripper", "jaw"],  # may touch things: the check ignores their collisions
    )
    register_curobo_cfg("so101", SO101_CUROBO_CFG)
