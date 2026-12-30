"""SO-101 follower embodiments for Isaac Lab Arena, built on the Isaac Lab configs in ``isaaclab_so101.assets``.

Cameras are Python ``CameraCfg`` sensors: wrist RGB on ``Robot/gripper/gripper_cam``, plus an
``external_camera`` on the base link (over-shoulder / table view), so it moves with the robot.
Neither is baked into the USD.

The arm's colour is its printed parts' material, which a spec sets with the ``color`` param and an Experiment draws
anew at every reset with the ``color`` variation (``so101_ik.color``). Both write it at runtime, as
``isaaclab_so101.assets.color_event`` does, so Kit and the Warp renderer show the same colour.

The ``camera_objective`` param, ``{"diameter": m, "length": m}``, gives the wrist camera a larger objective (lens
barrel) to collide with than the USD's, as ``isaaclab_so101.assets.with_camera_objective`` does.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import torch
import isaaclab.envs.mdp as mdp_isaac_lab
import isaaclab.sim as sim_utils
from isaaclab.assets import VisualMaterialCfg
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.envs.mdp.actions.actions_cfg import (
    BinaryJointPositionActionCfg,
    DifferentialInverseKinematicsActionCfg,
    JointPositionActionCfg,
    RelativeJointPositionActionCfg,
)
from isaaclab.managers import ActionTermCfg, EventTermCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import CameraCfg, FrameTransformerCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
from isaaclab.utils.configclass import configclass
from isaaclab.utils.math import quat_apply_inverse

from isaaclab_arena.assets.register import register_asset
from isaaclab_arena.embodiments.common.arm_mode import ArmMode
from isaaclab_arena.embodiments.embodiment_base import EmbodimentBase
from isaaclab_arena.embodiments.gripper import ParallelJawGripper
from isaaclab_arena.utils.cameras import ArenaCameraCfg
from isaaclab_arena.utils.pose import Pose, PosePerEnv
from isaaclab_arena.variations.choice_sampler import ChoiceSamplerCfg
from isaaclab_arena.variations.variation_base import RunTimeVariationBase, VariationBaseCfg

from isaaclab_so101.assets import (
    SO101_CFG,
    SO101_COLOR_CFG,
    SO101_HIGH_PD_CFG,
    SO101_WRIST_CAMERA_CFG,
    color_event,
    linear_rgb,
    with_camera_objective,
)
from isaaclab_so101.cameras import look_at_offset
from isaaclab_so101.constants import (
    ARM_JOINT_NAMES,
    FIXED_JAW_TIP_XZ,
    JAW_CLOSE_RAD,
    JAW_OPEN_RAD,
    JAW_TIP_XZ,
    SIM_JOINT_NAMES,
    TCP_OFFSET,
)
from isaaclab_so101.gamepad_device import reseed_natural_gamepads

# The arm faces +X only because SO101_CFG.init_state yaws its base 90° (see assets.py). Arena writes the
# Pose it is given straight into init_state and the root-pose reset event, so a plain Pose() would drop
# that yaw. The embodiment therefore takes every pose, bounding box and mesh in the *placement* frame,
# in which the arm faces +X, and composes the base yaw in on the way to the sim.
_PLACEMENT_TO_BASE = Pose(rotation_xyzw=SO101_CFG.init_state.rot)
_BASE_TO_PLACEMENT = Pose(rotation_xyzw=(*(-c for c in SO101_CFG.init_state.rot[:3]), SO101_CFG.init_state.rot[3]))


@configclass
class SO101SceneCfg:
    robot: ArticulationCfg = SO101_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    # EE frame at the TCP, between the jaw tips: reach/place rewards and Arena's gripper read it.
    ee_frame: FrameTransformerCfg = FrameTransformerCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        debug_vis=False,
        target_frames=[
            FrameTransformerCfg.FrameCfg(
                prim_path="{ENV_REGEX_NS}/Robot/gripper",
                name="end_effector",
                offset=OffsetCfg(pos=TCP_OFFSET),
            ),
        ],
    )

    # The printed parts' material, which a colour is written to. Set by set_color and the color variation; the scene
    # skips it while None.
    robot_color: VisualMaterialCfg | None = None


@configclass
class SO101AbsJointActionsCfg:
    arm_action: ActionTermCfg = JointPositionActionCfg(
        asset_name="robot",
        joint_names=list(SIM_JOINT_NAMES),
        scale=1,
        use_default_offset=False,
    )


@configclass
class SO101RelJointActionsCfg:
    arm_action: ActionTermCfg = RelativeJointPositionActionCfg(
        asset_name="robot",
        joint_names=list(SIM_JOINT_NAMES),
        scale=0.05,
        use_zero_offset=True,
    )


@configclass
class SO101IKActionsCfg:
    """Relative SE(3) arm + binary Jaw — matches keyboard / gamepad / spacemouse teleop."""

    arm_action: ActionTermCfg = DifferentialInverseKinematicsActionCfg(
        asset_name="robot",
        joint_names=list(ARM_JOINT_NAMES),
        body_name="gripper",
        controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=True, ik_method="dls"),
        scale=0.5,
        # Commands move the TCP, so rotations pivot about the jaw tips rather than the wrist.
        body_offset=DifferentialInverseKinematicsActionCfg.OffsetCfg(pos=TCP_OFFSET),
    )

    gripper_action: ActionTermCfg = BinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=["Jaw"],
        open_command_expr={"Jaw": JAW_OPEN_RAD},
        close_command_expr={"Jaw": JAW_CLOSE_RAD},
    )


def ee_pos_in_base(env, ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame")) -> torch.Tensor:
    """TCP position in the robot base frame: the ee_frame target relative to its source, ``Robot/base``."""
    return env.scene[ee_frame_cfg.name].data.target_pos_source.torch[:, 0, :]


def ee_quat_in_base(env, ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame")) -> torch.Tensor:
    """TCP orientation (x, y, z, w) in the robot base frame."""
    return env.scene[ee_frame_cfg.name].data.target_quat_source.torch[:, 0, :]


@configclass
class SO101ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        actions = ObsTerm(func=mdp_isaac_lab.last_action)
        joint_pos = ObsTerm(func=mdp_isaac_lab.joint_pos, params={"asset_cfg": SceneEntityCfg("robot")})
        joint_vel = ObsTerm(func=mdp_isaac_lab.joint_vel, params={"asset_cfg": SceneEntityCfg("robot")})
        # Franka parity: mimic envs read eef_pos / eef_quat; the IK action works in the same base frame.
        eef_pos = ObsTerm(func=ee_pos_in_base)
        eef_quat = ObsTerm(func=ee_quat_in_base)
        gripper_pos = ObsTerm(
            func=mdp_isaac_lab.joint_pos, params={"asset_cfg": SceneEntityCfg("robot", joint_names=["Jaw"])}
        )

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    policy: PolicyCfg = PolicyCfg()


@configclass
class SO101EventCfg:
    # Isaac Lab's scene reset leaves joint state alone, so without this the arm starts each
    # episode where the last one ended. Resets to init_state.joint_pos, clamped to the soft limits.
    reset_robot_joints: EventTermCfg = EventTermCfg(
        func=mdp_isaac_lab.reset_joints_by_offset,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "position_range": (0.0, 0.0),  # set from reset_joint_noise
            "velocity_range": (0.0, 0.0),
        },
    )
    # The natural gamepad holds an absolute TCP target; when the env resets itself (task success) the target
    # has to follow, or the arm snaps home and lunges back to it. Set only by so101_abs_ik, the embodiment that
    # layout drives (Isaac Lab skips a None term).
    reseed_gamepad_target: EventTermCfg | None = None
    # Paints the arm the colour the spec's color param names, once the env starts. Set by set_color.
    robot_color: EventTermCfg | None = None


@configclass
class SO101CameraCfg(ArenaCameraCfg):
    camera_ego: CameraCfg = SO101_WRIST_CAMERA_CFG

    # Third-person / over-shoulder view on the base link, so it follows the robot. The offset is in the
    # base link's frame, where the arm points along -Y; SO101EmbodimentBase.set_external_camera_view takes
    # the view with the arm facing +X instead (this default is eye (0.55, -0.6, 0.45), target (0.12, 0, 0.1) there).
    external_camera: CameraCfg = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base/external_camera",
        update_period=0.0,
        height=480,
        width=640,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            projection_type="pinhole",
            f_stop=2000.0,
            focal_length=30.0,
            focus_distance=100.0,
            horizontal_aperture=20.955,
            clipping_range=(0.1, 2.0),
        ),
        offset=look_at_offset(eye=(-0.6, -0.55, 0.45), target=(0.0, -0.12, 0.1)),
    )


@dataclass(frozen=True, kw_only=True)
class SO101Gripper(ParallelJawGripper):
    """The SO-101 jaw for Arena's gripper protocol: gap from the Jaw angle, position from the ee_frame TCP."""

    jaw_joint_name: str = "Jaw"
    frame_transformer_name: str = "ee_frame"
    target_frame_name: str = "end_effector"

    def get_jaw_gap_m(self, world) -> torch.Tensor:
        """Distance between the jaw tips: the moving tip swings about the pivot in the gripper's XZ plane."""
        theta = world.get_joint_position("robot", self.jaw_joint_name)
        cos, sin = torch.cos(theta), torch.sin(theta)
        (rx, rz), (fx, fz) = JAW_TIP_XZ, FIXED_JAW_TIP_XZ
        return torch.hypot(fx - (rx * cos - rz * sin), fz - (rx * sin + rz * cos))

    def get_position_w(self, world) -> torch.Tensor:
        return world.get_frame_position_w(self.frame_transformer_name, self.target_frame_name)


@configclass
class SO101ColorVariationCfg(VariationBaseCfg):
    """Configuration for SO101ColorVariation."""

    colors: list = field(default_factory=list)
    """Colours to draw from, each ``'#rrggbb'`` (sRGB) or ``[r, g, b]`` (linear), as ``linear_rgb`` reads them.
    Required when enabled; list a colour more than once to draw it more often."""

    sampler_cfg: ChoiceSamplerCfg = field(default_factory=ChoiceSamplerCfg)


class SO101ColorVariation(RunTimeVariationBase):
    """At every reset, paint the arm of each env that resets a colour drawn from ``cfg.colors``.

    It spawns the robot uninstanced, so that Kit draws each env in its own colour; the Warp renderer does either way.

    Args:
        embodiment: The SO-101 whose arm it paints.
        cfg: The colours. By default the variation is off.
        name: Name of the variation on the embodiment.
    """

    cfg: SO101ColorVariationCfg

    def __init__(self, embodiment: SO101EmbodimentBase, cfg: SO101ColorVariationCfg | None = None, name: str = "color"):
        super().__init__(cfg=cfg if cfg is not None else SO101ColorVariationCfg(), name=name)
        self._embodiment = embodiment

    def _set_sampler_choices(self) -> None:
        """Check ``cfg.colors`` and hand them to the sampler, which draws and validates replays from its own copy."""
        assert self.cfg.colors, (
            f"The SO-101's '{self.name}' variation is enabled but lists no colours; set, for example,"
            f" {self._embodiment.registry_name}.{self.name}.colors: ['#d0201f', '#202020']."
        )
        for color in self.cfg.colors:
            linear_rgb(color)  # a typo fails the build, not the first reset
        # As lists, which is how a recorded (r, g, b) comes back from Arena's JSON.
        self._sampler.set_choices([c if isinstance(c, str) else list(c) for c in self.cfg.colors])

    def validate_replay_samples(self, samples: list) -> None:
        self._set_sampler_choices()  # Arena validates a replay before it prepares the build
        super().validate_replay_samples(samples)

    def _prepare_at_build_time(self) -> None:
        self._set_sampler_choices()
        self._embodiment.scene_config.robot_color = SO101_COLOR_CFG
        # Arena applies spawn addons when it collects the scene config, after this, so they survive so101_ik
        # replacing scene_config.robot.
        self._embodiment.spawn_cfg_addon.setdefault("robot", {})["make_uninstanceable"] = True

    def build_event_cfg(self) -> tuple[str, EventTermCfg]:
        return "robot_color_variation", EventTermCfg(
            func=write_drawn_colors,
            mode="reset",
            params={"material_cfg": SceneEntityCfg("robot_color"), "sampler": self._sampler},
        )


def write_drawn_colors(env, env_ids: torch.Tensor, material_cfg: SceneEntityCfg, sampler) -> None:
    """Event term: paint the arm of each of ``env_ids`` a colour ``sampler`` draws. The sampler hands each draw, as
    listed in the variation's ``colors``, to Arena's variation recorder."""
    material = env.scene[material_cfg.name]
    drawn = sampler.sample(len(env_ids), env_ids=env_ids)
    rgb = torch.tensor([linear_rgb(c) for c in drawn], device=material.device)
    material.write_channels([material], {"color": rgb[None]}, env_ids)


class SO101EmbodimentBase(EmbodimentBase):
    """Shared SO-101 follower setup (workshop USD).

    Every episode reset returns the arm to ``init_state.joint_pos`` (the home pose, or ``initial_joint_pose``,
    joint name → rad), plus uniform noise of ``±reset_joint_noise`` rad on each joint. ``external_camera_view``,
    ``{"eye": (x, y, z), "target": (x, y, z)}``, aims ``external_camera`` as :meth:`set_external_camera_view`
    does, so an environment spec can aim it. ``color`` paints the arm as :meth:`set_color` does.
    ``camera_objective``, ``{"diameter": m, "length": m}``, enlarges the wrist camera's objective as
    :meth:`set_camera_objective` does. Other keyword arguments (``collision_mode``, ``spawn_cfg_addon``) go to Arena's
    ``EmbodimentBase``.

    Poses, bounding boxes and meshes are in the placement frame, where the arm faces +X: ``Pose()``
    keeps it facing that way, and relations such as ``On(table)`` place it facing that way.
    """

    registry_name = "so101"  # the robot family, which the cuRobo config in reachability.py is registered for
    default_arm_mode = ArmMode.SINGLE_ARM

    def __init__(
        self,
        enable_cameras: bool = False,
        initial_pose: Pose | None = None,
        concatenate_observation_terms: bool = False,
        arm_mode: ArmMode | None = None,
        reset_joint_noise: float = 0.0,
        initial_joint_pose: Mapping[str, float] | None = None,
        external_camera_view: Mapping[str, Sequence[float]] | None = None,
        color: str | Sequence[float] | None = None,
        camera_objective: Mapping[str, float] | None = None,
        **kwargs,
    ):
        super().__init__(enable_cameras, initial_pose, concatenate_observation_terms, arm_mode, **kwargs)
        self.gripper = SO101Gripper()
        self.scene_config = SO101SceneCfg()
        if initial_joint_pose:
            self.set_joint_initial_pos(initial_joint_pose)
        self.event_config = SO101EventCfg()
        self.event_config.reset_robot_joints.params["position_range"] = (-reset_joint_noise, reset_joint_noise)
        self.camera_config = SO101CameraCfg()
        if external_camera_view is not None:
            self.set_external_camera_view(**external_camera_view)
        # TiledCameraCfg is deprecated (isaaclab 4.6, Isaac Lab 3.0): CameraCfg renders tiled itself. Keep
        # Arena from converting the rig back to it.
        self.camera_config.set_use_tiled_camera(False)
        self.add_camera_variations(self.camera_config)
        self.add_variation(SO101ColorVariation(self))
        if color is not None:
            self.set_color(color)
        self.camera_objective: tuple[float, float] | None = None
        if camera_objective is not None:
            self.set_camera_objective(**camera_objective)
        self.observation_config = SO101ObservationsCfg()
        if concatenate_observation_terms:
            self.observation_config.policy.concatenate_terms = True
        self.action_config = None

    def get_ee_frame_name(self, arm_mode: ArmMode) -> str:
        # Scene entity name: Arena tasks look it up with SceneEntityCfg / env.scene[...].
        return "ee_frame"

    def get_command_body_name(self) -> str:
        return "gripper"

    def get_reach_body_name(self) -> str:
        """Rigid body used for reach rewards (workshop USD link name)."""
        return "gripper"

    def set_color(self, color: str | Sequence[float]) -> None:
        """Paint the arm's printed parts ``color`` in every env once the env starts: ``'#rrggbb'`` (sRGB) or
        ``(r, g, b)`` (linear), as ``isaaclab_so101.assets.linear_rgb`` reads them. The servos stay dark."""
        self.scene_config.robot_color = SO101_COLOR_CFG
        self.event_config.robot_color = color_event([color], mode="startup")

    def set_camera_objective(self, diameter: float, length: float) -> None:
        """Give the wrist camera an objective ``diameter`` across that reaches ``length`` out from the camera board, in
        metres, as ``isaaclab_so101.assets.with_camera_objective`` does."""
        assert diameter > 0 and length > 0, f"An objective has a positive diameter and length; got {diameter}, {length}."
        self.camera_objective = (diameter, length)

    def get_scene_cfg(self):
        # so101_ik replaces scene_config.robot after this class's __init__, so the objective goes onto the robot config
        # here, before Arena applies the spawn addons to it.
        if self.camera_objective is not None:
            self.scene_config.robot = with_camera_objective(self.scene_config.robot, *self.camera_objective)
        return super().get_scene_cfg()

    def set_external_camera_view(self, eye: tuple[float, float, float], target: tuple[float, float, float]) -> None:
        """Aim ``external_camera`` from ``eye`` at ``target``, both relative to the robot base with the arm
        facing +X (the placement frame). The camera is attached to the base link and moves with the robot."""
        yaw = torch.tensor(_PLACEMENT_TO_BASE.rotation_xyzw)
        eye, target = (tuple(quat_apply_inverse(yaw, torch.tensor(p, dtype=torch.float32)).tolist()) for p in (eye, target))
        self.camera_config.external_camera.offset = look_at_offset(eye, target)

    # Placement frame (see _PLACEMENT_TO_BASE): the base yaw is composed in at the two places Arena
    # writes a pose to the sim, and taken out of what it reads back from the scene config.
    def get_initial_pose(self) -> Pose | PosePerEnv:
        if self.initial_pose is not None:
            return self.initial_pose
        return super().get_initial_pose().multiply(_BASE_TO_PLACEMENT)  # the base class reads init_state

    def _update_scene_cfg_with_robot_initial_pose(self, scene_config, pose: Pose):
        return super()._update_scene_cfg_with_robot_initial_pose(scene_config, pose.multiply(_PLACEMENT_TO_BASE))

    def layout_pose_to_scene_writes(self, layout_pose: Pose) -> list[tuple[str, Pose]]:
        # Feeds the root-pose reset event and the relation solver's runtime placement.
        return super().layout_pose_to_scene_writes(layout_pose.multiply(_PLACEMENT_TO_BASE))

    def get_bounding_box(self, prim_path: str | None = None):
        return super().get_bounding_box(prim_path).rotated_90_around_z(1)  # +90°: the base yaw

    def get_collision_mesh(self):
        import trimesh

        mesh = super().get_collision_mesh()
        return None if mesh is None else mesh.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, (0, 0, 1)))


# Arena keys its asset registry on ``registry_name``, and on ``name`` before isaac-sim/IsaacLab-Arena#1507.
@register_asset
class SO101AbsJointEmbodiment(SO101EmbodimentBase):
    """Absolute joint positions — preferred for SO-101 leader teleop."""

    name = registry_name = "so101_abs_joint"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.action_config = SO101AbsJointActionsCfg()


@register_asset
class SO101RelJointEmbodiment(SO101EmbodimentBase):
    """Relative joint position actions."""

    name = registry_name = "so101_rel_joint"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.action_config = SO101RelJointActionsCfg()


@register_asset
class SO101IKEmbodiment(SO101EmbodimentBase):
    """Differential IK (relative SE(3)) arm control + binary Jaw gripper."""

    name = registry_name = "so101_ik"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.scene_config.robot = SO101_HIGH_PD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.action_config = SO101IKActionsCfg()

    def get_command_body_name(self) -> str:
        return self.action_config.arm_action.body_name


@register_asset
class SO101AbsIKEmbodiment(SO101IKEmbodiment):
    """Absolute TCP pose (position + quaternion (x, y, z, w), base frame) through differential IK + binary Jaw.

    For the natural gamepad layout (``so101_gamepad``), which holds a target pose instead of streaming deltas:
    the relative IK of ``so101_ik`` adds each delta to the *measured* pose, so a held target would drift off the
    reachable set as the 5-DoF arm falls short of it; absolute commands pull it back every step. Keyboard and
    spacemouse stream deltas, so they stay with ``so101_ik``.
    """

    name = registry_name = "so101_abs_ik"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.action_config.arm_action.controller.use_relative_mode = False  # 7-dim command: position + quaternion
        self.action_config.arm_action.scale = 1.0  # the scale multiplies the whole command, quaternion included
        self.event_config.reseed_gamepad_target = EventTermCfg(func=reseed_natural_gamepads, mode="reset")
