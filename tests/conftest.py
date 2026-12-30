from __future__ import annotations

import copy
import dataclasses
import importlib
import inspect
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest

# isaaclab_so101 modules that import Isaac Sim / Isaac Lab / Arena at module level.
# ``embodiments`` is one because its __init__ imports ``embodiments.so101``.
_ISAAC_DEPENDENT = (
    "assets",
    "cameras",
    "gamepad_device",
    "leader_device",
    "devices",
    "retargeters",
    "embodiments",
    "embodiments.so101",
    "embodiments.reachability",
)


def _module(name: str) -> ModuleType:
    """Stub module that returns a (cached) MagicMock for any attribute not set on it."""
    mod = ModuleType(name)
    mocks: dict[str, MagicMock] = {}

    def __getattr__(attr: str):
        if attr.startswith("__"):
            raise AttributeError(attr)
        return mocks.setdefault(attr, MagicMock(name=f"{name}.{attr}"))

    mod.__getattr__ = __getattr__
    return mod


def _configclass(cls):
    """Isaac Lab's ``configclass`` as far as the tests need it: a dataclass that deep-copies
    its non-class defaults for every instance, so instances never share a default."""
    for key in inspect.get_annotations(cls):
        value = cls.__dict__.get(key, dataclasses.MISSING)
        if value is not dataclasses.MISSING and not isinstance(value, (dataclasses.Field, type)):
            setattr(cls, key, dataclasses.field(default_factory=lambda value=value: copy.deepcopy(value)))
    return dataclasses.dataclass(cls)


def _identity(cls):
    return cls


def _reset_joints_by_offset(env, env_ids, position_range, velocity_range, asset_cfg=None):
    """Plain function, so config deep copies keep it (as they keep Isaac Lab's)."""


@pytest.fixture
def isaac(monkeypatch):
    """Import the Isaac-dependent isaaclab_so101 modules against stubbed Isaac Sim / Lab / Arena.

    Returns a namespace of the freshly imported modules, by their last name (``isaac.so101``), and the ``carb`` stub.
    Everything, including the ``isaaclab_so101.<module>`` entries in ``sys.modules`` and on the
    package, is restored afterwards.
    """
    pytest.importorskip("torch")
    import isaaclab_so101  # noqa: F401  (pure; loaded first so the submodule attributes set on it get restored)

    class DeviceBase:
        def __init__(self, retargeters=None):
            pass

    @dataclasses.dataclass
    class DeviceCfg:
        sim_device: str = "cpu"

    class TeleopDeviceBase:
        def __init__(self, sim_device=None):
            self.sim_device = sim_device

    class EmbodimentBase:
        def __init__(self, *args, **kwargs):
            self.event_config = None
            self.base_kwargs = kwargs  # what the SO-101 classes pass through
            self.spawn_cfg_addon = copy.deepcopy(kwargs.get("spawn_cfg_addon") or {})
            self.variations = {}

        def get_events_cfg(self):
            return self.event_config

        def get_scene_cfg(self):
            return self.scene_config

        def add_camera_variations(self, camera_rig):
            pass

        def add_variation(self, variation):
            self.variations[variation.name] = variation

        def set_joint_initial_pos(self, joint_pos):
            self.joint_initial_pos = dict(joint_pos)

    @dataclasses.dataclass
    class VariationBaseCfg:
        enabled: bool = False

    class ChoiceSampler:
        """Arena's, but it hands out its choices in turn rather than at random."""

        choices = ()

        def set_choices(self, choices):
            self.choices = tuple(choices)

        def sample(self, num_samples, env_ids=None):
            return [self.choices[i % len(self.choices)] for i in range(num_samples)]

    class RunTimeVariationBase:
        def __init__(self, cfg, name):
            self.cfg, self.name = cfg, name
            self._sampler = ChoiceSampler()

        def validate_replay_samples(self, samples):
            assert self._sampler.choices, "requires a non-empty 'choices' sequence"
            assert all(sample in self._sampler.choices for sample in samples), "must belong to 'choices'"

    class ParallelJawGripper:
        def get_opening_width_m(self, world):
            return self.get_jaw_gap_m(world)

    class ArenaCameraCfg:
        def set_use_tiled_camera(self, use_tiled_camera):
            pass

    class ObservationGroupCfg:
        pass

    @dataclasses.dataclass
    class ImplicitActuatorCfg:
        """The fields of Isaac Lab's ImplicitActuatorCfg that the SO-101 configs set. A mock would take any name, also
        one that Isaac Lab has removed."""

        joint_names_expr: list[str]
        joint_effort_limit: float
        stiffness: float
        damping: float

    @dataclasses.dataclass
    class UsdFileCfg:
        """The fields of Isaac Lab's UsdFileCfg that the SO-101 configs and tests set."""

        usd_path: str = ""
        activate_contact_sensors: bool = False
        rigid_props: object = None
        articulation_props: object = None
        make_uninstanceable: bool = False
        func: object = "spawn_from_usd"

    @dataclasses.dataclass
    class CuroboEmbodimentCfg:
        """The fields that Arena's CuroboEmbodimentCfg requires."""

        robot_cfg_template: str
        robot_urdf: str
        robot_name: str
        ee_link_name: str
        gripper_joint_names: list[str]
        gripper_open_joint_pos: dict[str, float]
        gripper_closed_joint_pos: dict[str, float]
        hand_link_names: list[str]

    curobo_cfgs = {}

    def register_curobo_cfg(embodiment_name, cfg):
        assert embodiment_name not in curobo_cfgs, f"already registered for embodiment '{embodiment_name}'"
        curobo_cfgs[embodiment_name] = cfg

    # Attributes the tests rely on. Anything else these modules import is a MagicMock.
    real_attrs = {
        "isaaclab.devices.device_base": {"DeviceBase": DeviceBase, "DeviceCfg": DeviceCfg},
        "isaaclab.envs.mdp": {"reset_joints_by_offset": _reset_joints_by_offset},
        "isaaclab.managers": {
            "EventTermCfg": SimpleNamespace,
            "ObservationGroupCfg": ObservationGroupCfg,
            "SceneEntityCfg": lambda name, **kwargs: SimpleNamespace(name=name, **kwargs),
        },
        # Imported as ``from isaaclab.utils.configclass import configclass``: ``isaaclab.utils`` is a lazy
        # package, and its ``configclass`` attribute becomes the submodule once anything imports that directly.
        "isaaclab.utils.configclass": {"configclass": _configclass},
        "isaaclab_arena.assets.device_library": {"TeleopDeviceBase": TeleopDeviceBase},
        "isaaclab_arena.assets.register": {
            "register_asset": _identity,
            "register_device": _identity,
            "register_retargeter": _identity,
        },
        "isaaclab_arena.assets.retargeter_library": {"RetargetterBase": object},
        "isaaclab_arena.embodiments.embodiment_base": {"EmbodimentBase": EmbodimentBase},
        "isaaclab_arena.embodiments.gripper": {"ParallelJawGripper": ParallelJawGripper},
        "isaaclab_arena.utils.cameras": {"ArenaCameraCfg": ArenaCameraCfg},
        "isaaclab_arena.variations.variation_base": {
            "RunTimeVariationBase": RunTimeVariationBase,
            "VariationBaseCfg": VariationBaseCfg,
        },
        "isaaclab.actuators": {"ImplicitActuatorCfg": ImplicitActuatorCfg},
        "isaaclab.assets.articulation": {},
        "isaaclab.controllers.differential_ik_cfg": {},
        "isaaclab.devices": {},
        "isaaclab.envs.mdp.actions.actions_cfg": {},
        "isaaclab.sensors": {},
        "isaaclab.sensors.frame_transformer.frame_transformer_cfg": {},
        # ``clone`` as the identity, so the tests see the SO-101's own spawner.
        "isaaclab.sim": {"UsdFileCfg": UsdFileCfg, "clone": _identity},
        "isaaclab.utils.math": {},
        "isaaclab_arena.embodiments.common.arm_mode": {},
        "isaaclab_arena.utils.pose": {},
        "isaaclab_arena.variations.choice_sampler": {},
        "isaaclab_arena_curobo.curobo_embodiment_cfg": {"CuroboEmbodimentCfg": CuroboEmbodimentCfg},
        "isaaclab_arena_curobo.embodiment_curobo_registry": {
            "register_curobo_cfg": register_curobo_cfg,
            "_CUROBO_EMBODIMENT_CFGS": curobo_cfgs,
        },
    }
    # carb.input is unavailable while the isaaclab_so101 modules import, as in Isaac Sim before Kit loads its input
    # plugin: a device must look GamepadInput up when constructed, not at import.
    carb = _module("carb")
    carb_loaded = False

    def _carb_getattr(attr: str, _plain=carb.__getattr__):
        if attr == "input" and not carb_loaded:
            raise AttributeError("carb.input is not loaded yet (Kit's input plugin comes up after import)")
        return _plain(attr)

    carb.__getattr__ = _carb_getattr
    stubs: dict[str, ModuleType | MagicMock] = {"carb": carb, "omni": MagicMock()}
    for name, attrs in real_attrs.items():
        parts = name.split(".")
        for i in range(1, len(parts) + 1):  # the module and its parent packages
            stubs.setdefault(".".join(parts[:i]), _module(".".join(parts[:i])))
        stubs[name].__dict__.update(attrs)
    for name, mod in stubs.items():
        parent, _, child = name.rpartition(".")
        if parent:
            setattr(stubs[parent], child, mod)  # ``import a.b as x`` reads the attribute
        monkeypatch.setitem(sys.modules, name, mod)

    for short in _ISAAC_DEPENDENT:
        full = f"isaaclab_so101.{short}"
        # setitem/setattr first so monkeypatch restores the pre-test state (absent or not), then clear.
        monkeypatch.setitem(sys.modules, full, None)
        del sys.modules[full]
        parent_name, _, attr = full.rpartition(".")
        parent = sys.modules.get(parent_name)  # already cleared for ``embodiments.so101``
        if parent is not None:
            monkeypatch.setattr(parent, attr, None, raising=False)
            delattr(parent, attr)

    modules = {
        short.rpartition(".")[2]: importlib.import_module(f"isaaclab_so101.{short}") for short in _ISAAC_DEPENDENT
    }
    carb_loaded = True  # noqa: F841  (read by _carb_getattr)
    return SimpleNamespace(carb=carb, **modules)
