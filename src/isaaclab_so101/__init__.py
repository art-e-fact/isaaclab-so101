"""SO-101 for Isaac Lab and Isaac Lab Arena.

Arena: Arena (0.4.0 or later) imports the embodiments, teleop devices and retargeters through this package's
``isaaclab_arena.plugins`` entry points, so installing the package is enough.
Isaac Lab alone: import the robot configs from :mod:`isaaclab_so101.assets` after the app starts.
The constants below are pure Python and safe to import anywhere.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from isaaclab_so101.constants import (
    ARM_JOINT_NAMES,
    CAMERA_BOARD_FRONT,
    CAMERA_OBJECTIVE_AXIS,
    CUROBO_ROBOT_YML,
    HOME_JOINT_POS,
    JAW_CLOSE_RAD,
    JAW_OPEN_RAD,
    JOINT_LIMITS_DEG,
    JOINT_LIMITS_RAD,
    PAN_AXIS_XY,
    PRINTED_MATERIAL,
    SIM_JOINT_NAMES,
    TCP_OFFSET,
    USD_PATH,
)

try:
    __version__ = version("isaaclab-so101")
except PackageNotFoundError:  # running from a source tree without install
    __version__ = "0.0.0+unknown"

__all__ = [
    "ARM_JOINT_NAMES",
    "CAMERA_BOARD_FRONT",
    "CAMERA_OBJECTIVE_AXIS",
    "CUROBO_ROBOT_YML",
    "HOME_JOINT_POS",
    "JAW_CLOSE_RAD",
    "JAW_OPEN_RAD",
    "JOINT_LIMITS_DEG",
    "JOINT_LIMITS_RAD",
    "PAN_AXIS_XY",
    "PRINTED_MATERIAL",
    "SIM_JOINT_NAMES",
    "TCP_OFFSET",
    "USD_PATH",
    "__version__",
    "register",
]

_REGISTERED = False


def register() -> None:
    """Register the embodiments, devices and retargeters now, as Arena's plugin loader does on its first registry
    lookup. Only code from before Arena loaded plugins needs it."""
    global _REGISTERED
    if _REGISTERED:
        return
    from isaaclab_so101 import devices as _devices  # noqa: F401
    from isaaclab_so101 import retargeters as _retargeters  # noqa: F401
    from isaaclab_so101.embodiments import so101 as _so101  # noqa: F401

    _REGISTERED = True
