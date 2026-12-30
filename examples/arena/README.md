# SO-101 in Isaac Lab Arena

The SO-101 on a table with a cube to lift, in Arena's lift task: a minimal Arena environment for the
[isaaclab-so101](../../README.md) embodiments. Teleoperate the arm, record demonstrations, or smoke-test every
embodiment headless.

| File | Purpose |
|------|---------|
| [`setup.sh`](setup.sh) | Builds and activates the environment that runs everything here |
| [`so101_table.py`](so101_table.py) | The Arena environment; copy it to [start your own](#your-own-environment) |
| [`pyproject.toml`](pyproject.toml) | Packages the environment as an Arena plugin, so that Arena finds it by name |
| [`smoke_test.py`](smoke_test.py) | Headless checks of every embodiment |
| [`natural_tour.py`](natural_tour.py) | The [natural gamepad layout](../../README.md#natural-gamepad-layout) on a scripted gamepad, recorded |

## Quick start

`setup.sh` clones [IsaacLab-Arena](https://github.com/isaac-sim/IsaacLab-Arena) at a pinned commit into
`IsaacLab-Arena/`, runs `uv sync` there (Isaac Sim, Isaac Lab from Arena's submodule and Arena, from Arena's own
lock), installs isaaclab-so101 from `../..` and this example editable into that environment, and activates it. No
Docker.

Requirements: Linux x86_64, a GPU that
[Isaac Sim 6.2 supports](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/requirements.html) with NVIDIA
driver 580 or newer, [uv](https://docs.astral.sh/uv/getting-started/installation/), git, CMake and a C++ compiler
(some of Arena's dependencies build from source), and about 40 GB of disk. Arena syncs only with the uv version it
pins; `setup.sh` runs that one through `uvx`, whichever you have installed.

```bash
cd examples/arena
source ./setup.sh                          # the first run downloads Isaac Sim, about 10 GB; later runs only activate
python smoke_test.py                       # headless: builds the env with each embodiment, steps it, checks the reset
python natural_tour.py --out /tmp/so101    # headless: plays the natural gamepad layout and records it
```

Isaac Sim asks you to accept its EULA on first start. `OMNI_KIT_ACCEPT_EULA=YES` accepts it without the prompt:
copy [`.env.example`](../../.env.example) to `.env` in the repo root, set it there, and load it into your shell with
`set -a; source ../../.env; set +a` (uv does not read `.env` on its own).
`source ./setup.sh --leader` adds the `leader` extra (lerobot) for a physical leader arm; `--force` re-syncs.

`natural_tour.py` records the embodiment's two cameras, a plot of the commanded and measured TCP and the numbers
behind it; `showcase/test_natural_gamepad.py` turns them into a verdict (see [Showcase](../../README.md#showcase)).

## Teleoperate

Arena environments run through Isaac Lab's own scripts: `--external_callback` names a function that registers the
Arena environment given by `--task` with Isaac Lab. Arena knows `so101_table` because this example is an Arena plugin,
which `setup.sh` installs. The flags the environment defines (`SO101TableEnvironmentCfg` in `so101_table.py`) are
accepted next to Isaac Lab's own. This opens the Isaac Sim window; the keyboard bindings print in the terminal.

```bash
python IsaacLab-Arena/submodules/IsaacLab/scripts/environments/teleoperation/teleop_se3_agent.py --viz kit \
  --external_callback isaaclab_arena.environments.isaaclab_interop.environment_registration_callback \
  --task so101_table --embodiment so101_ik --teleop_device keyboard
```

The first launch compiles RTX shaders, which can take several minutes with no terminal output after
`AppLauncher initialization complete`. Pairings:

| `--embodiment` | `--teleop_device` |
|---|---|
| `so101_abs_ik` | `so101_gamepad` (the [natural layout](../../README.md#natural-gamepad-layout): pan, reach, lift, lean, spin) |
| `so101_ik` | `keyboard`, `spacemouse`, `so101_gamepad` (Isaac Lab's SE(3) layout) |
| `so101_abs_joint` | `so101_leader` (a physical leader arm; add `--leader_port /dev/ttyACM0`) |

`--teleop_device` is read twice: Arena's callback builds that device for the chosen embodiment into the environment
config, and Isaac Lab's script then picks it up from there by the same name.

## Record demonstrations

Same flags, with Isaac Lab's recorder and where to write the HDF5 file:

```bash
python IsaacLab-Arena/submodules/IsaacLab/scripts/tools/record_demos.py --viz kit \
  --external_callback isaaclab_arena.environments.isaaclab_interop.environment_registration_callback \
  --task so101_table --embodiment so101_abs_ik --teleop_device so101_gamepad \
  --dataset_file datasets/so101_lift.hdf5 --num_demos 5
```

For a LeRobot dataset instead, see [Recording LeRobot datasets](../../README.md#recording-lerobot-datasets)
in the main README.

## Your own environment

Copy `so101_table.py` and `pyproject.toml`. Rename the environment, the module and, in `pyproject.toml`, the project
too, or the copy replaces this example when you install it. With the environment active, install it with
`uv pip install -e <directory>`.

`@register_environment` puts the class in Arena's registry under its `name`, and the `isaaclab_arena.plugins` entry
point makes Arena import the module. Arena reads entry points from the installed package, so install it again after
changing them. The SO-101 needs no code of its own: isaaclab-so101 is a plugin too, so `so101_ik` and the others are
there by name.

## Arena version

`ARENA_REV` in `setup.sh` pins the IsaacLab-Arena commit (v0.4.0: the head of `release/0.4.0`, 2026-12-11; Arena
tags no releases). Arena pins Isaac Lab through its `submodules/IsaacLab` and Isaac Sim through its `uv.lock`, so that
one SHA fixes the whole stack: here Isaac Lab 3.0.0 and Isaac Sim 6.2. The clone is
blobless and leaves Arena's LFS files (docs images, test data) as pointers: about 200 MB with the Isaac Lab
submodule. To move the pin, change `ARENA_REV` and source the script again; it checks the managed clone out at the
new commit and re-syncs. `ARENA_DIR=/path/to/IsaacLab-Arena` uses a checkout of your own instead, at whatever
commit it is on.

`pyproject.toml` only packages the example; there is no `uv sync` to run here. Arena installs Isaac Lab editable from
its submodule, which only Arena's own environment can do.
