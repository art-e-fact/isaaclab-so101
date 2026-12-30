#!/usr/bin/env bash
# SO-101 example environment for Isaac Lab Arena, on the host (no Docker).
#
# Clones IsaacLab-Arena at ARENA_REV into ./IsaacLab-Arena, syncs Arena's own uv environment
# (Isaac Sim, Isaac Lab from Arena's submodule, Arena), installs isaaclab-so101 from ../.. and this
# example editable into it, and activates that environment in the current shell.
#
# Must be sourced so the activation sticks:
#   source ./setup.sh
#
# Options:
#   --force    Re-run uv sync and reinstall both packages even if the environment exists
#   --leader   Install isaaclab-so101 with its `leader` extra (lerobot, for a physical leader arm)
#   -h/--help  Show this help
#
# Env: ARENA_DIR — an existing IsaacLab-Arena checkout to use instead of cloning one. Its commit
# is then yours to choose; the example is tested at ARENA_REV.

_setup_main() {
  # IsaacLab-Arena commit this example is tested against (v0.4.0, 2026-12-11). See README "Arena version".
  local ARENA_REV=01700575311cc82960e7db3f3ebafed21f3c77e4
  # A bare `local ARENA_DIR` would hide the caller's ARENA_DIR; copy its value in.
  local ARENA_DIR="${ARENA_DIR:-}"
  local HERE VENV MANAGED=true FORCE=false EXTRAS="" SYNCED=false
  local -a ARENA_UV
  HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
  # A checkout the script made is kept at ARENA_REV; one you point ARENA_DIR at is left alone.
  if [[ -n "${ARENA_DIR}" ]]; then MANAGED=false; else ARENA_DIR="${HERE}/IsaacLab-Arena"; fi
  VENV="${ARENA_DIR}/.venv"

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --force) FORCE=true ;;
      --leader) EXTRAS="[leader]" ;;
      -h|--help)
        sed -n '2,17p' "${BASH_SOURCE[0]}" | sed 's/^# \?//'
        return 0
        ;;
      *)
        echo "setup.sh: unknown option: $1 (try --help)" >&2
        return 2
        ;;
    esac
    shift
  done

  if ! command -v uv >/dev/null 2>&1; then
    echo "setup.sh: uv not found on PATH. Install: https://docs.astral.sh/uv/" >&2
    return 1
  fi

  if [[ ! -f "${ARENA_DIR}/pyproject.toml" ]]; then
    echo "setup.sh: cloning IsaacLab-Arena @ ${ARENA_REV:0:9} into ${ARENA_DIR} ..."
    # Blobless: Arena's history is gigabytes; the checkout fetches only this commit's files. Its LFS
    # files are docs images and test data, so their pointers stay as they are (no git-lfs needed).
    GIT_LFS_SKIP_SMUDGE=1 git clone --filter=blob:none --no-checkout \
      https://github.com/isaac-sim/IsaacLab-Arena.git "${ARENA_DIR}" || return 1
    GIT_LFS_SKIP_SMUDGE=1 git -C "${ARENA_DIR}" checkout -q "${ARENA_REV}" || return 1
  elif [[ "${MANAGED}" == true && "$(git -C "${ARENA_DIR}" rev-parse HEAD)" != "${ARENA_REV}" ]]; then
    # ARENA_REV was bumped: move the managed checkout and re-sync (Arena's lock and Isaac Lab pin change with it).
    echo "setup.sh: moving IsaacLab-Arena to ${ARENA_REV:0:9} ..."
    GIT_LFS_SKIP_SMUDGE=1 git -C "${ARENA_DIR}" fetch -q origin "${ARENA_REV}" || return 1
    GIT_LFS_SKIP_SMUDGE=1 git -C "${ARENA_DIR}" checkout -q "${ARENA_REV}" || return 1
    GIT_LFS_SKIP_SMUDGE=1 git -C "${ARENA_DIR}" submodule update --depth 1 -- submodules/IsaacLab || return 1
    FORCE=true
  fi
  # Isaac Lab is built from Arena's submodule. Arena's .gitmodules points at SSH URLs; use HTTPS.
  if [[ ! -f "${ARENA_DIR}/submodules/IsaacLab/pyproject.toml" ]]; then
    echo "setup.sh: fetching Arena's Isaac Lab submodule ..."
    git -C "${ARENA_DIR}" submodule init -- submodules/IsaacLab || return 1
    git -C "${ARENA_DIR}" config submodule.submodules/IsaacLab.url https://github.com/isaac-sim/IsaacLab.git || return 1
    GIT_LFS_SKIP_SMUDGE=1 git -C "${ARENA_DIR}" submodule update --depth 1 -- submodules/IsaacLab || return 1
  fi

  # In its checkout, Arena accepts one uv version only (`required-version`): run that one, whichever is installed.
  ARENA_UV=(uvx --from "uv$(sed -n 's/^required-version = "\(.*\)"$/\1/p' "${ARENA_DIR}/pyproject.toml")" uv)

  if [[ "${FORCE}" == true || ! -x "${VENV}/bin/python" ]]; then
    echo "setup.sh: uv sync in ${ARENA_DIR} (the first run downloads Isaac Sim, about 10 GB) ..."
    (cd "${ARENA_DIR}" && "${ARENA_UV[@]}" sync) || return 1
    SYNCED=true
  fi

  # uv sync removes what Arena's lock doesn't list, so both packages go back in after every sync. Isolated (-I), Python
  # finds so101_table only where it is installed, not in the working directory.
  if [[ "${SYNCED}" == true || -n "${EXTRAS}" ]] || ! "${VENV}/bin/python" -I -c \
    'from importlib.util import find_spec; assert find_spec("isaaclab_so101") and find_spec("so101_table")' 2>/dev/null; then
    echo "setup.sh: installing isaaclab-so101${EXTRAS} from ${HERE}/../.. and the example, editable ..."
    "${ARENA_UV[@]}" pip install --python "${VENV}/bin/python" -e "${HERE}/../..${EXTRAS}" -e "${HERE}" || return 1
  fi

  # shellcheck disable=SC1091
  source "${VENV}/bin/activate" || return 1
  echo "setup.sh: ready — python=$(command -v python), Arena ${ARENA_REV:0:9} in ${ARENA_DIR}"
}

# Refuse bare execution: activation must apply to the caller's shell.
if [[ "${BASH_SOURCE[0]:-}" == "${0}" ]]; then
  echo "setup.sh: source this script instead of executing it:" >&2
  echo "  source ./setup.sh" >&2
  exit 1
fi

_setup_main "$@"
_setup_rc=$?
unset -f _setup_main
return "${_setup_rc}"
