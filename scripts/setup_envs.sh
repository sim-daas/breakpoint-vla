#!/usr/bin/env bash
# Build env_arena and env_lerobot identically on any machine (re-runnable), then print a
# fingerprint. Diff the fingerprint across machines to prove the envs match.
# env_arena: Arena release/0.3.1 uv.lock. env_lerobot: envs/env_lerobot.txt (uv pip freeze).
set -euo pipefail
shopt -s inherit_errexit
cd "$(dirname "$0")/.."

CONDA="${CONDA:-$HOME/miniconda3/bin/conda}"
ARENA="${ARENA:-$HOME/IsaacLab-Arena}"
ARENA_REV=c7edf3a9d5  # release/0.3.1, Isaac Lab submodule 91a0906f
PYVER=3.12.15

export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/0.9.26/install.sh | sh

env_python() {  # create the conda env if missing, print its python
  local prefix
  prefix="$("$CONDA" info --base)/envs/$1"
  [ -x "$prefix/bin/python" ] || "$CONDA" create -y -q --override-channels -c conda-forge -n "$1" "python=$PYVER" >&2
  echo "$prefix/bin/python"
}

# env_arena
ARENA_PY="$(env_python env_arena)"
[ -d "$ARENA" ] || git clone https://github.com/isaac-sim/IsaacLab-Arena.git "$ARENA"
[ "$(git -C "$ARENA" rev-parse --short=10 HEAD)" = "$ARENA_REV" ] || git -C "$ARENA" checkout "$ARENA_REV"
git -c url.https://github.com/.insteadOf=git@github.com: -C "$ARENA" submodule update --init  # no GitHub ssh key needed
# Arena's pyproject asks for uv-managed Python only; the conda interpreter overrides that.
(cd "$ARENA" && UV_PROJECT_ENVIRONMENT="$(dirname "$(dirname "$ARENA_PY")")" \
  uv sync --locked --extra dev --python-preference system --python "$ARENA_PY")
uv pip install --python "$ARENA_PY" --no-deps -e .  # piper_twin; uv sync removes it

# env_lerobot
LEROBOT_PY="$(env_python env_lerobot)"
uv pip sync --python "$LEROBOT_PY" envs/env_lerobot.txt

# Fingerprint
for py in "$ARENA_PY" "$LEROBOT_PY"; do
  echo "== $py"
  "$py" - <<'EOF'
import sys
from importlib.metadata import version, PackageNotFoundError
print("python", sys.version.split()[0])
for p in ("torch", "numpy", "isaacsim", "isaaclab", "isaaclab_mimic", "lerobot", "openpi-client"):
    try:
        print(p, version(p))
    except PackageNotFoundError:
        pass
EOF
  echo "freeze sha256 $(uv pip freeze --python "$py" 2>/dev/null | grep -v "^pip[ =@]" | sha256sum | cut -c1-16)"
done
