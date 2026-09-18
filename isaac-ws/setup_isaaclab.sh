#!/usr/bin/env bash
# Isaac Lab 2.3.0 editable 安装进 isaac-ws 项目 venv
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$PATH"

# Isaac Lab 基础包 + 扩展 (顺序: isaaclab -> rl -> assets -> tasks)
# --no-build-isolation: flatdict 依赖 pkg_resources 但没声明 (老包), 需要环境里有 setuptools
uv pip install setuptools
uv pip install --no-build-isolation -e "$HOME/Research/isaaclab-src/source/isaaclab"
uv pip install -e "$HOME/Research/isaaclab-src/source/isaaclab_rl"
uv pip install -e "$HOME/Research/isaaclab-src/source/isaaclab_assets"
uv pip install -e "$HOME/Research/isaaclab-src/source/isaaclab_tasks"
# RSL-RL (训练库). Isaac Lab 2.3's adapter uses the 3.x config schema;
# do not let an unpinned install upgrade it to the incompatible 5.x API.
uv pip install 'rsl-rl-lib==3.0.1'

# unitree_rl_lab
uv pip install -e "$HOME/Research/unitree_rl_lab/source/unitree_rl_lab"
echo "== Isaac Lab installed =="
