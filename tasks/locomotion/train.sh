#!/usr/bin/env bash
# G1 29-DoF 速度控制训练（headless，本机 RTX 5060 Ti）
#
# 只做两件事本机必需的事：
#   1. 设 Ubuntu 26 兼容库 + Isaac Sim EULA 变量（否则起不来）
#   2. 把输出落盘到 logs/train_<ts>.log
# 其余参数原样透传给官方 train.py，不覆盖任何默认（env 数/迭代次数由你决定）。
#
# 用法（从任意 CWD 均可）：
#   bash tasks/locomotion/train.sh
#   bash tasks/locomotion/train.sh --num_envs 4096 --max_iterations 5000
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

# 本机必需：Ubuntu 26 兼容库（裸机 libxml2/libicu 太新）
if [[ -d "${HOME}/.local/lib-compat" ]]; then
    export LD_LIBRARY_PATH="${HOME}/.local/lib-compat${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi
# 本机必需：Isaac Sim 免交互 EULA
export ACCEPT_EULA=Y OMNI_KIT_ACCEPT_EULA=Y PRIVACY_CONSENT=Y

# EULA 标记兜底：该文件位于 uv cache 内，uv cache clean 之后会被清掉（见 run_eval.sh）
EULA_MARK="${HOME}/.cache/uv/archive-v0/Ohn8whtnHgzK2Azx/omni/EULA_ACCEPTED"
if [ ! -f "$EULA_MARK" ]; then
    mkdir -p "$(dirname "$EULA_MARK")"
    printf 'yes' > "$EULA_MARK"
fi

LOG="logs/train_$(date +%Y%m%d_%H%M%S).log"
mkdir -p logs

exec .venv/bin/python ../unitree_rl_lab/scripts/rsl_rl/train.py \
    --headless --task Unitree-G1-29dof-Velocity "$@" \
    2>&1 | tee "$LOG"
