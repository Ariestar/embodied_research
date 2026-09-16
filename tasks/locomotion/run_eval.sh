#!/usr/bin/env bash
# 评测 G1 velocity policy —— 固化版（Isaac Lab 2.3 / Isaac Sim 5.1 host 栈）
#
# 之前踩过的坑，全部在这里一次性解决，不用每次现拼：
#   1. EULA 交互卡死   -> EULA_ACCEPTED 标记 + OMNI_KIT_ACCEPT_EULA=yes
#   2. RTX 渲染层崩溃  -> 用 isaaclab.python.headless.nortx.kit（不初始化 RTX）
#   3. omni.kit.widget.toolbar 缺失 -> tasks/locomotion/eval.py 内强制 headless=True
#   4. libxml2.so.2 缺失（URDF 加载失败） -> LD_LIBRARY_PATH 注入 ~/.local/lib-compat
#
# 用法（从任意 CWD 均可）：
#   bash tasks/locomotion/run_eval.sh <ckpt> [extra args...]
# 例：
#   bash tasks/locomotion/run_eval.sh logs/rsl_rl/unitree_g1_29dof_velocity/2026-09-09_22-18-51/model_9800.pt
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS="$(cd "$HERE/../.." && pwd)"   # 工作区根（含 .venv / logs）
cd "$WS"

CKPT="${1:?用法: bash tasks/locomotion/run_eval.sh <ckpt> [extra args...]}"
shift

# --- 环境修复（顺序不可省） ---
export ACCEPT_EULA=Y
export OMNI_KIT_ACCEPT_EULA=yes
export OMNI_TELEMETRY_ENABLE=0
export PRIVACY_CONSENT=Y
export LD_LIBRARY_PATH="/home/wolllf/.local/lib-compat:${LD_LIBRARY_PATH:-}"

# EULA 标记兜底（kernel 二次检查会读这个文件）
EULA_MARK="/home/wolllf/.cache/uv/archive-v0/Ohn8whtnHgzK2Azx/omni/EULA_ACCEPTED"
if [ ! -f "$EULA_MARK" ]; then
  mkdir -p "$(dirname "$EULA_MARK")"
  printf 'yes' > "$EULA_MARK"
fi

# --- venv ---
if [ -f .venv/bin/activate ]; then
  source .venv/bin/activate
fi

exec python "$HERE/eval.py" --ckpt "$CKPT" --accept-eula "$@"
