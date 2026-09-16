#!/usr/bin/env bash
# 评测 G1 Mimic(motion tracking)policy —— 固化版
# 入口是 tasks/tracking/eval.py,环境修复与 tasks/locomotion/run_eval.sh 保持一致,不用每次现拼。
#
#   1. EULA 交互卡死        -> EULA_ACCEPTED 标记 + OMNI_KIT_ACCEPT_EULA=yes
#   2. RTX 渲染层崩溃       -> tasks/tracking/eval.py 内部固定用 headless.nortx.kit
#   3. libxml2.so.2 缺失    -> LD_LIBRARY_PATH 注入 ~/.local/lib-compat
#   4. checkpoint 相对路径不认 -> tasks/tracking/eval.py 内部转绝对路径
#
# 用法(从任意 CWD 均可):
#   bash tasks/tracking/run_eval.sh [ckpt] [extra args...]
#   不传 ckpt 时自动取 mimic_dance_102 下最新一次 run 的最后一个 model_*.pt
# 例:
#   bash tasks/tracking/run_eval.sh
#   bash tasks/tracking/run_eval.sh logs/rsl_rl/unitree_g1_29dof_mimic_dance_102/2026-09-15_15-19-05/model_2999.pt --num_envs 32
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS="$(cd "$HERE/../.." && pwd)"   # 工作区根(含 .venv / logs)
cd "$WS"

RUNS="$WS/logs/rsl_rl/unitree_g1_29dof_mimic_dance_102"
if [ "${1:-}" != "" ] && [ -f "${1:-}" ]; then
  CKPT="$1"
  shift
else
  LATEST_RUN="$(ls -1dt "$RUNS"/*/ 2>/dev/null | head -1)"
  [ -n "$LATEST_RUN" ] || { echo "找不到 run 目录: $RUNS" >&2; exit 1; }
  CKPT="$(ls -1 "$LATEST_RUN"model_*.pt 2>/dev/null | sort -V | tail -1)"
  [ -n "$CKPT" ] || { echo "找不到 checkpoint: ${LATEST_RUN}model_*.pt" >&2; exit 1; }
fi

# --- 环境修复(顺序不可省) ---
export ACCEPT_EULA=Y
export OMNI_KIT_ACCEPT_EULA=yes
export OMNI_TELEMETRY_ENABLE=0
export PRIVACY_CONSENT=Y
export LD_LIBRARY_PATH="/home/wolllf/.local/lib-compat:${LD_LIBRARY_PATH:-}"

# EULA 标记兜底(kernel 二次检查会读这个文件)
EULA_MARK="/home/wolllf/.cache/uv/archive-v0/Ohn8whtnHgzK2Azx/omni/EULA_ACCEPTED"
if [ ! -f "$EULA_MARK" ]; then
  mkdir -p "$(dirname "$EULA_MARK")"
  printf 'yes' > "$EULA_MARK"
fi

# --- venv ---
if [ -f .venv/bin/activate ]; then
  source .venv/bin/activate
fi

LOG="logs/mimic_eval_$(date +%Y%m%d_%H%M%S).log"
echo "checkpoint: $CKPT"
echo "log:        $LOG"
echo

# -u 关掉 Python 的块缓冲:否则 stdout 走管道时 print 会攒在 4KB 缓冲里,
# 进程被信号杀掉时全部丢失,只剩 Kit 的 C++ 日志,极难排查。
set +e
python -u "$HERE/eval.py" --checkpoint "$CKPT" "$@" 2>&1 | tee "$LOG"
rc=$?
set -e

echo
echo "exit code: $rc"
exit "$rc"
