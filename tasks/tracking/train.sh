#!/usr/bin/env bash
# G1 29-DoF motion tracking (Mimic Dance-102) 训练 —— headless，本机 RTX 5060 Ti
#
# 与 tasks/locomotion/train.sh 只差两点：
#   - task 换成 Mimic Dance-102
#   - 必须显式指定 no-RTX kit：mimic 任务沿用默认 headless.kit 会在 RTX 初始化时崩
#     （见 GUIDE §4.4）。velocity 那次用的就是默认 headless.kit，训练日志可查。
#
# 复现 2026-09-15 跑完的那次（num_envs 2048 / 3000 iter / seed 42）：
#   bash tasks/tracking/train.sh --num_envs 2048 --max_iterations 3000
# 注意：只跑 3000 iter 远未收敛（agent cfg 默认 30000），结论见 docs/notes/。
#
# 用法（从任意 CWD 均可）：
#   bash tasks/tracking/train.sh --num_envs 2048 --max_iterations 30000
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"   # 工作区根（含 .venv / logs）
REPO="$(cd "$ROOT/.." && pwd)"      # ~/Research
cd "$ROOT"

# 本机必需：Ubuntu 26 兼容库（裸机 libxml2/libicu 太新）
if [[ -d "${HOME}/.local/lib-compat" ]]; then
    export LD_LIBRARY_PATH="${HOME}/.local/lib-compat${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi
# 本机必需：Isaac Sim 免交互 EULA
export ACCEPT_EULA=Y OMNI_KIT_ACCEPT_EULA=Y PRIVACY_CONSENT=Y

# EULA 标记兜底：该文件位于 uv cache 内，uv cache clean 之后会被清掉
EULA_MARK="${HOME}/.cache/uv/archive-v0/Ohn8whtnHgzK2Azx/omni/EULA_ACCEPTED"
if [ ! -f "$EULA_MARK" ]; then
    mkdir -p "$(dirname "$EULA_MARK")"
    printf 'yes' > "$EULA_MARK"
fi

LOG="logs/mimic_dance102_train_$(date +%Y%m%d_%H%M%S).log"
mkdir -p logs

exec .venv/bin/python "$REPO/unitree_rl_lab/scripts/rsl_rl/train.py" \
    --headless \
    --experience "$REPO/isaaclab-src/apps/isaaclab.python.headless.nortx.kit" \
    --task Unitree-G1-29dof-Mimic-Dance-102 "$@" \
    2>&1 | tee "$LOG"
