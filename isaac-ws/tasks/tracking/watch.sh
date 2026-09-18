#!/usr/bin/env bash
# 看 mimic 训练进度。
#   bash tasks/tracking/watch.sh       # 快照:进程 + GPU + 最新一次迭代
#   bash tasks/tracking/watch.sh -f    # 持续跟随(Ctrl-C 退出)
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"

LOG="$(ls -1t "$ROOT"/logs/mimic_dance102_train_*.log 2>/dev/null | head -1)"
if [ -z "$LOG" ]; then
    echo "找不到训练日志: $ROOT/logs/mimic_dance102_train_*.log" >&2
    exit 1
fi

# 去掉 ANSI 颜色码,并滤掉 Kit 每次启动都刷的几百行无关警告
clean() { sed 's/\x1b\[[0-9;]*m//g' "$1" | grep -vE "Warning|mismatched|FabricManager"; }

if [ "${1:-}" = "-f" ]; then
    echo "跟随 $LOG   (Ctrl-C 退出)"
    echo
    clean "$LOG" | tail -n +1 -f \
        | grep -E "Learning iteration|Mean reward|Mean episode length|Computation|Iteration time|Total timesteps|ETA"
    exit 0
fi

echo "日志: $LOG"
echo
echo "── 进程 / GPU ──"
PID="$(pgrep -f 'rsl_rl/train.py' | head -1)"
if [ -n "$PID" ]; then
    ps -o pid,etime,pcpu,rss --no-headers -p "$PID" \
        | awk '{printf "  PID %-7s 已运行 %-9s CPU %s%%  内存 %.1f GB\n", $1, $2, $3, $4/1048576}'
else
    echo "  训练进程已不在(跑完了或被 kill 了)"
fi
nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv,noheader \
    | awk -F', ' '{printf "  GPU %-5s显存 %-10s温度 %s\n", $1, $2, $3}'

echo
echo "── 最新一次迭代 ──"
clean "$LOG" | awk '/Learning iteration/{blk=""} {blk = blk $0 "\n"} END{print blk}'
