#!/usr/bin/env bash
# 起一个常驻的 Isaac Sim 6.0 + Isaac Lab 3.x(beta) 容器, 用于 RTX 渲染你 5.1 训的 G1 policy。
# 固化所有踩过的坑(2026-09-10 实测):
#   - 挂载目录必须对容器内 isaac-sim(uid 1234)可写 -> 用 777 的 ~/docker/isaac-sim/ws
#   - 不要挂 ~/Research(owner 是 host wolllf/1000, 容器 1234 写不进)
#   - 缓存卷用本机 777 目录 bind mount 到 kit/cache + ComputeCache(不要用 docker 命名卷)
#   - 关 telemetry 省启动阻塞
#   - 起 bash 常驻, 之后用 docker exec 跑脚本(不要 --entrypoint/CMD, 会被 runheadless.sh 吞输出)
set -euo pipefail

IMAGE="${ISAAC_IMAGE:-nvcr.io/nvidia/isaac-sim:6.0.0}"
WS="${ISAAC_WS:-$HOME/docker/isaac-sim/ws}"
CACHE="${ISAAC_CACHE:-$HOME/docker/isaac-sim/cache/main6}"
CCACHE="${ISAAC_CCACHE:-$HOME/docker/isaac-sim/cache/computecache6}"
NAME="${ISAAC_IL3_NAME:-isaac_rtx}"

mkdir -p "$WS" "$CACHE" "$CCACHE"
chmod 777 "$WS" "$CACHE" "$CCACHE"

docker rm -f "$NAME" 2>/dev/null || true
docker run -d --name "$NAME" --device nvidia.com/gpu=all \
  -e ACCEPT_EULA=Y -e OMNI_KIT_ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y \
  -e NVIDIA_DRIVER_CAPABILITIES=graphics,compute,utility \
  -e OMNI_TELEMETRY_ENABLE=0 \
  -v "$CACHE:/isaac-sim/kit/cache" \
  -v "$CCACHE:/isaac-sim/kit/.nv/ComputeCache" \
  -v "$WS:/workspace:rw" \
  "$IMAGE" \
  bash -lc 'while true; do sleep 3600; done'

echo "container $NAME up. 进容器跑:"
echo "  docker exec -it $NAME bash"
echo "工作区已挂在 /workspace (源码/checkpoint/脚本都在里面)"
