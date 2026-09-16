#!/usr/bin/env bash
# Isaac Sim 6.0 RTX — 标准启动器（最佳实践，已实测可用）
#
# 解决的核心坑（RTX 5060 Ti / Blackwell / sm_120 本机）：
#   1. 容器固定以 isaac-sim (uid 1234) 运行，--user 改不了（runheadless.sh 是 1234 所有）。
#   2. 挂载目录必须对 1234 可写，否则结果文件/RTX shader 缓存写不进 -> 表现成" hang / 渲染不出图"。
#   3. RTX 必须走 Replicator offscreen 路径捕获（视口 swapchain 在 headless 下不稳）。
#
# 三个正确做法：
#   - 工作目录用 777 的 ~/docker/isaac-sim/ws 挂 /workspace（不要直接挂 ~/Research）
#   - 缓存用本机 777 目录 bind mount 到 /isaac-sim/kit/cache 和 .../.nv/ComputeCache
#     （不要用 docker 命名卷——命名卷缺镜像预置缓存结构，RTX HydraEngine 会 failed creating scene renderer）
#   - 关 telemetry（省启动阻塞）：OMNI_TELEMETRY_ENABLE=0
#
# 用法：
#   bash run_isaac_rtx.sh <your_script.py> [extra docker args...]
set -euo pipefail

IMAGE="${ISAAC_IMAGE:-nvcr.io/nvidia/isaac-sim:6.0.0}"
WS="${ISAAC_WS:-$HOME/docker/isaac-sim/ws}"
CACHE="${ISAAC_CACHE:-$HOME/docker/isaac-sim/cache/main6}"
CCACHE="${ISAAC_CCACHE:-$HOME/docker/isaac-sim/cache/computecache6}"
NAME="${ISAAC_NAME:-isaac_rtx}"

# 确保挂载点存在且对容器内 isaac-sim (uid 1234) 可写
mkdir -p "$WS" "$CACHE" "$CCACHE"
chmod 777 "$WS" "$CACHE" "$CCACHE"

if ! docker info >/dev/null 2>&1; then
    echo "Docker daemon 不可访问。请重新登录或 newgrp docker。" >&2
    exit 1
fi

echo "== Isaac Sim ($IMAGE) : 挂载 WS=$WS CACHE=$CACHE =="
docker run --rm --name "$NAME" --device nvidia.com/gpu=all \
    -e ACCEPT_EULA=Y -e OMNI_KIT_ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y \
    -e NVIDIA_DRIVER_CAPABILITIES=graphics,compute,utility \
    -e OMNI_TELEMETRY_ENABLE=0 \
    -v "$CACHE:/isaac-sim/kit/cache" \
    -v "$CCACHE:/isaac-sim/kit/.nv/ComputeCache" \
    -v "$WS:/workspace:rw" \
    "$IMAGE" \
    bash -lc 'while true; do sleep 3600; done'
