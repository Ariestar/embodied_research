#!/usr/bin/env bash
# Isaac Sim 6.0.0 RTX rendering smoke test on RTX 5060 Ti (Blackwell / sm_120)
# 目标: 验证 6.0 的 RTX 渲染层在本机现有 595.84 驱动 + kernel 7.0 上能否工作
# 用法: bash ~/Research/test_isaac60_rtx.sh
set -uo pipefail

IMAGE=nvcr.io/nvidia/isaac-sim:6.0.0
mkdir -p ~/docker/isaac-sim/cache/main60 ~/docker/isaac-sim/cache/computecache60 ~/docker/isaac-sim/logs60

if ! docker info >/dev/null 2>&1; then
    echo "Docker daemon 不可访问。请重新登录或 newgrp docker。" >&2
    exit 1
fi

# 确保镜像已就位
if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "== 拉取 $IMAGE (首次 ~7GB) =="
    docker pull "$IMAGE"
fi

echo "== 运行 6.0 RTX 渲染 smoke test =="
docker run --rm --device nvidia.com/gpu=all \
    -e ACCEPT_EULA=Y -e OMNI_KIT_ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y \
    -e NVIDIA_DRIVER_CAPABILITIES=graphics,compute,utility \
    -v ~/docker/isaac-sim/cache/main60:/isaac-sim/kit/cache:rw \
    -v ~/docker/isaac-sim/cache/computecache60:/isaac-sim/kit/.nv/ComputeCache:rw \
    -v ~/docker/isaac-sim/logs60:/isaac-sim/kit/logs:rw \
    -v ~/Research:/workspace:rw \
    $IMAGE \
    bash -lc '
if [ -x /isaac-sim/python.sh ]; then PY=/isaac-sim/python.sh; else PY=python3; fi
echo "using python: $PY"
cd /workspace
$PY /workspace/rtx_smoke_60.py 2>&1
' | tail -40

echo "== 退出码: ${PIPESTATUS[0]} =="
echo "== 检查渲染产物 =="
if [ -f ~/Research/rtx_test.png ]; then
    ls -la ~/Research/rtx_test.png
    python3 - <<PYEOF
import os
from PIL import Image
import statistics
im = Image.open(os.path.expanduser('~/Research/rtx_test.png')).convert('RGB')
px = list(im.getdata())
mn = min(min(r,g,b) for r,g,b in px)
mx = max(max(r,g,b) for r,g,b in px)
print(f"image {im.size} | min={mn} max={mx} -> {'NON-BLACK (RTX rendered)' if mx>20 else 'BLACK/empty (render failed)'}")
PYEOF
else
    echo "rtx_test.png 未生成 — RTX 渲染未成功"
fi
