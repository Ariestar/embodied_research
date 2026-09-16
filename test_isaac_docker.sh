#!/usr/bin/env bash
# 容器内 Isaac Sim 5.1 验证 — NGC 官方镜像 + cache 挂载
# 前提: docker 组已生效 (重新登录) 或在命令前加 sudo
# 运行: bash ~/Research/test_isaac_docker.sh
set -euo pipefail

IMAGE=nvcr.io/nvidia/isaac-sim:5.1.0
mkdir -p ~/docker/isaac-sim/cache/main ~/docker/isaac-sim/cache/computecache ~/docker/isaac-sim/logs

if ! docker info >/dev/null 2>&1; then
    echo "无法访问 Docker daemon。请重新登录（或运行 newgrp docker）后再执行此脚本。" >&2
    exit 1
fi

echo "== 1/3 拉取镜像 (~7GB, 首次较慢) =="
docker pull $IMAGE

echo "== 2/3 headless PXR 启动测试 =="
# The RTX 5060 Ti is outside Isaac Sim's documented RTX GPU matrix.  Use the
# workspace's PXR/Hydra experience for the supported physics-only smoke test;
# an RTX test is intentionally kept separate (see diag_isaac_docker.sh).
# 容器内 python 可能是 /isaac-sim/python.sh (5.x) 或 python3; 两个都试
docker run --rm --device nvidia.com/gpu=all \
    -e ACCEPT_EULA=Y -e OMNI_KIT_ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y \
    -v ~/docker/isaac-sim/cache/main:/isaac-sim/kit/cache:rw \
    -v ~/docker/isaac-sim/cache/computecache:/isaac-sim/kit/.nv/ComputeCache:rw \
    -v ~/docker/isaac-sim/logs:/isaac-sim/kit/logs:rw \
    -v ~/Research:/workspace:rw \
    $IMAGE \
    bash -lc '
if [ -x /isaac-sim/python.sh ]; then PY=/isaac-sim/python.sh; else PY=python3; fi
echo "using python: $PY"
cd /workspace
$PY - <<PYEOF 2>&1 | tail -5
from isaacsim import SimulationApp
app = SimulationApp({"headless": True, "experience": "/workspace/isaacsim.nortx.kit"})
print("ISAAC_SIM_IN_DOCKER_OK")
app.close()
PYEOF
'

echo "== 3/3 torch GPU 检查 =="
docker run --rm --device nvidia.com/gpu=all -e ACCEPT_EULA=Y -e OMNI_KIT_ACCEPT_EULA=Y \
    -v ~/Research:/workspace:rw \
    $IMAGE \
    bash -lc '
if [ -x /isaac-sim/python.sh ]; then PY=/isaac-sim/python.sh; else PY=python3; fi
$PY -c "import torch; print(\"torch:\", torch.__version__, \"| cuda:\", torch.cuda.is_available())"
'

echo "== 完成 =="
