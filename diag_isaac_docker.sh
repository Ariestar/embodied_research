#!/usr/bin/env bash
# Isaac Sim 容器崩溃诊断 — 收集关键信息 + 尝试已知 workaround
set -uo pipefail
IMAGE=nvcr.io/nvidia/isaac-sim:5.1.0

echo "=== 0. 环境信息 ==="
docker run --rm --device nvidia.com/gpu=all ubuntu:24.04 bash -c '
echo "容器 Ubuntu: $(. /etc/os-release && echo $VERSION_ID)"
echo "驱动版本 (容器所见): $(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null || echo nvidia-smi failed)"
' 2>&1 | head -5

echo
echo "=== 1. 清空 shader cache 后重试 (cache 损坏是官方论坛常见原因) ==="
mv ~/docker/isaac-sim/cache/main ~/docker/isaac-sim/cache/main.bak.$(date +%s) 2>/dev/null
mkdir -p ~/docker/isaac-sim/cache/main

echo "=== 2. 关闭 crash reporter + 只保留核心日志重试 ==="
docker run --rm --device nvidia.com/gpu=all \
    -e ACCEPT_EULA=Y -e OMNI_KIT_ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y \
    -e NVIDIA_DRIVER_CAPABILITIES=graphics,compute,utility \
    -v ~/docker/isaac-sim/cache/main:/isaac-sim/kit/cache:rw \
    -v ~/Research:/workspace:rw \
    $IMAGE \
    bash -c 'cd /workspace && /isaac-sim/python.sh -c "
from isaacsim import SimulationApp
app = SimulationApp({\"headless\": True, \"enable_crashreporter\": False, \"fast_shutdown\": True})
print(\"ISAAC_SIM_OK\")
app.close()
"' 2>&1 | grep -E 'ISAAC_SIM_OK|Fatal 000|Fatal 001|Fatal 002|Segmentation|Error' | head -10

echo
echo "=== 完成 (把以上输出全部发给 Claude) ==="
