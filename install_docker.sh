#!/usr/bin/env bash
# Docker Engine + NVIDIA Container Toolkit 安装 (Ubuntu 26.04 / resolute, Docker 29.x)
# Docker 29 的 --gpus 走 CDI 注入 → 必须先生成 NVIDIA CDI spec
# 用法: bash ~/Research/install_docker.sh  (需要 sudo 密码)
set -euo pipefail

step() { echo; echo "== $1 =="; }

step "1/6 Docker 官方 apt 源"
if [ -f /etc/apt/keyrings/docker.asc ] && grep -q resolute /etc/apt/sources.list.d/docker.list 2>/dev/null; then
    echo "  已配置, 跳过"
else
    sudo install -m 0755 -d /etc/apt/keyrings
    sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
    sudo chmod a+r /etc/apt/keyrings/docker.asc
    echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu resolute stable" | \
        sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
fi

step "2/6 安装 Docker Engine"
if docker --version &>/dev/null && sudo systemctl is-active docker &>/dev/null; then
    echo "  $(docker --version) 已安装运行, 跳过"
else
    sudo apt-get update -qq
    sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin
    sudo systemctl enable --now docker
fi

step "3/6 用户加入 docker 组 (免 sudo)"
if id -nG "$USER" | grep -qw docker; then
    echo "  已在 docker 组"
else
    sudo usermod -aG docker "$USER"
    echo "  已加入 (重新登录后生效)"
fi

step "4/6 NVIDIA Container Toolkit"
if nvidia-ctk --version &>/dev/null; then
    echo "  已安装 ($(nvidia-ctk --version 2>/dev/null | head -1)), 跳过"
else
    sudo curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
        sudo gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
        sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
        sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list > /dev/null
    sudo apt-get update -qq
    sudo apt-get install -y nvidia-container-toolkit
fi

step "5/6 生成 NVIDIA CDI spec (Docker 29 必需)"
# Docker 29 的 --gpus 走 CDI; 没有这个 spec 会报 "CDI spec not found"
if sudo test -f /etc/cdi/nvidia.yaml; then
    echo "  /etc/cdi/nvidia.yaml 已存在"
else
    sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml
fi
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl reload docker

step "6/6 GPU 冒烟测试"
echo "-- CDI 方式 (Docker 29 推荐):"
sudo docker run --rm --device nvidia.com/gpu=all ubuntu:24.04 nvidia-smi 2>&1 | head -12
echo
echo "== 完成 =="
echo "docker 组重新登录后免 sudo ('newgrp docker' 立即生效)"
echo "容器内 Isaac Sim 验证: 见 ~/Research/README.md"
