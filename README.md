# Research — 机器人运动控制方向工作区

> 📖 **学习指南与配置流程详见 [GUIDE.md](./GUIDE.md)**

## 关于本仓库

这是 `~/Research` 工作区的公开存档，含：

| 路径 | 内容 |
|---|---|
| `isaac-ws/` | 运行工作区：G1 速度控制 + motion tracking（Mimic）的训练/评测脚本、实验笔记与结果图 |
| `gmr/` | 人体动作重定向（GMR）的运行环境 |
| `docs/` | 调研文档（具身智能 RSI 方向） |
| `GUIDE.md` / `README.md` | 学习路线与配置说明 |
| `*.sh` | 容器/驱动诊断、Isaac Sim 6.0 RTX 启动器 |

**⚠️ 不是开箱可跑的。** 训练与评测脚本依赖以下**同级的独立上游仓库**（各有自己的远端），
需要先自行 clone 到本仓库根目录的**同级**位置：

| 依赖 | 用途 |
|---|---|
| `isaaclab-src/` | Isaac Lab 2.3 源码（editable 引用） |
| `unitree_rl_lab/` | G1 任务定义（locomotion + motion tracking） |
| `unitree_ros/` | G1 URDF / meshes |
| `gmr-src/` | GMR 重定向源码（`gmr/` editable 引用） |

> ⚠️ `unitree_rl_lab/` 还需 **4 处本机适配改动**才能跑通 —— 其中包含 velocity 训练能收敛的关键：
> `PolicyCfg` 缺了 `base_lin_vel` 观测项（policy 看不到自身水平速度却要跟踪速度指令，
> 表现为"站不起来 + reward 退化"，极易误判为训练不足）。已导出为
> [`isaac-ws/docs/notes/07_unitree_rl_lab_local_changes.patch`](./isaac-ws/docs/notes/07_unitree_rl_lab_local_changes.patch)。

环境用 uv 按 `isaac-ws/pyproject.toml` 重建（Isaac Sim 5.1 + Isaac Lab 2.3，约 19 GB）。
**训练产物未纳入本仓库**（`isaac-ws/logs/`、`outputs/` 已忽略），因此仓库里只有脚本、笔记与
已训练结果的图表，没有 checkpoint。

## 环境管理约定

- **Node/通用工具**: [mise](https://mise.jdx.dev/) (`~/.config/mise/config.toml` + 本目录 `mise.toml`)
- **Python**: 各项目独立 uv 管理 (`pyproject.toml` + `uv.lock`)，进入项目目录后 `uv run` / `uv sync`
- **前端/TS**: bun (brew)
- **容器**: Docker + NVIDIA Container Toolkit (Isaac Sim 运行环境, 见下)

## ⚠️ Isaac Sim 运行环境 (重要)

系统是 **Ubuntu 26.04 (glibc 2.43)**，Isaac Sim 5.1 官方只支持 22.04/24.04。
裸机启动 Isaac Sim 会在 RTX 渲染插件 (`librtx.scenedb.plugin.so` → boost fiber `make_fcontext`) 稳定 segfault，
**RTX 模式建议用 Docker 隔离用户态库** (Ubuntu 24.04 base + NVIDIA GPU 直通)。本机已验证 PXR/Hydra physics-only 模式可在兼容库下运行；Docker 不能绕过 GPU 型号支持限制。当前 RTX 5060 Ti 不在 Isaac Sim 5.1/6.0.1 官方列举的 GPU 中，RTX 初始化仍可能崩溃。

### 一次性安装 (已完成 2026-09-07)

```bash
bash ~/Research/install_docker.sh
```

- Docker Engine (docker-ce, 官方 apt 源) + NVIDIA Container Toolkit
- **Docker 29 的 `--gpus` 走 CDI 注入**，必须有 `/etc/cdi/nvidia.yaml` (脚本已用 `nvidia-ctk cdi generate` 生成)
- GPU 容器写法: `--device nvidia.com/gpu=all` (CDI, 推荐) 或 `--runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=all` (旧式)
- 用户已加 docker 组 (重新登录后免 sudo)

### 日常运行 (Isaac Sim 5.1 官方 NGC 镜像)

```bash
# 首次验证 (~7GB 下载):
bash ~/Research/test_isaac_docker.sh

# 交互进入:
docker run --rm -it --device nvidia.com/gpu=all \
    -e ACCEPT_EULA=Y -e OMNI_KIT_ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y \
    -v ~/docker/isaac-sim/cache/main:/isaac-sim/kit/cache:rw \
    -v ~/docker/isaac-sim/cache/computecache:/isaac-sim/kit/.nv/ComputeCache:rw \
    -v ~/docker/isaac-sim/logs:/isaac-sim/kit/logs:rw \
    -v ~/Research:/workspace:rw \
    nvcr.io/nvidia/isaac-sim:5.1.0 bash
```

Python 依赖配置 (`isaac-ws/` 的 pyproject.toml + uv.lock) 在容器内外通用;
容器内若缺包直接 `pip install` (或 `uv pip install -e`) 即可 — 挂载的源码都在 /workspace。

## 目录结构

| 目录 | 用途 | Python | 框架版本 |
|---|---|---|---|
| `isaac-ws/` | **运行工作区**: G1 速度控制 + Motion Tracking (Mimic)，共用 unitree_rl_lab / isaaclab-src | 3.11 | Isaac Sim 5.1.0 + Isaac Lab 2.3.0 |
| `unitree_rl_lab/` | Unitree RL 环境：**Locomotion(速度控制) + Motion Tracking(Mimic 任务)** 都在这里 | — | Isaac Lab 2.3.0 |
| `gmr/` | 人体动作重定向 (GMR) | 3.11 | MuJoCo 系 (裸机可用 ✅) |
| `isaaclab-src/` | **唯一** Isaac Lab 源码 (v2.3.0 tag, 全工作区共用) | — | — |
| `gmr-src/` | GMR 源码 (gmr/ editable 引用) | — | — |
| `unitree_ros/` | Unitree URDF/meshes (G1 路径已配) | — | — |
| `lerobot/` | LeRobot (MuJoCo 系, 备用) | — | — |
| `g1_force_estimation/` | G1 无传感器接触力估计（NEXT / LETS）复现与仿真训练 | 3.11 | MuJoCo 3.3.7 + PyTorch |

> **版本栈统一说明**: 全工作区只用 **一个 Isaac Lab 源码栈 (2.3.0)**。`unitree_rl_lab` 已内置 G1 29-DoF motion tracking 任务
> (`Unitree-G1-29dof-Mimic-Dance-102` / `-Gangnam-Style`)，与 Locomotion 共用 2.3 栈，无需 BeyondMimic / IL 2.1。
> 旧 4.5+IL2.1 容器方案与 `beyondmimic/` 已于 2026-09-16 删除；当时的本地改动（离线 npz、跳过 WandB）
> 留存于 `isaac-ws/docs/notes/04_beyondmimic_local_npz.patch`。

## 已验证可用的部分

- ✅ GMR: `cd ~/Research/gmr && uv run python -c "import general_motion_retargeting"` (mujoco 3.12 + torch 2.14+cu130, CUDA 正常)
- ✅ GPU: RTX 5060 Ti sm_120, Vulkan 正常, torch 2.7.0+cu128 matmul/MLP 正常 (isaac-ws venv 验证过)
- ✅ isaac-ws venv 完整: isaacsim 5.1.0.0 (nvidia index) + isaaclab 0.47.2 (editable) + rsl-rl-lib 3.0.1 + unitree-rl-lab 0.2.1
- ✅ unitree_rl_lab 内置 Mimic 任务 (Dance-102 / Gangnam-Style) 与 Locomotion 共用 2.3 栈, 无需 IL 2.1 / 4.5 容器
- ⚠️ torch 必须 cu128 (sm_120), cu126 会报 "no kernel image" — 已在 pyproject.toml 固定
- ⚠️ Isaac Sim RTX 裸机启动: Ubuntu 26/glibc 2.43 不在官方支持基线，且 RTX 5060 Ti 不在官方列举 GPU 中；physics-only 训练请使用 `isaacsim.nortx.kit`，RTX/相机请用支持的 GPU + Docker/远程机

## 常用命令 (容器内)

```bash
# 速度控制训练
cd /workspace/isaac-ws
# 裸机 Ubuntu 26：run_isaac.sh 自动加入 lib-compat；容器内也可直接使用 venv/bin/python
./run_isaac.sh ../unitree_rl_lab/scripts/rsl_rl/train.py \
    --headless --experience /workspace/isaacsim.nortx.kit \
    --task Unitree-G1-29dof-Velocity
```

## 踩坑记录

1. **PyPI 上的 isaacsim 5.1.0.0 是坏 stub** — 必须从 pypi.nvidia.com 解析 (uv: nvidia index 放首位 + `first-index` 策略; `[tool.uv.sources]` 只管直接依赖)
2. **flatdict 构建需要 pkg_resources** — `[tool.uv.extra-build-dependencies] flatdict = ["setuptools<81"]`
3. **uv sync 会删掉 lock 外的 editable 包** — editable 源码依赖 (isaaclab 等) 必须声明在 `[tool.uv.sources]`
4. **libxml2.so.2 / libicuuc.so.74 缺失** — 系统库太新, 兼容副本在 `~/.local/lib-compat/` (LD_LIBRARY_PATH 已在容器脚本处理; 裸机需 export)
