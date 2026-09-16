# 具身智能运动控制学习指南

> 面向：具身智能实验室控制方向新成员
>
> 主线：状态估计 → 运动规划 → 全身控制 → 强化学习/模仿学习 → Sim2Real
>
> 工作区：`~/Research`；主机器人：Unitree G1 29 DoF；更新：2026-09-07

这份指南不是“把脚本跑起来”的命令清单，而是一条可以产出实验结果的控制学习路线。每个阶段都要求同时完成三件事：读懂一个核心概念、跑通一个最小实验、写下可复现实验记录。遇到仿真崩溃时，先按本文的诊断顺序区分系统库、Python 依赖、资产路径、渲染器和控制代码，不要把它们统称为“环境问题”。

---

## 1. 先建立控制视角

### 1.1 具身智能在控制方向要解决什么

具身智能不是单纯让网络输出动作，而是让一个具有动力学、传感器限制和安全约束的身体，在不确定环境中持续完成任务。控制方向的核心问题可以写成：

```text
目标/指令 ──► 任务规划 ──► 运动规划 ──► 控制器 ──► 执行器/机器人
                  ▲             ▲             │
                  │             │             ▼
              世界模型      状态估计 ◄── 传感器观测
```

在 G1 行走任务中，策略并不直接“控制电机电流”。典型闭环是：

```text
速度指令 (vx, vy, wz)
        ↓
观测 [IMU、关节角/速度、重力方向、历史动作]
        ↓  policy @ 50 Hz
目标关节位置 / 动作残差
        ↓
PD 或阻抗控制器 @ 1 kHz
        ↓
关节力矩 → PhysX / 真机 → 新的传感器观测
```

必须始终问清楚四个问题：

1. 状态是直接测量的，还是由估计器推断的？
2. 策略输出的是位置、速度、力矩，还是高层目标？
3. 稳定性由网络学习，还是由 PD/WBC 等控制器保证？
4. 训练时的延迟、噪声、接触和执行器是否接近真实机器人？

### 1.2 控制方向的能力分层

| 层级 | 要掌握的对象 | 在本工作区的对应物 | 结果形式 |
|---|---|---|---|
| L0 工具 | Linux、Git、Python、日志和实验管理 | `uv`、脚本、TensorBoard | 可复现运行 |
| L1 机器人学 | 坐标系、正逆运动学、雅可比、动力学 | URDF、G1 关节配置 | 能解释每个张量的物理意义 |
| L2 经典控制 | PD、阻抗、姿态控制、接触控制 | Isaac Lab articulation/actuator | 先用控制器站稳、走起来 |
| L3 状态估计 | IMU 融合、基座姿态、接触判定 | 观测项和噪声配置 | 明确“看到了什么” |
| L4 学习控制 | PPO、模仿学习、奖励和随机化 | `isaac-ws/`(速度控制 + 动作跟踪)、`unitree_rl_lab`(任务定义) | 学出可解释、可迁移策略 |
| L5 全身控制 | 任务优先级、约束、接触切换 | WBC/QP/部署控制器 | 多任务下仍稳定 |
| L6 Sim2Real | 延迟、动力学偏差、安全和回放 | MuJoCo、真机 SDK | 仿真策略可安全迁移 |

不要跳过 L1–L3 直接调 PPO 超参数。策略学不会时，很多时候是坐标、频率、动作缩放或状态估计错了，而不是网络容量不够。

---

## 2. 12 周控制学习路线

| 周次 | 主题 | 必做实验 | 验收产出 |
|---|---|---|---|
| 1 | 工具链与实验规范 | 三个环境检查、GPU 矩阵运算 | 一页环境报告和复现命令 |
| 2 | 刚体运动学 | 旋转/坐标变换、G1 URDF 关节树 | 坐标系图、FK/雅可比小程序 |
| 3 | 动力学与经典控制 | 单关节 PD、落脚/站立分析 | 阶跃响应、超调和稳态误差 |
| 4 | 状态估计 | IMU + 关节观测、噪声实验 | 估计误差和延迟曲线 |
| 5 | RL 基础 | CartPole/简单 locomotion MDP | 能从代码说清 rollout、GAE、PPO |
| 6 | G1 速度控制 | 跑通 1 iteration，再扩大环境数 | 训练曲线和 checkpoint |
| 7 | 奖励与随机化 | 奖励消融、摩擦/质量随机化 | 消融表和失败案例 |
| 8 | 接触与步态 | 足端接触、步态相位、落脚稳定性 | 足端轨迹和接触时序图 |
| 9 | 动作重定向 | GMR：人体动作 → G1 关节轨迹 | 一段可播放的 `motion.npz` |
| 10 | 动作跟踪 | unitree_rl_lab 内置 Mimic 任务 (Dance-102/Gangnam) | tracking error、接触失败分析 |
| 11 | Sim2Sim | Isaac → MuJoCo，逐项对齐接口 | 四项一致性检查报告 |
| 12 | 综合项目 | 速度控制或动作跟踪改进 | 代码、曲线、视频/回放和报告 |

每周实验记录至少包括：commit 或工作区状态、完整命令、随机种子、GPU/软件版本、关键超参数、成功指标、失败现象和下一步假设。

---

## 3. 必修理论：从刚体到学习控制

### 3.1 坐标系、旋转和运动学

约定一个明确的坐标系统并贯彻到代码、图表和部署：世界系 `W`、机身系 `B`、关节系 `J`、足端系 `F`。齐次变换为：

\[
{}^AT_B = \begin{bmatrix}{}^AR_B & {}^Ap_B\\0&1\end{bmatrix},\qquad
{}^AT_C = {}^AT_B{}^BT_C.
\]

需要熟练掌握：

- 旋转矩阵、轴角、四元数之间的转换；
- `world → base → link → foot` 的变换方向；
- 欧拉角奇异性，以及为什么控制和估计通常使用四元数或旋转矩阵；
- 雅可比 `J(q)` 将关节速度映射为末端速度 `v = J(q) q̇`；
- 奇异位形、阻尼最小二乘和关节限位。

练习：选 G1 左腿，给定一组关节角，画出每个 link 的坐标轴，数值验证有限差分雅可比与解析雅可比的一致性。

### 3.2 动力学和执行器

刚体系统的基本形式是：

\[
M(q)\ddot q + C(q,\dot q)\dot q + g(q) + \tau_{friction}
 = \tau + J_c(q)^T f_c.
\]

其中 `f_c` 是接触力。控制方向必须理解：

- `M` 造成的耦合：抬腿时躯干和支撑腿为什么会互相影响；
- 接触约束如何把任务空间力映射成关节力矩；
- 电机力矩、速度、温度和减速器刚度限制；
- 仿真中的理想执行器与真机驱动器之间的差异。

### 3.3 PD、阻抗和全身控制

最小关节 PD 控制器：

\[
\tau = K_p(q_d-q) + K_d(\dot q_d-\dot q) + \tau_{ff}.
\]

阻抗控制把误差解释成期望的力学关系；全身控制（WBC）通常在任务、接触、动力学和关节限制之间求解优化问题。学习顺序建议为：

1. 单关节阶跃响应：调 `Kp/Kd`，记录上升时间、超调、稳态误差；
2. 多关节站立：观察重力补偿、关节耦合和接触切换；
3. 足端任务：用雅可比控制末端位置/速度；
4. QP/WBC：加入摩擦锥、支撑多边形、关节和力矩约束。

任何学习策略都应先有一个可工作的低层控制器。网络负责“学什么”，控制器负责“怎样安全地执行”。

### 3.4 控制器选型：谁负责稳定性

| 控制器 | 输入/输出 | 优点 | 典型用途 |
|---|---|---|---|
| 关节位置 PD | `q_d → τ` | 简单、可靠、容易限幅 | G1 的低层执行器接口 |
| 阻抗控制 | 位姿/速度误差 → 力/力矩 | 对接触和模型误差更柔顺 | 足端、躯干和操作任务 |
| 逆动力学 | 任务加速度 + 模型 → `τ` | 能补偿重力和耦合 | 轨迹跟踪、基线控制 |
| QP/WBC | 多任务 + 接触/关节约束 → `τ` | 显式处理优先级和安全约束 | 双足支撑、全身协调 |
| MPC | 预测模型 + 约束 → 未来控制序列 | 能提前处理落脚和扰动 | 步态、质心和落脚规划 |
| RL residual | 经典控制输出 + 学习残差 | 保留先验稳定性，适合迁移 | 学习接触、补偿建模误差 |

阅读论文或代码时，不要只问“用了什么网络”，还要问：

- 网络输出经过哪一层控制器才变成力矩？
- 约束是在网络外硬编码，还是通过 reward 软约束？
- 发生接触切换时，控制器是否改变任务优先级？
- 低层控制频率和策略频率相差多少，延迟如何进入训练？

### 3.5 状态估计和观测设计

真实机器人通常没有直接的世界系基座速度和准确接触力。典型估计链路为：

```text
IMU 加速度/角速度 + 关节编码器 + 足端接触
                 ↓
        姿态/速度/接触状态估计
                 ↓
       policy 的可用观测与历史堆叠
```

要理解互补滤波、EKF、接触辅助基座估计的假设，以及噪声和延迟如何影响稳定性。检查一个观测项时写清：单位、坐标系、采样频率、是否归一化、是否加噪声、是否需要历史。

### 3.6 MDP、POMDP 和 PPO

将 locomotion 写成 MDP：状态 `s`、动作 `a`、转移 `P(s'|s,a)`、奖励 `r` 和折扣 `γ`。真实机器人更接近 POMDP，因为只能获得观测 `o`，所以历史堆叠、循环网络和状态估计都在补偿不可观测性。

PPO 的学习闭环：

1. 并行环境采样 rollout；
2. 用价值函数和 GAE 估计优势；
3. 用 clipped objective 限制策略更新幅度；
4. 多个 epoch/minibatch 更新 actor 和 critic；
5. 清空 rollout，继续采样。

必须能解释这些超参数的物理/统计含义：`num_steps_per_env`、`num_envs`、`learning_rate`、`clip_param`、`entropy_coef`、`gamma`、`lam`、`desired_kl`、`max_grad_norm`。不要只追逐 episode reward；同时观察速度跟踪误差、跌倒率、能耗、动作平滑度和接触质量。

### 3.7 模仿学习和动作重定向

动作跟踪的参考轨迹通常来自人体或其他机器人，必须经过：

```text
人体/源机器人动作
      ↓  关节定义、比例和坐标系对齐
retargeting（GMR）
      ↓  关节限位、速度/加速度过滤
G1 可执行参考轨迹
      ↓
tracking reward + 稳定性/接触约束
```

重点不是让关节角“看起来相似”，而是同时满足基座姿态、足端接触、质心运动和执行器约束。学习分析 tracking failure 时优先检查参考动作是否本身可执行。

### 3.8 Sim2Real 的控制问题

仿真到现实的差异主要来自：质量/惯量、摩擦和接触、执行器模型、传感器噪声、控制延迟、时间步长和碰撞几何。Domain randomization 不是越大越好：随机范围过大可能使策略学到保守、低性能行为。

迁移前逐项确认：

1. 观测顺序、单位、缩放和历史完全一致；
2. 动作含义、限幅、关节顺序和零位完全一致；
3. `Kp/Kd`、力矩限幅和控制频率完全一致；
4. 推理延迟、通信延迟和 reset/故障处理已测量。

未经负责人培训和安全审批，不连接真机、不解除急停、不提高力矩限制。

---

## 4. 工作区和环境配置

### 4.1 项目地图

```text
~/Research/
├── isaac-ws/            # 运行工作区：Python 3.11；Isaac Sim 5.1 + Isaac Lab 2.3；速度控制 + 动作跟踪共用
├── unitree_rl_lab/      # Unitree G1/Go2/H1 RL 任务：Locomotion + Motion Tracking(Mimic) 都在这里
├── gmr/                 # Python 3.11；人体动作重定向（MuJoCo）
├── gmr-src/             # GMR editable 源码
├── isaaclab-src/        # 唯一的 Isaac Lab 2.3 editable 源码（全工作区共用）
├── unitree_ros/         # URDF、mesh 和机器人描述
├── lerobot/             # LeRobot（备用）
├── install_docker.sh
├── test_isaac_docker.sh
├── diag_isaac_docker.sh
└── run_isaac_rtx*.sh    # Isaac Sim 6.0 RTX：本机渲染 / 回放 5.1 训好的 policy
```

Python 依赖由每个项目自己的 `pyproject.toml + uv.lock` 管理；不要在项目之间混用 venv。

### 4.2 版本和硬件约束

| 项目 | 版本 |
|---|---|
| 宿主机 | Ubuntu 26.04.1、glibc 2.43、Kernel 7.0 |
| GPU | RTX 5060 Ti 16 GB，`sm_120` |
| 驱动 | 595.91.07 |
| isaac-ws（locomotion + motion tracking，共用 unitree_rl_lab） | Isaac Sim 5.1.0、Isaac Lab 2.3、Torch 2.7.0+cu128、RSL-RL 3.0.1 |
| gmr (重定向) | MuJoCo 系、Torch 2.14+cu130 |

RTX 5060 Ti 不在 Isaac Sim 官方列举的 RTX GPU 支持范围内。当前 GPU 适合 Torch、PhysX 和 PXR/Hydra physics-only 训练；RTX 相机、RTX Lidar 和 synthetic data 应迁移到官方支持 GPU。

### 4.3 每次重建环境

```bash
cd ~/Research/isaac-ws          # Locomotion + Motion Tracking 共用 2.3 栈
uv sync
uv lock --check
uv pip check

cd ~/Research/gmr                 # 重定向 (MuJoCo)
uv sync
uv lock --check
uv pip check
```

GPU 基础检查：

```bash
cd ~/Research/isaac-ws
./run_isaac.sh - <<'PY'
import torch
print(torch.__version__)
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))
x = torch.randn(8, 8, device="cuda")
print((x @ x).shape)
PY
```

若出现 `no kernel image is available`，先检查是否错误安装了 cu126/cu118；RTX 50 系列使用本工作区锁定的 cu128。

### 4.4 Isaac Sim 的两种运行方式

#### 本机 physics-only（推荐用于当前 GPU）

`run_isaac.sh` 会加入 `~/.local/lib-compat` 中的旧版 `libxml2`/ICU，并设置 EULA 变量。无 RTX 体验关闭视觉资产和 command marker，G1 仍使用真实 URDF 和 PhysX 接触。

```bash
cd ~/Research/isaac-ws
./run_isaac.sh ../unitree_rl_lab/scripts/rsl_rl/train.py \
  --headless \
  --experience ~/Research/isaacsim.nortx.kit \
  --task Unitree-G1-29dof-Velocity \
  --num_envs 1 \
  --max_iterations 1
```

验收标准：日志出现 `Iteration time`，进程返回 `0`，且没有 `Traceback`、`Segmentation fault`、`FileNotFoundError`。

#### Docker

Docker 能隔离 Ubuntu/glibc 和 Isaac Sim 用户态库，但不能绕过宿主 GPU 的 RTX 支持边界。首次安装或重新登录后：

```bash
bash ~/Research/install_docker.sh
bash ~/Research/test_isaac_docker.sh
```

当前会话若提示无法访问 `/var/run/docker.sock`，重新登录使 `docker` 组生效，然后再测。测试脚本默认使用 `/workspace/isaacsim.nortx.kit` 的 PXR 路径；不要把 RTX 模式启动成功当作 5060 Ti 已受支持的证据。

需要进入容器调试时，使用持久化 cache，并把整个工作区挂载到 `/workspace`：

```bash
docker run --rm -it --device nvidia.com/gpu=all \
  -e ACCEPT_EULA=Y -e OMNI_KIT_ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y \
  -v ~/docker/isaac-sim/cache/main:/isaac-sim/kit/cache:rw \
  -v ~/docker/isaac-sim/cache/computecache:/isaac-sim/kit/.nv/ComputeCache:rw \
  -v ~/docker/isaac-sim/logs:/isaac-sim/kit/logs:rw \
  -v ~/Research:/workspace:rw \
  nvcr.io/nvidia/isaac-sim:5.1.0 bash
```

### 4.5 资产和 Nucleus

Isaac Lab 的 `ISAAC_NUCLEUS_DIR` 由 Kit 设置读取。`isaacsim.nortx.kit` 已配置公开的 Isaac Sim 5.1 asset root；G1 locomotion 还默认关闭了 HDR、MDL 和 marker，避免训练依赖网络资产。需要使用视觉资产时，先确认资产路径实际存在，再打开对应配置。

G1 29 DoF 默认使用：

```text
unitree_ros/robots/g1_description/g1_29dof_rev_1_0.urdf
```

如果使用自有 USD 包，可设置：

```bash
export UNITREE_MODEL_DIR=/path/to/unitree_model
```

### 4.6 Bash hook 报错

如果看到：

```text
__bp_invoke_preexec_from_ps0 "..." >&2; }
```

这是 Atuin/bash-preexec 与 Ubuntu VTE 的 `PS0` 冲突，不是 Isaac Sim 错误。配置已在 [bashrc.dotfiles](/home/wolllf/dotfiles/config/bash/bashrc.dotfiles) 中加入：

```bash
export ATUIN_NO_BUILTIN_PREEXEC=1
```

重新打开 Bash 登录 shell：

```bash
exec bash -l
```

---

## 5. 实战实验一：G1 速度控制

### 5.1 先读懂任务

入口文件：

```text
unitree_rl_lab/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/g1/29dof/
├── velocity_env_cfg.py
└── __init__.py
```

启动后逐项核对：

- `physics step-size`、`environment step-size` 和 policy 频率；
- 观测组 `policy` 与 `critic` 的维度和顺序；
- action 是 29 个关节目标位置还是残差；
- `Kp/Kd`、力矩/速度限制和初始姿态；
- reward 的正负号、量纲和是否会被某一项主导；
- reset、跌倒判定、terrain curriculum 和 command 分布。

### 5.2 最小训练

```bash
cd ~/Research/isaac-ws
./run_isaac.sh ../unitree_rl_lab/scripts/rsl_rl/train.py \
  --headless --experience ~/Research/isaacsim.nortx.kit \
  --task Unitree-G1-29dof-Velocity \
  --num_envs 1 --max_iterations 1
```

确认最小闭环后再逐步增加：

```bash
# 示例：先找显存余量，再逐渐增加并行环境数
./run_isaac.sh ../unitree_rl_lab/scripts/rsl_rl/train.py \
  --headless --experience ~/Research/isaacsim.nortx.kit \
  --task Unitree-G1-29dof-Velocity \
  --num_envs 256 --max_iterations 1000
```

16 GB 显存不要直接照搬 4096 环境；每次增加环境数都记录显存、仿真步频和有效样本吞吐。

### 5.3 奖励消融实验

至少做三组对照：

| 实验 | 修改 | 观察 |
|---|---|---|
| A | 完整 reward | 基线速度误差、跌倒率和能耗 |
| B | 去掉姿态/高度正则 | 是否出现“能走但身体塌陷” |
| C | 去掉动作平滑/能耗项 | 动作抖动、力矩峰值和迁移风险 |

每组固定 seed、环境数、训练步数和 checkpoint 选择方法。不要只比较最后一次 reward，至少画：`track_lin_vel_xy`、`base_height`、`bad_orientation`、动作 RMS、力矩 RMS 和 episode length。

### 5.4 Domain Randomization 实验

按单变量顺序增加随机化：摩擦 → 质量 → 外力 → 观测噪声 → 动作/控制延迟。每次回答：

- 随机变量对应真实世界的哪种不确定性？
- 训练分布是否覆盖部署分布？
- 性能下降是鲁棒性变好，还是任务被定义得太难？
- 是否需要在 curriculum 中逐渐增加扰动？

---

## 6. 实战实验二：动作跟踪和 GMR

### 6.1 GMR 的控制意义

GMR 不是视频播放器，而是把源动作变成满足 G1 关节定义的参考轨迹。重点检查：

- 源动作和 G1 的根坐标方向、身高比例和零位；
- 29 DoF 的关节映射、左右对称和手臂自由度；
- 关节位置、速度、加速度是否超过执行器限制；
- 足端接触是否与轨迹的支撑相一致。

先在 MuJoCo 或离线绘图中检查轨迹，再送入 Isaac Lab。

### 6.2 Motion Tracking（主路线：unitree_rl_lab 内置 Mimic）

> 主路线已统一到 Isaac Lab 2.3 单栈，无需 BeyondMimic / IL 2.1 / 4.5 容器。`unitree_rl_lab` 已内置 G1 29-DoF motion tracking 任务，与 Locomotion 共用同一 venv 与 `isaaclab-src/`(2.3)。

已注册任务：

```bash
cd ~/Research/isaac-ws
./run_isaac.sh ../unitree_rl_lab/scripts/list_envs.py | grep -i mimic
# Unitree-G1-29dof-Mimic-Dance-102
# Unitree-G1-29dof-Mimic-Gangnam-Style
```

Retargeting 管线（源动作 → G1 npz）：`unitree_rl_lab/scripts/mimic/csv_to_npz.py`（BVH→npz），回放验证 `replay_npz.py`。人体动作→G1 重定向可用 `gmr/`(GMR)。训练复用 isaac-ws 的 `train.py`：

```bash
./run_isaac.sh ../unitree_rl_lab/scripts/rsl_rl/train.py \
    --headless --task Unitree-G1-29dof-Mimic-Dance-102
```

### 6.2.1 (已移除) BeyondMimic 4.5 容器方案

旧方案为 Python 3.10、Isaac Sim 4.5 + Isaac Lab 2.1，训练依赖 WandB motion registry。
已于 2026-09-16 连同容器、venv 和 `_archive/` 一并删除，主路线不再保留该栈。

其中的本地改动（让 `csv_to_npz.py` 离线保存 npz、跳过 WandB 上传）已导出留存于
`isaac-ws/docs/notes/04_beyondmimic_local_npz.patch`，需要比对时按该文件头部的复现步骤还原即可。

### 6.3 Tracking 指标

至少报告：

- 根位置和根姿态误差；
- 关节位置/速度误差；
- 足端位置误差和接触时序准确率；
- 跌倒率、动作完成率和最大力矩；
- 在不同速度、摩擦和延迟下的退化曲线。

分析失败时按顺序检查：参考动作不可执行 → 坐标/关节映射 → 接触时序 → reward 权重 → 策略容量。

---

## 7. Sim2Sim 和部署检查清单

### 7.1 接口对齐

| 接口 | Isaac Lab | MuJoCo/真机必须一致 |
|---|---|---|
| 关节顺序 | 配置中的 29 DoF 顺序 | 电机/模型顺序 |
| 零位 | URDF 和初始姿态 | 编码器零位 |
| 观测 | 单位、坐标系、历史、噪声 | 估计器输出 |
| 动作 | 位置/残差、缩放、限幅 | 驱动器目标 |
| 控制频率 | physics dt、decimation、policy dt | SDK/WBC/电机周期 |
| PD | 每关节 `Kp/Kd`、阻尼、力矩限幅 | 真机控制参数 |
| 接触 | 碰撞几何、摩擦和 restitution | 足底材料和地面 |

### 7.2 故障注入

在仿真中主动加入单项故障：观测延迟、动作丢帧、IMU 偏置、摩擦降低、单腿接触异常、关节力矩限幅。记录策略何时失稳以及是否能恢复。一个只在无故障仿真中成功的策略，不算完成 Sim2Real。

### 7.3 真机安全门

部署前必须有：

- 急停和机械支撑方案；
- 关节角/速度/力矩/温度软件限幅；
- 低增益、低速度、吊装或扶持测试；
- 日志、回放和一键回滚 checkpoint；
- 负责人审核和明确的实验区域。

---

## 8. 控制方向的调试顺序

看到错误时按下面顺序定位：

1. **进程级**：退出码、`Segmentation fault`、core dump、GPU 驱动；
2. **动态库级**：`libxml2`、ICU、glibc、`LD_LIBRARY_PATH`；
3. **Kit/渲染级**：RTX/PXR、experience、GPU 支持矩阵；
4. **资产级**：URDF/USD/MDL/HDR 路径、Nucleus root；
5. **Python 依赖级**：`uv lock --check`、`uv pip check`、包版本；
6. **环境级**：观测/动作维度、关节顺序、reset 和设备；
7. **算法级**：奖励、随机化、学习率、网络和 rollout。

常见现象对照：

| 现象 | 优先检查 |
|---|---|
| `librtx.scenedb.plugin.so` 段错误 | GPU/RTX 支持、experience；Docker 不能改变 GPU 型号 |
| `libxml2.so.2` 找不到 | 使用 `isaac-ws/run_isaac.sh` 或设置兼容库 |
| `KeyError: 'actor'` | RSL-RL 版本与 Isaac Lab adapter 不匹配 |
| `USD file not found: None/...` | `ISAAC_NUCLEUS_DIR` 或 marker/视觉资源配置 |
| `USD file not found: path/to/...` | Unitree 模型路径，优先使用已配置 G1 URDF |
| reward 不涨但无异常 | 观测/动作缩放、控制频率、reward 量纲 |
| 策略在 MuJoCo 倒地 | PD、关节顺序、坐标系、延迟和接触模型 |
| 终端出现 `__bp_invoke_preexec_from_ps0` | Atuin/VTE Bash `PS0` 冲突 |

---

## 9. 论文、书籍和代码阅读顺序

### 9.1 机器人学和控制

1. Lynch & Park，*Modern Robotics*：坐标、运动学、动力学、轨迹和控制；
2. Siciliano，*Robotics: Modelling, Planning and Control*：雅可比、操作空间和冗余控制；
3. Featherstone，*Rigid Body Dynamics Algorithms*：多刚体动力学；
4. *Underactuated Robotics*：欠驱动、非线性控制和步行系统；
5. *Probabilistic Robotics*：状态估计和传感器融合。

### 9.2 学习控制和模仿学习

1. Sutton & Barto，*Reinforcement Learning*：MDP、价值函数和策略梯度；
2. Schulman et al.，PPO：理解 clipped objective 和 on-policy 更新；
3. Peng et al.，DeepMimic：参考动作、模仿奖励和物理角色；
4. Peng et al.，AMP：风格判别器与动作先验；
5. *BeyondMimic*（ICRA 2025）：对照 `whole_body_tracking` 代码理解高动态人形跟踪；
6. *Learning Agile Robotic Locomotion Skills by Imitating Animals* 等 locomotion 工作：接触、步态和随机化。

### 9.3 代码阅读顺序

```text
unitree.py
  → velocity_env_cfg.py
  → Isaac Lab ManagerBasedRLEnv
  → RslRlOnPolicyRunnerCfg / rsl_rl PPO
  → unitree_rl_lab/scripts/rsl_rl/train.py
  → MuJoCo sim2sim / deploy
  → beyondmimic + GMR tracking
```

阅读每个文件都回答：输入是什么、输出是什么、坐标系/频率是什么、谁负责限幅、失败时如何 reset。

---

## 10. 项目验收标准

完成控制方向入门项目，不以“能运行”作为唯一标准，至少提交：

1. 一张从指令到执行器的闭环图；
2. 一份观测、动作、关节顺序和频率的接口表；
3. 一组固定 seed 的 baseline 曲线；
4. 至少两组奖励或随机化消融；
5. 一个失败案例的逐层定位记录；
6. 一个 Sim2Sim 对齐表；
7. 可从干净环境重建并运行的命令；
8. 对每个安全限制和部署风险的说明。

建议评分：理论解释 25%，代码理解 20%，实验设计 20%，指标和分析 20%，复现与安全 15%。

---

## 11. 快速参考

```bash
# 环境健康检查
cd ~/Research/isaac-ws && uv lock --check && uv pip check   # Locomotion + Motion Tracking 共用
cd ~/Research/gmr && uv lock --check && uv pip check

# G1 最小训练
cd ~/Research/isaac-ws
./run_isaac.sh ../unitree_rl_lab/scripts/rsl_rl/train.py \
  --headless --experience ~/Research/isaacsim.nortx.kit \
  --task Unitree-G1-29dof-Velocity --num_envs 1 --max_iterations 1

# Docker PXR 冒烟测试（重新登录后）
cd ~/Research && bash test_isaac_docker.sh

# 修复 Bash hook 后刷新
exec bash -l
```

控制学习的目标不是让某一次训练偶然成功，而是能解释闭环、测量误差、定位失败，并在改变机器人、传感器或动力学后仍然保持可复现和可验证。
