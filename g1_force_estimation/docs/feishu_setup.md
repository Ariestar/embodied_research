# G1 无传感器接触力复现搭建流程

> 交接包 v0.1（2026-12-12）｜面向 Linux 服务器部署，不展开论文综述
>
> 一句话：NEXT 直接复用官方开源代码；截至 2026-12-13 未找到 LETS 公开仓库，需要自建 RNEA + GRU；仿真、模型适配、数据管线和评测需要自己搭。

## 1. 交接包拆解

| 内容 | 说明 | 用途 |
|---|---|---|
| `G1-三维接触力估计子项目交接书.pdf/docx` | 7 页，F0～F4 任务划分 | 派工与验收依据 |
| `inputs/r01` | 右手空推，1300 帧，500 Hz | 无接触基线 |
| `inputs/r02` | 右手碰墙，1300 帧，500 Hz | 接触方向/首触校验 |
| `evaluation/r01` | `truth.jsonl` + `metadata.json` | 空推真值（全零） |
| `evaluation/r02` | `truth.jsonl` + `metadata.json` | 碰墙接触真值 |
| `examples/` | 投影与输入格式示例 | 5 分钟自检 |
| `SHA256SUMS` | 12 项校验 | 完整性 |

**包里没有**：URDF、机器人网格、sonic_g1 模型、主项目 `copre_sim` 源码、P1.1a 日志、训练权重。这些是后续 F1 的主要阻塞。

已确认的事实：

- 交接包样例由 MuJoCo 3.3.7 + NumPy 2.2.6 + Python 3.11.17 复跑生成。
- 每帧 500 Hz（`timestep=0.002`），两条各 1300 帧，即 2.6 秒。
- `r02` 首触 `0.968 s`，分离 `1.730 s`，持续 `0.762 s`，峰值合力 `15.24 N`。
- 首触世界系合力约 `[-11.62, 2.18, 0.55] N`。

## 2. 总体架构

<whiteboard type="mermaid">
flowchart LR
  SIM["MuJoCo G1<br/>无接触 / 碰墙"] --> RAW["原始 H5<br/>500 Hz"]
  RAW --> N100["NEXT 数据集<br/>100 Hz"]
  RAW --> L200["LETS 数据集<br/>200 Hz"]
  N100 --> NEXT["NEXT 官方训练<br/>LSTM + 归一化"]
  L200 --> LETS["LETS 自建训练<br/>RNEA + GRU"]
  F0["F0 接口<br/>J.T F = tau_ext"] -.-> NEXT
  F0 -.-> LETS
  NEXT --> CKPT["checkpoint"]
  LETS --> CKPT
  SIM --> EVAL["逐事件评测<br/>真值 / 接触场景"]
  CKPT --> EVAL
</whiteboard>

模块边界：

| 模块 | 输入 | 输出 | 当前状态 |
|---|---|---|---|
| 仿真 | 关节指令 | q, dq, qacc, tau, TCP, J | 完成 |
| F0 接口 | 单帧状态 | 3D 力 + 诊断 | 完成 |
| NEXT | 50 帧 `[q,dq,q_cmd-q]` | `tau_free` | 官方代码，smoke 通过 |
| LETS | 160 帧 `[sin q,cos q,dq,ddq]` | `delta_tau` | 待实现 |
| 评测 | 预测 + 真值 | RMSE/MAE/时延 | 待建 |

## 3. Linux 服务器部署

目标环境：Ubuntu 24.04 LTS（ROS2 Jazzy / Pinocchio 官方支持），无桌面，SSH 运行。GPU 可选：纯 MuJoCo 仿真 CPU 可跑，训练建议 GPU。

### 3.1 基础依赖

```bash
sudo apt update
sudo apt install -y git curl build-essential cmake ninja-build \
  libgl1 libegl1 libosmesa6 tmux htop

# uv：用 pipx 安装，避免 curl | sh
sudo apt install -y pipx
pipx install uv
uv --version
```

MuJoCo 数采不需要渲染；只有看 viewer 或离线渲染时才需要 GL：

```bash
export MUJOCO_GL=egl      # 有 GPU / EGL
# 无 GPU 时把 MUJOCO_GL 设为 OSMesa 后端
```

### 3.2 代码与 Python 环境

```bash
# 建议部署路径
mkdir -p ~/robot && cd ~/robot

# 把 g1_force_estimation/ 同步到服务器：git clone 或 rsync
cd g1_force_estimation

# 仿真 / F0 / LETS：Python 3.11
uv sync --python 3.11
uv run python -m tools.fetch_g1_model

# NEXT 官方代码
git clone https://github.com/philiphan0109/factr2_next.git third_party/factr2_next
```

两套环境分开，避免 NumPy 版本冲突：

| 环境 | Python | 用途 |
|---|---|---|
| `.venv` | 3.11 | 仿真、F0、LETS |
| `.venv-next` | 3.12 | NEXT 官方代码，`numpy<2` |

| 组件 | 版本 |
|---|---|
| NumPy | 2.4.6（`.venv`） |
| MuJoCo | 3.3.7 |
| PyTorch | 2.15.0（CPU / CUDA 按服务器） |
| G1 模型 | mujoco_menagerie `unitree_g1`，commit `526cc49` |

`uv sync` 安装 NumPy、MuJoCo、PyTorch、h5py、pytest。G1 模型用 sparse checkout，只拉 `unitree_g1`，约 38 MB。

目录：

```text
g1_force_estimation/
├─ handoff/                 # 交接包原件
├─ force_estimator/         # F0 接口
├─ tests/force_estimator/   # 15 个用例
├─ sim/                     # MuJoCo 模型 + 数采
├─ tools/                   # 模型拉取、检查、转换
├─ third_party/
│  ├─ mujoco_menagerie/     # G1 MJCF
│  └─ factr2_next/          # NEXT 官方代码
├─ data/                    # 生成数据（gitignore）
└─ docs/reports/            # F0 记录
```

长任务建议放 `tmux`：

```bash
tmux new -s g1
# Ctrl+B, D 退出；tmux attach -t g1 回来
```

### 3.3 ROS2 Jazzy 与 Pinocchio

官方 NEXT 节点要求 ROS2 Jazzy + Python 3.12。Ubuntu 24.04：

```bash
sudo apt install -y software-properties-common
sudo add-apt-repository universe -y
sudo apt update

sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
  -o /usr/share/keyrings/ros-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" \
  | sudo tee /etc/apt/sources.list.d/ros2.list > /dev/null

sudo apt update
sudo apt install -y ros-jazzy-desktop ros-dev-tools
source /opt/ros/jazzy/setup.bash
```

Pinocchio：

```bash
# 优先用 ROS 包（名称以 apt-cache search 结果为准）
sudo apt install -y ros-jazzy-pinocchio

# 或者装 PyPI 的 pin
source .venv/bin/activate
uv pip install pin

python -c "import pinocchio as pin; print(pin.__version__)"
```

LETS 的 RNEA 有两条路：

1. 服务器上优先 Pinocchio `buildModelFromUrdf` + `rnea`。
2. 纯仿真侧可直接 MuJoCo `mj_rne`，固定基座下与 Pinocchio RNEA 等价，少一个依赖。

## 4. 模型与 URDF

### 4.1 交接包给出的模型信息

`inputs/r01/model.json` 里可直接用的字段：

- 7 个右臂关节名与顺序
- 固定角度：腿、腰、左臂、手指
- TCP：`right_palm_tcp`，挂在 `right_wrist_yaw_link`
- TCP 局部位置 `[0.09, 0.015, -0.023]`，四元数 `[0.7071, -0.7071, 0, 0]`
- 控制律：`clip(kp*(q_cmd-q) - kd*dq + gravity(q), ctrl_range)`
- 实际力矩取 `qfrc_actuator`
- 关节顺序与 `joint_names` 一致

### 4.2 当前 MJCF 适配

因为包里没有 URDF/mesh，当前用公开 menagerie：

```text
third_party/mujoco_menagerie/unitree_g1/g1_with_hands.xml
```

固定基座：

```python
spec = mujoco.MjSpec.from_file(G1_XML)
spec.delete(spec.joint("floating_base_joint"))
spec.delete(spec.key("stand"))
spec.body("pelvis").pos = [0.0, 0.0, 0.79]
```

加 TCP：

```python
site = spec.body("right_wrist_yaw_link").add_site()
site.name = "right_palm_tcp"
site.pos = [0.09, 0.015, -0.023]
site.quat = [0.7071067811865476, -0.7071067811865475, 0.0, 0.0]
```

结果：`nq = nv = nu = 43`，右臂 7 轴顺序：

| 序号 | 关节 |
|---|---|
| 0 | `right_shoulder_pitch_joint` |
| 1 | `right_shoulder_roll_joint` |
| 2 | `right_shoulder_yaw_joint` |
| 3 | `right_elbow_joint` |
| 4 | `right_wrist_roll_joint` |
| 5 | `right_wrist_pitch_joint` |
| 6 | `right_wrist_yaw_joint` |

自由运动采样时关闭 `_hand_*` 碰撞，否则初始位姿手指会与腕部/髋部自碰。接触实验前必须恢复，并重新核对手部碰撞几何。

### 4.3 拿到主项目 URDF 后

1. 优先直接拿 sonic_g1 的 MJCF，不要自己转。
2. 只有 URDF 时：

```python
model = mujoco.MjModel.from_xml_path("robot.urdf")
mujoco.mj_saveLastXML("robot.xml", model)
```

3. 逐项核对：关节名/顺序、连杆质量/惯量、TCP 局部变换、碰撞 geom、基座定义。
4. LETS 用 Pinocchio 时：

```python
pin.buildModelFromUrdf("robot.urdf")
pin.rnea(model, data, q, dq, ddq)
```

### 4.4 坐标系与符号

- `force` 是世界系下环境作用在手部的合力。
- 关节外力矩与末端力满足 `J.T @ force = tau_ext`。
- 让“环境推手”为正方向；墙面法线指向机器人时为正。
- 雅可比取 TCP 点的 3x7 平移雅可比，列顺序必须与关节顺序一致。

## 5. F0：接口与校验

代码：`force_estimator/`，单臂一个实例。

```python
config = EstimatorConfig(joint_names=RIGHT_ARM, side="right")
est = ForceEstimator(config)
result = est.update(sample)
```

输入：`timestamp, q, dq, q_cmd, tau, jacobian(3x7), tcp_pos`

输出：`force(3), force_norm, tau_free, tau_ext, ready, valid, reason, rank`

异常约定：

| reason | 含义 |
|---|---|
| `warming_up` | 历史窗口未满 |
| `timestamp_non_monotonic` | 时间戳乱序，历史已清空 |
| `timestamp_gap` | 断流超过阈值，历史已清空 |
| `non_finite_input` | 输入含 NaN/Inf |
| `jacobian_rank_deficient` | 雅可比秩小于 3，方向不可辨 |
| `force_exceeds_limit` | 力超过安全阈值 |

F0 默认 `tau_free = 0`，只验证 `tau_ext -> force` 的投影；F1 才接 RNEA。

已跑结果：

```text
uv run python -m force_estimator.selfcheck   -> RESULT PASS
uv run pytest                                -> 15 passed
uv run python -m tools.replay_handoff        -> r02 381 个接触帧，最大误差 1.4e-14 N
```

反投影用真值力重建 `J.T @ force` 再投影，只验证关节顺序、TCP 雅可比和符号，不代表估计精度。

## 6. 数据采集

### 6.1 轨迹设计

交接包要求两类：

| 类型 | 内容 | 目的 |
|---|---|---|
| 任务匹配 | 传送带追踪、垂直接近、双工位转运/放置 | 覆盖真实工作区 |
| 广泛激励 | 静态保持、单关节往复、多关节联动、多档速度、急停换向 | 覆盖摩擦/惯性/耦合 |

当前 `record_free_motion` 只实现了正弦激励 + PD 位置伺服，保证无接触；任务匹配轨迹后续按关键位姿 Q0～Q7 插值补。

### 6.2 采样参数

```bash
uv run python -m tools.record_free_motion --duration 600 --seed 0
```

输出 `data/free/free_00.h5`，500 Hz：

| 字段 | 形状 | 单位 |
|---|---|---|
| `timestamp` | `(N,)` | s |
| `q` | `(N,7)` | rad |
| `dq` | `(N,7)` | rad/s |
| `qacc` | `(N,7)` | rad/s² |
| `q_cmd` | `(N,7)` | rad |
| `tau` | `(N,7)` | N·m |
| `tcp_pos` | `(N,3)` | m |
| `jacobian` | `(N,3,7)` | m/rad |

10 分钟约 30 万帧；12 分钟约 36 万帧。按交接书建议，训练/验证/测试按完整轨迹分组，不能跨轨迹随机切帧。

### 6.3 转成 NEXT 格式

```bash
uv run python -m tools.to_next_h5 \
  --input data/free/free_00.h5 \
  --output data/next/free_00.h5
```

500 Hz 每 5 帧取 1 帧，精确降到 100 Hz。官方 schema：

```text
ep_0000/joint_pos/{data,timestamps}
ep_0000/joint_vel/{data,timestamps}
ep_0000/joint_cmd/{data,timestamps}
ep_0000/measured_joint_torque/{data,timestamps}
```

已验证：2 秒数据生成 151 个窗口，`x=(151,50,21)`，`y=(151,7)`。

### 6.4 LETS 的 200 Hz

LETS 需要 200 Hz。500 Hz 不能整数抽取，训练前用线性插值重采样到 200 Hz；`ddq` 优先用仿真 `qacc`，真机则用因果低通 + 差分。

## 7. NEXT：复用官方代码

官方仓库：<https://github.com/philiphan0109/factr2_next>，代码位于 `third_party/factr2_next`，commit `0df02c5`。

**不需要手写网络。** 可复用：

| 文件 | 作用 |
|---|---|
| `training/dataset.py` | H5 滑窗 |
| `training/models.py` | LSTM / GRU / MLP |
| `training/train.py` | 归一化、训练、保存 |
| `inference/checkpoint.py` | 加载 checkpoint |
| `inference/history_buffer.py` | 在线滚动窗口 |

### 7.1 契约

```text
x_t = [q_t, dq_t, q_cmd_t - q_t]
y_t = tau_measured,t
history = 50 帧 @ 100 Hz
tau_ext_hat = tau_measured - tau_free_hat
```

### 7.2 官方默认超参

| 项 | 值 |
|---|---|
| 模型 | LSTM，stateless 滑窗 |
| hidden | 128 |
| layers | 2 |
| head | 256 × 2 |
| dropout | 0.1 |
| batch | 2048 |
| epochs | 20 |
| lr | 1e-3 |
| history | 50 |

### 7.3 Linux 离线训练

官方 `training/` 不依赖 ROS，直接用自己的 H5。按官方要求建 3.12 环境：

```bash
uv venv --python 3.12 .venv-next
source .venv-next/bin/activate
uv pip install "numpy<2.0" pyyaml termcolor h5py torch cffi scipy

PYTHONPATH=third_party/factr2_next/src/factr2_next \
python -m factr2_next.training.train --config data/next/train.yaml
```

如果只是 CPU smoke，`.venv`（3.11）也能跑；正式训练建议按官方 3.12 + `numpy<2`。

`train.yaml` 最小配置：

```yaml
data:
  train_h5_paths: [data/next/free_00.h5]
  val_h5_paths: []
  arm_mode: single
  keys:
    joint_pos: joint_pos
    joint_vel: joint_vel
    joint_cmd: joint_cmd
    measured_joint_torque: measured_joint_torque
  history: 50
model:
  type: lstm
  state_mode: stateless
  hidden_size: 128
  num_layers: 2
train:
  batch_size: 2048
  epochs: 20
  learning_rate: 0.001
  device: cpu
save:
  output_dir: runs
  run_name: next_g1
```

输出：

```text
runs/next_g1_single_<时间戳>/
├─ model.pt
├─ config.yaml
├─ normalization.npz
└─ metrics.json
```

已用 2 秒数据跑过 1 epoch smoke，只证明管线通，loss 无意义。

### 7.4 ROS2 在线录制/推理

官方节点适合真机或仿真 ROS2 桥：

- 录制：`next_record`，默认 50 Hz，写 `ep_0000/<key>/data`
- 训练：`next_train`
- 推理：`next_infer`，维护 `HistoryBuffer`，发布 `external_joint_torque_raw` 和滤波后的 `external_joint_torque`
- 可视化：`next_visualize`，`http://127.0.0.1:8080`

## 8. LETS：需要自建

截至 2026-12-13 未找到 LETS 公开代码。按论文实现：

```text
tau_rnea = M(q) qdd + C(q,dq) dq + g(q)
tau_free_hat = tau_rnea + GRU(history)
tau_ext_hat = tau_measured - tau_free_hat
```

### 8.1 网络与输入

| 项 | 值 |
|---|---|
| 网络 | 单层 GRU，96 hidden |
| 输入 | `[sin(q), cos(q), dq, ddq]`，28 维 |
| 历史 | 160 帧 @ 200 Hz（0.8 s） |
| 输出 | 7 维残差 |
| 标签 | `y = tau_measured - tau_rnea` |
| 损失 | MSE |
| 数据 | 12 分钟无接触自由运动 |
| 训练 | 论文报告 < 1 分钟 |

LETS 不使用 `q_cmd`，避免接触信息泄漏和控制器参数耦合。

### 8.2 RNEA

服务器上优先 Pinocchio：

```python
tau_rnea = pin.rnea(pin_model, pin_data, q, dq, ddq)
```

纯仿真侧也可以用 MuJoCo，少一个依赖：

```python
tau = np.zeros(model.nv)
mujoco.mj_rne(model, data, 1, tau)   # flg_acc=1，使用 data.qacc
tau_rnea = tau[right_arm_dof]
```

### 8.3 训练骨架

```python
x = np.concatenate([np.sin(q), np.cos(q), dq, ddq], axis=1)  # (N,28)
y = tau - tau_rnea                                          # (N,7)
# 窗口 160，预测最后一帧
model = nn.GRU(28, 96, batch_first=True)
head = nn.Linear(96, 7)
loss = F.mse_loss(head(model(xw)[0][:, -1]), yw)
```

### 8.4 推理

```text
delta_tau = GRU(x_history)
tau_ext = tau_measured - (tau_rnea + delta_tau)
```

### 8.5 训练结果（2026-12-15）

- 数据：12 条 60 s 无接触轨迹，200 Hz 重采样，共 144,012 帧；训练 10 条 / 验证 2 条，滑窗 160。
- 基线：只用 RNEA 时残差 RMS = `0.165 N·m`。
- 训练：GRU 96，batch 1024，Adam lr 1e-3，20 epochs，64 核 CPU 约 10 分钟。
- 结果：train loss `0.9310 → 0.0393`，val loss `1.0441 → 0.3199`；val RMSE `0.0941 N·m`，MAE `0.0469 N·m`。
- 相比 RNEA-only，验证集 RMSE 降低约 43%；val loss 仍在下降，20 epochs 未完全收敛。
- checkpoint：`runs/lets_g1_12min/lets_gru.pt`；TensorBoard 已写入 `runs/lets_g1_12min/tensorboard`。

## 9. 评测

### 9.1 指标

- 自由空间：残差 RMSE，目标接近 0
- 接触：合力模长绝对误差、两向量平均夹角
- 逐事件：首触后 100 ms 窗口，统计覆盖率、时延中位数/P95
- 低力和超范围样本单列，不混入主统计

### 9.2 交接包基线

`r02` 可用于校验：

- 首触 `0.968 s`，分离 `1.730 s`
- 首触合力 `[-11.62, 2.18, 0.55] N`
- 峰值合力 `15.24 N`

### 9.3 还缺的仿真场景

当前只有无接触数据。碰墙评测需要在 MuJoCo 里加 `push_wall` 碰撞体，记录 `force_world` 真值；建议直接复用交接包 `r02` 的墙参数：

```text
wall_face_center = [0.36524522, -0.26025218, 0.93703214]
wall_half_size   = [0.01, 0.01, 0.01]
wall_friction    = [0.65, 0.005, 0.0001]
```

## 10. 当前状态与风险

| 项 | 状态 |
|---|---|
| F0 接口 / 自测 | 完成 |
| MuJoCo G1 固定基座 | 完成 |
| 500 Hz 无接触数采 | 完成 |
| NEXT H5 转换 | 完成 |
| 官方 NEXT 离线训练 | 20 epochs 完成，val RMSE 0.100 N·m |
| 官方 NEXT ROS2 | 未装 ROS2 |
| LETS 训练 | 20 epochs 完成，val RMSE 0.094 N·m |
| 碰墙仿真场景 | 待建 |
| 主项目 `copre_sim` / sonic_g1 / P1.1a 日志 | 缺失 |

主要风险：

1. menagerie G1 与 sonic_g1 的碰撞几何、手部模型、惯量未逐项比对。
2. 正弦激励不能替代任务匹配轨迹，NEXT 在工作区边缘可能精度不足。
3. LETS 的 200 Hz 重采样和 `ddq` 质量直接影响残差标签。
4. 没有主项目日志，F1 的“与 P1.1a 对齐”无法验收。

## 11. 里程碑

| 阶段 | 交付 |
|---|---|
| F0 | 接口、自测、失败样例（完成） |
| F1 | 固定基座 RNEA、TCP 雅可比、r01/r02 对齐 |
| F2 | LETS 残差 GRU、12 分钟训练、测力精度 |
| NEXT | 离线训练 + checkpoint + 自由空间残差 |
| 评测 | 自由空间 + 碰墙 + 已知负载 |
| F3/F4 | SONIC 浮动基座、PICO 遥操（需主项目） |

## 12. 最短复现命令

```bash
cd g1_force_estimation
uv sync --python 3.11
uv run python -m tools.fetch_g1_model

uv run python -m force_estimator.selfcheck
uv run pytest
uv run python -m tools.replay_handoff

uv run python -m tools.record_free_motion --duration 600 --seed 0
uv run python -m tools.to_next_h5 \
  --input data/free/free_00.h5 \
  --output data/next/free_00.h5

# NEXT 官方环境
uv venv --python 3.12 .venv-next
source .venv-next/bin/activate
uv pip install "numpy<2.0" pyyaml termcolor h5py torch cffi scipy
PYTHONPATH=third_party/factr2_next/src/factr2_next \
python -m factr2_next.training.train --config data/next/train.yaml

# LETS：RNEA + GRU
uv run python -m tools.build_lets_dataset \
  --h5-glob "data/free/free_*.h5" \
  --out-dir data/lets
uv run python -m lets.train \
  --data-dir data/lets \
  --out runs/lets_g1_12min \
  --epochs 20
```

## 13. 常见问题

| 现象 | 原因 | 处理 |
|---|---|---|
| `import pinocchio` 失败 | 未装 Pinocchio | `uv pip install pin` 或 `ros-jazzy-pinocchio` |
| `ros2` 命令不存在 | 没 source ROS | `source /opt/ros/jazzy/setup.bash` |
| `libGL.so.1` / EGL 报错 | 缺图形库或选了错误后端 | `sudo apt install libgl1 libegl1`；无 GPU 时改用 OSMesa 后端 |
| 初始位姿出现接触 | 手指与腕部/髋部自碰 | 自由数据关闭 `_hand_*` 碰撞 |
| NEXT 找不到 H5 key | 用了扁平 H5 | 先跑 `tools.to_next_h5` |
| `factr2_next` 导入失败 | 没设 PYTHONPATH | 加 `third_party/factr2_next/src/factr2_next` |
| 训练 loss 不降 | 归一化/数据太少/学习率 | 先 12 分钟数据，再按官方默认 |
| 模型文件缺失 | 未拉 menagerie | `python -m tools.fetch_g1_model` |
| 训练很慢 | 默认 CPU | `train.yaml` 改 `device: cuda`，装 CUDA 版 torch |

## 14. 真机迁移方案

目标：把仿真里验证过的 NEXT / LETS 迁移到真机 G1。顺序：固定基座右臂 → 浮动基座 + 双臂 → SONIC / PICO 集成；不要一上来做双臂闭环。

### 14.1 先确认接口

| 项 | 必须 | 用途 |
|---|---|---|
| 关节位置 `q` | 是 | 输入历史 |
| 关节速度 `dq` | 是 | 输入历史 / `ddq` |
| 实际关节力矩 `tau` 或电流 | 是 | `tau_measured`，不能用目标力矩代替 |
| 目标关节位置 `q_cmd` | NEXT 必须 | 跟踪误差 `q_cmd - q` |
| 反馈频率 | ≥ 200 Hz | NEXT 100 Hz / LETS 200 Hz |
| 关节顺序、正负号 | 是 | 与 URDF / 动力学模型一致 |
| 夹爪 / TCP | 是 | 末端三维力映射 |
| 底层 PID / PD 参数 | 是 | 训练和部署保持一致 |
| 急停、限幅、软限位 | 是 | 真机采集与接触实验安全 |

### 14.2 模型与标定

1. 用主项目 sonic_g1 的 URDF / MJCF，不要拿 menagerie 模型直接上真机。
2. 用 Pinocchio 加载 URDF，先核对正运动学、TCP 雅可比、RNEA 与仿真一致。
3. 力矩标定：空载悬停零偏、电流—关节力矩系数 `Kt * N`、正负号、温度漂移。
4. 时间同步：`q, dq, tau, q_cmd` 必须在同一控制周期；记录时间戳和滤波延迟。

### 14.3 真机数采与评测

- 无接触训练数据：任务匹配轨迹 + 广泛激励，每臂 10–12 分钟；按完整轨迹保存，滑窗不跨轨迹。
- 禁止把人手拖动示教阶段的数据混进训练，外力会污染自由空间动力学。
- 接触评测：接触面下方力传感器；覆盖 1–3 N 轻触、10–30 N 持续按压；已知重量 0.5 / 1.5 / 3.0 kg，空中悬停 10 s。
- 同步记录 `f_under` 作为真值；真值只用于评估和阈值标定，不进入训练。

### 14.4 在线部署形态

```text
NEXT（100 Hz）：
  ring buffer 50 帧 [q, dq, q_cmd - q]
  tau_free = LSTM(history)
  tau_ext = tau_measured - tau_free

LETS（200 Hz）：
  ring buffer 160 帧 [sin(q), cos(q), dq, ddq]
  tau_rnea = RNEA(q, dq, ddq)   # URDF/Pinocchio
  tau_ext = tau_measured - tau_rnea - GRU(history)
```

- `ddq` 用因果低通 + 差分，不用未来帧。
- 末端力：`F = (J.T)^+ @ tau_ext`，J 取 TCP 点平移雅可比。
- 先离线回放真机日志验证，再接实时控制；实时监控频率、丢帧、延迟。
- 首版只做接触提醒，不直接用估计力阻塞运动；软阈值 + 人工急停。
- 训练与部署保持 PID/PD 参数一致；模型与机械臂、负载状态绑定。

### 14.5 Sim2Real 差距

- 质量、惯量、摩擦、传动间隙、线缆阻力、电机响应和仿真都有差异；必须以真机无接触数据重训或微调。
- 不要把仿真权重直接当真机验收结果；上机前先做空载零漂和残差基线。
- 真机噪声、延迟、量化、温漂需要单独评估；仿真侧可加噪声和延迟做鲁棒性测试。
- 双臂 / 浮动基座存在动力学耦合；先固定基座单臂通过，再评估独立建模或耦合补偿。
- 安全边界：限速、限力、软限位、急停；无传感器力估计不能作为唯一安全保护。

### 14.6 验收顺序

1. 真机空载自由运动：残差 RMSE / MAE，先接近仿真水平。
2. 接触面按压：合力误差、夹角、检测延迟。
3. 已知负载悬停/平移：排除负载误报，评估负载补偿。
4. 接入 SONIC 浮动基座与 PICO 遥操，再做闭环实验。

## 15. 参考

- NEXT 代码：<https://github.com/philiphan0109/factr2_next>
- NEXT 论文：<https://arxiv.org/abs/2606.12406>
- LETS 论文：<https://arxiv.org/abs/2610.14889>
- MuJoCo Menagerie：<https://github.com/google-deepmind/mujoco_menagerie>
