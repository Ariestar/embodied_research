# G1 三维接触力估计复现

邬沁峰 2026-12-12 交接包的本机落地目录。目标是先在仿真中复现 **NEXT**（FACTR 2 的力矩估计模块）与 **LETS**（RNEA + GRU 残差），再接入固定基座 / 浮动基座 G1。

## 交接包回执

- 来源：飞书单聊文件 `G1-三维接触力估计交接包.zip`（2026-12-12 20:06）。
- 校验：包内 `SHA256SUMS` 共 12 项全部通过；`handoff/` 是未修改副本。
- 两份 Python 示例在本机通过：
  - `check_projection.py` → `[2, -3, 6] N`，模长 `7 N`
  - `check_inputs.py` → `r01 2f38c6c2… right`、`r02 50928d3a… right`
- 首张任务单是 **F0**：估计器接口、合成数据回放、异常自测；F1 才需要主项目 `copre_sim` 与 G1 模型。

## 目录

| 路径 | 内容 |
|---|---|
| `handoff/` | 交接包原件（交接书 PDF/DOCX、两组 500 Hz 样例、真值、示例） |
| `force_estimator/` | F0 估计器接口、3D 力投影、自测 |
| `tests/force_estimator/` | 15 个 pytest 用例 |
| `sim/` | MuJoCo G1 模型、自由运动数采 |
| `tools/` | 环境检查、模型拉取、数采 CLI |
| `docs/reports/` | F0 复核记录 |

## 环境

- 目标：Ubuntu 24.04 服务器（无桌面），Python 3.11 + `uv`；`uv sync --python 3.11` 安装 NumPy / MuJoCo 3.3.7 / PyTorch / h5py。
- NEXT 官方代码另建 Python 3.12 + `numpy<2` 环境（`.venv-next`）。
- G1 模型来自 `mujoco_menagerie/unitree_g1/g1_with_hands.xml`（稀疏 clone，约 38 MB）：

```bash
uv run python -m tools.fetch_g1_model
```

## 复现命令

```bash
# F0 自测：投影方向、秩亏、时序、左右隔离
uv run python -m force_estimator.selfcheck --case synthetic

# 单元测试
uv run pytest

# 用交接包真值反投影，校验关节顺序、TCP 雅可比与力符号
uv run python -m tools.replay_handoff

# MuJoCo / 模型 / RNEA / TCP 雅可比检查
uv run python -m tools.check_sim_env

# 生成一段无接触右臂数据（500 Hz HDF5）
uv run python -m tools.record_free_motion --duration 10 --seed 0

# 转成 NEXT 官方 H5 格式（100 Hz）
uv run python -m tools.to_next_h5 \
  --input data/free/free_00.h5 \
  --output data/next/free_00.h5
```

NEXT 官方代码在 `third_party/factr2_next`（commit `0df02c5`），离线训练不需要 ROS：

```bash
uv venv --python 3.12 .venv-next
source .venv-next/bin/activate
uv pip install "numpy<2.0" pyyaml termcolor h5py torch cffi scipy
PYTHONPATH=third_party/factr2_next/src/factr2_next \
python -m factr2_next.training.train --config <train.yaml>
```

LETS 没有公开代码，自建 RNEA + GRU：

```bash
uv run python -m tools.build_lets_dataset \
  --h5-glob "data/free/free_*.h5" \
  --out-dir data/lets
uv run python -m lets.train \
  --data-dir data/lets \
  --out runs/lets_g1_12min \
  --epochs 20
```

## F0 接口

`ForceEstimator(config, predictor=None)`，单臂一个实例。

- 输入：`timestamp, q, dq, q_cmd, tau, jacobian(3x7), tcp_pos`，关节顺序固定为交接书右臂 7 轴。
- 输出：`force(3), force_norm, tau_free, tau_ext, ready, valid, reason, rank`。
- 默认 `tau_free = 0`，F1 接入 MuJoCo RNEA 或 LETS 残差网络后替换 predictor。
- 方向约定：`J.T @ force = tau_ext`；`force` 为环境作用在手上的世界系合力。
- 异常：秩亏、断流、乱序、非有限输入返回 `valid=False` 与 reason；关节顺序错误抛 `JointOrderError`；左右臂各自实例互不影响。

## 已确认的边界

- 交接包不含 G1 网格、主项目源码或权重；本目录用公开 menagerie G1 代替 sonic_g1。关节名与 TCP 局部变换取自 `inputs/r01/model.json`，但碰撞几何和手部模型不完全一致。
- 自由运动数采关闭了手指碰撞（手部网格在初始位姿会与腕部/髋部自碰），只保留手臂动力学。
- LETS 的 RNEA 在服务器上优先用 Pinocchio；纯仿真侧也可用 MuJoCo `mj_rne`，固定基座下两者等价。
- NEXT 官方仓库是 ROS2 实现并固定 `numpy<2`；离线训练直接复用官方 `training/`，在线录制/推理再走 ROS2。

## 下一阶段

1. **F1**：固定基座 RNEA + TCP 雅可比，用交接包 `r01/r02` 复核空推与碰墙方向。
2. **F2**：LETS 残差 GRU（输入 `[sin q, cos q, dq, ddq]`，160 帧 @ 200 Hz，输出 7 维残差），按论文协议 12 分钟训练数据。
3. **NEXT**：100 Hz、50 帧滑窗 LSTM，输入 `[q, dq, q_cmd-q]`，目标是 `tau`。
4. **F3/F4**：浮动基座双臂与 PICO 遥操，需要主项目 SONIC 仓库。

详见 [docs/reports/F0-run.md](docs/reports/F0-run.md)。

## 外部参考

- NEXT 代码：<https://github.com/philiphan0109/factr2_next>
- NEXT 论文：<https://arxiv.org/abs/2606.12406>
- LETS 论文：<https://arxiv.org/abs/2610.14889>
