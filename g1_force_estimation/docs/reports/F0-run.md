# F0 复核记录：估计器接口、合成数据与异常自测

- 日期：2026-12-13
- 执行人：刘丰源
- 交接包版本：仿真实首版 v0.1，2026-12-12
- 结论：**F0 通过**（接口、投影、异常处理、左右隔离）；F1 待主项目 `copre_sim` 与 sonic_g1 模型。

## 1. 交接包完整性

| 检查 | 结果 |
|---|---|
| `SHA256SUMS` 12 项 | 全部通过 |
| `examples/check_projection.py` | `[2. -3. 6.]`，模长 `7.0000000000000036` |
| `examples/check_inputs.py` | `r01 2f38c6c2094144ad9965313bf37e85b2 right`；`r02 50928d3a42314848a950617d5144f16b right` |

包内结构：

```text
inputs/r01|r02/        proprio.npz (1300x7, 500 Hz) + model.json
evaluation/r01|r02/    truth.jsonl + metadata.json
evaluation/summary.json
examples/              check_projection.py, check_inputs.py
G1-三维接触力估计子项目交接书.pdf/docx
README.md, SHA256SUMS
```

样例覆盖：`r01` 右手空推（free），`r02` 碰墙（wall）。`summary.json` 记录 r02 首触 0.968 s、分离 1.730 s、持续 0.762 s，首触世界系合力 `[-11.62, 2.18, 0.55] N`，峰值合力模长 `15.24 N`。

## 2. 环境

| 项 | 值 |
|---|---|
| OS | Windows 11 |
| Python | 3.11（uv 管理） |
| NumPy | 2.4.6 |
| MuJoCo | 3.3.7 |
| PyTorch | 2.15.0+cpu |
| G1 模型 | `mujoco_menagerie/unitree_g1/g1_with_hands.xml`，固定基座后 nq=nv=nu=43 |
| TCP | `right_palm_tcp`，挂在 `right_wrist_yaw_link`，局部位置 `[0.09, 0.015, -0.023]`，四元数 `[0.7071, -0.7071, 0, 0]` |

## 3. 命令与结果

```bash
uv run python -m force_estimator.selfcheck --case synthetic
```

输出：

```text
[PASS] f0.1 direction and norm [2.0, -3.000000000000001, 6.000000000000003] 7.000000000000003
[PASS] f0.1 reverse torque reverses force [-2.0, 3.000000000000001, -6.000000000000003]
[PASS] f0.2 rank deficiency is rejected jacobian_rank_deficient rank 2
[PASS] f0.3 timestamp order/gap reset history
[PASS] f0.4 left/right estimators are isolated
[PASS] f0.4 wrong joint order raises JointOrderError
[PASS] f0.4 non-finite input returns invalid with reason
RESULT PASS
```

```bash
uv run pytest
# 15 passed
```

```bash
uv run python -m tools.replay_handoff
# r01: no contact frames, skip
# r02: 381 contact frames, max projection error 1.362e-14 N
```

`r02` 的 381 个接触帧里，用真值力重建 `J.T @ force` 再投影，最大误差 1.4e-14 N；说明关节顺序、TCP 雅可比与力符号约定和交接包一致。

```bash
uv run python -m tools.check_sim_env
# mujoco 3.3.7
# nq=50 nv=49 nu=43 timestep=0.002
# tcp site id: 4 world pos: [-0.031415, -0.225243, 0.627989]
# gravity/bias torque: [0.621948, -1.917975, -0.237279, -0.125684, 0.000838, -0.109774, -0.141049]
# tcp translational jacobian: 3x7
```

```bash
uv run python -m tools.record_free_motion --duration 2 --seed 0 --output data/free/test.h5
# {'run_id': 'free_00', 'frames': 1000, 'duration_s': 2.0, 'control_hz': 500.0}
```

## 4. F0 验收项对照

| 交接书自测 | 实现 | 结果 |
|---|---|---|
| F0.1 方向：`J.T @ force = tau_ext` | 无阻尼最小二乘；反向力矩反向 | 通过，误差 < 1e-9 |
| F0.1 模长 | `norm([2,-3,6]) = 7` | 通过 |
| F0.2 退化：`J` 第三行清零 | 秩 2，`valid=False`，reason=`jacobian_rank_deficient`，力置零 | 通过 |
| F0.3 时序：乱序、断流、重置 | 乱序/断流清空历史并返回 invalid；下一帧重新预热 | 通过 |
| F0.4 隔离：左右臂、错误关节名 | 左右实例独立；错误顺序抛 `JointOrderError`；无真值文件也能运行 | 通过 |
| 非有限输入 | `valid=False`，reason=`non_finite_input` | 通过 |

## 5. 接口决定

- `EstimateResult.reason` 是机器可读字符串：`warming_up`、`timestamp_non_monotonic`、`timestamp_gap`、`non_finite_input`、`jacobian_rank_deficient`、`force_exceeds_limit`。
- 力方向约定：关节外力矩 `tau_ext` 与末端力 `force` 满足 `J.T @ force = tau_ext`；`force` 为世界系下环境作用在手部的合力。
- F0 不读取 `evaluation/`；真值只在预测落盘后由测试人员使用。
- `predictor` 是 F1/F2 的唯一替换点：RNEA 或 GRU 残差模型输出 7 维 `tau_free`。

## 6. 未完成 / 风险

1. **主项目源码缺失**：`copre_sim/g1.py`、`push.py`、`PROJECT_PLAN.md`、`docs/WORKFLOW.md` 不在交接包内，F1 的“与 P1.1a 日志逐项对齐”无法执行。
2. **模型差异**：menagerie G1 与 sonic_g1 的碰撞几何、手部网格、基座定义未逐项比对；当前只对齐了关节名、关节顺序和 TCP 局部变换。
3. **手部自碰**：初始位姿下手指与腕部/髋部有穿透，自由运动数采取样时关闭了手指碰撞；不影响手臂刚体动力学，但 F3 双臂接触实验前要恢复并核对。
4. **RNEA 实现**：Windows 无 Pinocchio 轮子，暂用 MuJoCo `mj_rne`；固定基座等价，浮动基座需用 `mj_inverse` 并处理接触约束。
5. **NEXT 官方仓库**：ROS2 + `numpy<2`，与本目录的 NumPy 2.4 不兼容；官方仓库需独立环境，本目录先做无 ROS 的 PyTorch 复现。

## 7. 下一步

1. 向邬沁峰确认主项目仓库地址与访问方式，拿到 `copre_sim` 和 sonic_g1 资产。
2. 用 `r01/r02` 对齐 F1：固定基座 RNEA、TCP 雅可比、空推残差、碰墙方向与首触时刻。
3. 生成 12 分钟无接触数据（任务匹配 + 广泛激励），训练 LETS GRU 与 NEXT LSTM。
4. 按交接书第 5 节建立逐事件评测：首触 100 ms 窗口、合力模长误差、夹角、覆盖率、时延 P95。
