# 报告范围

本报告记录 G1 无传感器接触力估计在仿真 12 分钟无接触数据上的 NEXT 与 LETS 收敛训练结果、对比分析和 URDF 依赖讨论

当前数据均为无噪声仿真自由空间数据，不包含碰墙接触，结论只适用于自由空间力矩残差，不代表接触检测或三维力估计精度

# 1. 数据与划分

| 项 | 配置 |
|---|---|
| 原始数据 | 500 Hz，12 条 × 60 s，共 12 分钟无接触右臂运动 |
| 训练 / 验证 | 前 10 条训练，后 2 条 `free_10`、`free_11` 验证 |
| NEXT 数据集 | 100 Hz，滑窗 history 50，每条 6000 帧 |
| NEXT 窗口数 | 训练 59,510；验证 11,902 |
| LETS 数据集 | 200 Hz，滑窗 history 160，每条 12,001 帧 |
| LETS 窗口数 | 训练 118,420；验证 23,684 |
| LETS `ddq` | 重采样到 200 Hz 后，对 `dq` 做有限差分 + 因果 EMA 低通（alpha 0.3） |

# 2. NEXT 训练结果

## 2.1 配置

- 官方 `factr2_next`，不修改网络结构
- 输入：历史 50 帧 `[q, dq, q_cmd - q]`，21 维
- 网络：LSTM 128×2，head 256×2，dropout 0.1，stateless 滑窗
- 训练：batch 2048，最多 120 epochs，patience 15，min_delta 1e-4，Adam lr 1e-3，CPU 训练
- 保存验证集最优 checkpoint：best epoch 118

## 2.2 整体结果

| 指标 | 数值 |
|---|---|
| best epoch | 118 / 120 |
| train loss @ best | `0.0108` |
| val loss @ best | `0.0166` |
| val RMSE | `0.0473 N·m` |
| val MAE | `0.0284 N·m` |
| 验证集 R²（7 关节平均） | `0.982` |

![NEXT LSTM 训练曲线](@./g1_force_estimation/docs/reports/next_training_curve.png)

## 2.3 分关节结果

| 关节 | RMSE (N·m) | MAE (N·m) | R² |
|---|---|---|---|
| right_shoulder_pitch | 0.0773 | 0.0557 | 0.9828 |
| right_shoulder_roll | 0.0663 | 0.0490 | 0.9921 |
| right_shoulder_yaw | 0.0492 | 0.0320 | 0.9832 |
| right_elbow | 0.0424 | 0.0249 | 0.9555 |
| right_wrist_roll | 0.0153 | 0.0110 | 0.9892 |
| right_wrist_pitch | 0.0232 | 0.0136 | 0.9811 |
| right_wrist_yaw | 0.0174 | 0.0127 | 0.9931 |

误差主要在肩部两轴，腕部两轴较小；验证集 R² 最低为肘关节 0.9555

# 3. LETS 训练结果

## 3.1 配置

- 自建 `lets/`：MuJoCo `mj_rne` 计算刚体项，单层 96-unit GRU 拟合残差
- 输入：历史 160 帧 `[sin(q), cos(q), dq, ddq]`，28 维
- 标签：`tau_measured - tau_rnea`
- 训练：batch 1024，最多 100 epochs，patience 15，min_delta 1e-4，Adam lr 1e-3，CPU 训练
- 不使用 `q_cmd`，避免接触信息泄漏和控制器参数耦合
- 保存验证集最优 checkpoint：best epoch 100

## 3.2 整体结果

| 指标 | 数值 |
|---|---|
| best epoch | 100 / 100 |
| RNEA-only 残差 RMS | 全数据 `0.165 N·m`；验证集 `0.168 N·m` |
| train loss @ best | `0.0034` |
| val loss @ best | `0.0504` |
| val RMSE | `0.0381 N·m` |
| val MAE | `0.0126 N·m` |
| 验证集 R²（7 关节平均） | `0.955` |
| 相比 RNEA-only 验证 RMSE | 降低约 77% |

![LETS GRU 训练曲线](@./g1_force_estimation/docs/reports/lets_training_curve.png)

## 3.3 分关节结果

| 关节 | RNEA-only RMS | LETS RMSE | LETS MAE | LETS R² |
|---|---|---|---|---|
| right_shoulder_pitch | 0.1877 | 0.0642 | 0.0220 | 0.8726 |
| right_shoulder_roll | 0.2087 | 0.0504 | 0.0181 | 0.9415 |
| right_shoulder_yaw | 0.1857 | 0.0454 | 0.0153 | 0.9401 |
| right_elbow | 0.1663 | 0.0178 | 0.0080 | 0.9885 |
| right_wrist_roll | 0.1410 | 0.0107 | 0.0058 | 0.9942 |
| right_wrist_pitch | 0.1498 | 0.0292 | 0.0121 | 0.9621 |
| right_wrist_yaw | 0.1220 | 0.0136 | 0.0071 | 0.9875 |

LETS 在 6 个关节上优于 NEXT，仅在腕 pitch 上误差略高于 NEXT

## 3.4 训练充分性

- NEXT 跑满 120 epochs，best epoch 118，最后 1 epoch val loss 0.0171，已接近平台
- LETS 跑满 100 epochs，best epoch 100，val loss 最后仍有小幅下降
- 两者都保存验证集最优 checkpoint；如果继续增加 epochs，LETS 可能还会小幅改善

# 4. NEXT 与 LETS 对比

| 项 | NEXT | LETS |
|---|---|---|
| 采样率 / 历史 | 100 Hz / 50 帧 | 200 Hz / 160 帧 |
| 输入 | `[q, dq, q_cmd - q]`，21 维 | `[sin q, cos q, dq, ddq]`，28 维 |
| 网络 | LSTM 128×2 + head 256×2 | 单层 GRU 96 |
| 是否使用 `q_cmd` | 是 | 否 |
| 预测目标 | 自由空间总力矩 `tau_free` | RNEA 后残差 `tau - tau_rnea` |
| 训练 epochs | 120，best 118 | 100，best 100 |
| 验证 RMSE | `0.0473 N·m` | `0.0381 N·m` |
| 验证 MAE | `0.0284 N·m` | `0.0126 N·m` |
| 验证集 R²（平均） | `0.982` | `0.955` |
| 分关节胜出 | 腕 pitch | 其余 6 个关节 |

- LETS 验证 RMSE 比 NEXT 低约 19%，MAE 低约 55%
- LETS 的 R² 低于 NEXT，因为两者预测目标不同：NEXT 预测总自由空间力矩，LETS 预测 RNEA 后的较小残差，归一化 loss 和 R² 不能直接横向比较
- 20 epochs 快速基线到收敛训练的改善：NEXT RMSE `0.100 → 0.047`，LETS RMSE `0.094 → 0.038`
- 仿真中 RNEA 使用的模型与数据生成完全一致，LETS 的刚体项几乎完美；真机 URDF 有误差时优势会缩小
- 两者都只测了无接触自由空间，未测接触

# 5. URDF 要求与敏感性

## 5.1 NEXT

- 不需要质量、质心、惯量
- 只需要运动学：关节轴、连杆偏移、TCP
- 只输出关节外力矩时甚至不需要 URDF；转三维力时才需要 TCP 雅可比
- 对 URDF 质量容忍度高，适合动力学参数未知的平台

## 5.2 LETS

- 需要运动学准确，否则 Jacobian 和 RNEA 几何都错
- 需要合理的名义惯性参数，但不需要非常精确
- RNEA 只提供物理基线，摩擦、传动、执行器、参数误差由残差 GRU 吸收
- 如果 URDF 惯性参数很差，RNEA-only 残差会很大，GRU 压力增大；严重时不如直接用 NEXT

## 5.3 建议补的实验

- 在仿真中对连杆质量、质心、惯量做 ±20% / ±50% 扰动，重算 RNEA 与残差标签，比较 NEXT 和 LETS 的退化幅度
- 该实验能直接量化两者对 URDF 误差的敏感度，用于决定真机先上哪套

# 6. 局限与后续

- 当前只有正弦激励轨迹，没有任务匹配轨迹，NEXT 在工作区边缘可能精度不足
- 没有碰墙接触场景，无法评价接触检测、三维力方向、时延和漏检
- 验证集只有 2 条轨迹，结论存在方差；建议多 seed 和更多轨迹验证
- 后续：补碰墙场景、任务匹配轨迹、URDF 扰动实验、真机无接触数据重训

# 7. 复现命令与文件

```bash
# NEXT 收敛训练
python -m tools.train_next --config data/next/train_converged.yaml --epochs 120 --patience 15 --min-delta 1e-4 --device cpu

# LETS 收敛训练
python -m tools.build_lets_dataset --h5-glob "data/free/free_*.h5" --out-dir data/lets
python -m lets.train --data-dir data/lets --out runs/lets_g1_12min_converged --epochs 100 --patience 15 --min-delta 1e-4 --batch-size 1024 --device cpu
```

相关文件：

- NEXT 收敛指标：`docs/reports/next_g1_12min_converged_metrics.json`
- NEXT 收敛评估：`docs/reports/next_g1_12min_converged_eval.json`
- LETS 收敛指标：`docs/reports/lets_g1_12min_converged_metrics.json`
- LETS 收敛评估：`docs/reports/lets_g1_12min_converged_eval.json`
- NEXT 曲线：`docs/reports/next_training_curve.png`
- LETS 曲线：`docs/reports/lets_training_curve.png`
- NEXT checkpoint：`runs/next_g1_12min_converged_single_20261215_171011/model.pt`
- LETS checkpoint：`runs/lets_g1_12min_converged/lets_gru.pt`
