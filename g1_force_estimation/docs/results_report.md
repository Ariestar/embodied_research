# 报告范围

本报告记录 G1 无传感器接触力估计在仿真中的 12 分钟无接触数据上的 NEXT 与 LETS 训练结果、对比分析和 URDF 依赖讨论

当前数据均为无噪声仿真自由空间数据，不包含碰墙接触，因此结论只适用于自由空间力矩残差，不代表接触检测或三维力估计精度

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
- 训练：batch 2048，20 epochs，Adam lr 1e-3，CPU 约 4 分 30 秒

## 2.2 整体结果

| 指标 | 数值 |
|---|---|
| train loss | `0.7615 → 0.0394` |
| val loss | `0.4936 → 0.0656` |
| val RMSE | `0.1001 N·m` |
| val MAE | `0.0620 N·m` |
| 验证集 R²（7 关节平均） | `0.932` |

![NEXT LSTM 训练曲线](@./g1_force_estimation/docs/reports/next_training_curve.png)

## 2.3 分关节结果

| 关节 | RMSE (N·m) | MAE (N·m) | R² |
|---|---|---|---|
| right_shoulder_pitch | 0.1544 | 0.1132 | 0.9312 |
| right_shoulder_roll | 0.1610 | 0.1301 | 0.9535 |
| right_shoulder_yaw | 0.0993 | 0.0707 | 0.9313 |
| right_elbow | 0.0701 | 0.0427 | 0.8782 |
| right_wrist_roll | 0.0277 | 0.0196 | 0.9642 |
| right_wrist_pitch | 0.0453 | 0.0277 | 0.9276 |
| right_wrist_yaw | 0.0520 | 0.0299 | 0.9386 |

误差主要在肩部两轴，腕部两轴较小；肘关节 R² 最低（0.878），腕 roll R² 最高（0.964）

# 3. LETS 训练结果

## 3.1 配置

- 自建 `lets/`：MuJoCo `mj_rne` 计算刚体项，单层 96-unit GRU 拟合残差
- 输入：历史 160 帧 `[sin(q), cos(q), dq, ddq]`，28 维
- 标签：`tau_measured - tau_rnea`
- 训练：batch 1024，20 epochs，Adam lr 1e-3，CPU 约 10 分钟
- 不使用 `q_cmd`，避免接触信息泄漏和控制器参数耦合

## 3.2 整体结果

| 指标 | 数值 |
|---|---|
| RNEA-only 残差 RMS | 全数据 `0.165 N·m`；验证集 `0.168 N·m` |
| train loss | `0.9310 → 0.0393` |
| val loss | `1.0441 → 0.3199` |
| val RMSE | `0.0941 N·m` |
| val MAE | `0.0469 N·m` |
| 验证集 R²（7 关节平均） | `0.704` |
| 相比 RNEA-only 验证 RMSE | 降低约 44% |

![LETS GRU 训练曲线](@./g1_force_estimation/docs/reports/lets_training_curve.png)

## 3.3 分关节结果

| 关节 | RNEA-only RMS | LETS RMSE | LETS MAE | LETS R² |
|---|---|---|---|---|
| right_shoulder_pitch | 0.1877 | 0.1440 | 0.0801 | 0.3581 |
| right_shoulder_roll | 0.2087 | 0.1209 | 0.0577 | 0.6638 |
| right_shoulder_yaw | 0.1857 | 0.0870 | 0.0388 | 0.7801 |
| right_elbow | 0.1663 | 0.0517 | 0.0271 | 0.9035 |
| right_wrist_roll | 0.1410 | 0.0386 | 0.0237 | 0.9250 |
| right_wrist_pitch | 0.1498 | 0.1156 | 0.0768 | 0.4039 |
| right_wrist_yaw | 0.1220 | 0.0396 | 0.0238 | 0.8938 |

LETS 在 5 个关节上明显优于 NEXT（肩 pitch、肩 roll、肩 yaw、肘、腕 yaw），在腕 roll 和腕 pitch 上误差高于 NEXT

腕 pitch 误差 `0.1156 N·m`，R² 仅 `0.404`；肩 pitch R² 也只有 `0.358`，说明当前 GRU 对这两个关节的残差建模仍不充分

## 3.4 训练充分性

- val loss 最后 1 epoch 仍下降约 8%，20 epochs 未收敛
- train loss `0.0393` 与 val loss `0.3199` 仍有明显差距，存在过拟合或分布覆盖不足
- 当前结果只能作为 20 epochs 基线，不能作为 LETS 最终精度

# 4. NEXT 与 LETS 对比

| 项 | NEXT | LETS |
|---|---|---|
| 采样率 / 历史 | 100 Hz / 50 帧 | 200 Hz / 160 帧 |
| 输入 | `[q, dq, q_cmd - q]`，21 维 | `[sin q, cos q, dq, ddq]`，28 维 |
| 网络 | LSTM 128×2 + head 256×2 | 单层 GRU 96 |
| 是否使用 `q_cmd` | 是 | 否 |
| 预测目标 | 自由空间总力矩 `tau_free` | RNEA 后残差 `tau - tau_rnea` |
| 验证 RMSE | `0.1001 N·m` | `0.0941 N·m` |
| 验证 MAE | `0.0620 N·m` | `0.0469 N·m` |
| 分关节胜出 | 腕 roll、腕 pitch | 其余 5 个关节 |
| 训练时间（CPU） | 约 4.5 分钟 | 约 10 分钟 |

LETS 验证 RMSE 比 NEXT 低约 6%，MAE 低约 24%

注意这不是严格同条件对比：

- 采样率、历史长度、输入维度和预测目标都不同
- NEXT 预测总自由空间力矩，LETS 预测 RNEA 后的残差，归一化 loss 不能直接横向比较
- 仿真中 RNEA 使用的模型与数据生成完全一致，LETS 的刚体项几乎完美；真机 URDF 有误差时优势会缩小
- 两者都只测了无接触自由空间，未测接触

# 5. 收敛性建议

- 20 epochs 是官方 `train.yaml` 的快速 smoke 配置，不是最终收敛配置
- 当前 NEXT val loss 最后 1 epoch 仍下降约 3%，LETS 下降约 8%，两者都未收敛
- 建议正式训练统一采用：
  - 验证集 early stopping，patience 10–20 epochs
  - 保存验证集最优 checkpoint，而不是最后一个 epoch
  - 测试集不参与 early stopping
  - NEXT 和 LETS 用相同数据划分、相同停止标准
  - 至少 3 个随机种子，报告 mean ± std
- 不建议只看 train loss 到 0，回归任务的训练损失可以很低但泛化变差

# 6. URDF 要求与敏感性

## 6.1 NEXT

- 不需要质量、质心、惯量
- 只需要运动学：关节轴、连杆偏移、TCP
- 只输出关节外力矩时甚至不需要 URDF；转三维力时才需要 TCP 雅可比
- 对 URDF 质量容忍度高，适合动力学参数未知的平台

## 6.2 LETS

- 需要运动学准确，否则 Jacobian 和 RNEA 几何都错
- 需要合理的名义惯性参数，但不需要非常精确
- RNEA 只提供物理基线，摩擦、传动、执行器、参数误差由残差 GRU 吸收
- 如果 URDF 惯性参数很差，RNEA-only 残差会很大，GRU 压力增大；严重时不如直接用 NEXT

## 6.3 建议补的实验

- 在仿真中对连杆质量、质心、惯量做 ±20% / ±50% 扰动，重算 RNEA 与残差标签，比较 NEXT 和 LETS 的退化幅度
- 该实验能直接量化两者对 URDF 误差的敏感度，用于决定真机先上哪套

# 7. 局限与后续

- 当前只有正弦激励轨迹，没有任务匹配轨迹，NEXT 在工作区边缘可能精度不足
- 没有碰墙接触场景，无法评价接触检测、三维力方向、时延和漏检
- 评估数据量小，验证集只有 2 条轨迹，结论存在方差
- 后续：补碰墙场景、训练到收敛、多 seed、任务匹配轨迹、真机无接触数据重训

# 8. 复现命令与文件

```bash
# NEXT
PYTHONPATH=third_party/factr2_next/src/factr2_next \
python -m factr2_next.training.train --config data/next/train.yaml

# LETS
python -m tools.build_lets_dataset --h5-glob "data/free/free_*.h5" --out-dir data/lets
python -m lets.train --data-dir data/lets --out runs/lets_g1_12min --epochs 20
```

相关文件：

- NEXT 指标：`docs/reports/next_g1_12min_metrics.json`
- LETS 指标：`docs/reports/lets_g1_12min_metrics.json`
- NEXT 曲线：`docs/reports/next_training_curve.png`
- LETS 曲线：`docs/reports/lets_training_curve.png`
- NEXT checkpoint：`runs/next_g1_12min_single_20261215_162022/model.pt`
- LETS checkpoint：`runs/lets_g1_12min/lets_gru.pt`
