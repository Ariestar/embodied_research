# 交接报告：20261215 周报修改

## 目标

完成飞书周报《20261215_刘丰源_周报》的最终修改；周报只保留 **NEXT 复现**，不写工程细节、部署细节和 LETS 对比，语言简洁

## 目标文档

- 飞书周报：https://ecngzra67x26.feishu.cn/wiki/S6qfwg4QtitToBkH22DcKyLinbw
- 本地源文件：`g1_force_estimation/docs/weekly_20261215.md`
- 参考格式：`20261114_刘丰源_周报` https://ecngzra67x26.feishu.cn/wiki/OixEw3WtwiDfl0kgTxqcp5urnSh
- NEXT 训练曲线：`g1_force_estimation/docs/reports/next_training_curve.png`
- 详细结果子文档（周报不引用，仅供查数）：https://ecngzra67x26.feishu.cn/wiki/OfNxwgH23iTwd6k094LcpXf3nhe

## 周报写作要求

用户明确要求：

1. 只保留 NEXT 的复现，不要写 LETS，不要写 F0 接口、仿真环境细节、pytest、服务器、SSH、Tailscale、dotfiles、TensorBoard、checkpoint 路径等工程/部署细节
2. 参考 `20261114_刘丰源_周报` 的结构：`# 背景`、`# 进展`、`### 一、...`、`# 后续计划`
3. 不要用“核心逻辑：”“结果：”“仿真环境：”这种 `xxx：` 前缀写法，直接写自然句或分条
4. 结果用 Markdown 原生表格
5. 每行结尾不要加句号 `。`
6. 全篇不要出现“学长”或“邬沁峰”
7. 保留 NEXT 训练曲线图片（本地路径写法 `![NEXT LSTM 训练曲线](@./g1_force_estimation/docs/reports/next_training_curve.png)`，工作目录为仓库根目录 `D:\Research\embodied_research`）
8. 篇幅短，一屏左右即可

建议结构：

```markdown
# 背景

本周主线：G1 无传感器接触力估计，先复现 NEXT，建立自由空间力矩预测基线

# 进展

### 一、NEXT 复现

- 直接复用官方 factr2_next，不手写网络
- 采集 12 分钟仿真无接触右臂运动数据，按 100 Hz 构造 50 帧历史窗口
- LSTM 输入 [q, dq, q_cmd - q]，学习自由空间力矩 tau_free，部署时按 tau_ext = tau_measured - tau_free 估计关节外力矩
- 训练到验证集收敛

| 指标 | 数值 |
|---|---|
| train loss | 待填最终值 |
| val loss | 待填最终值 |
| val RMSE | 待填最终值 |
| val MAE | 待填最终值 |

![NEXT LSTM 训练曲线](@./g1_force_estimation/docs/reports/next_training_curve.png)

# 后续计划

- 补充碰墙接触评测，验证 NEXT 在接触工况下的力估计效果
- 采集真机无接触数据，按真机力矩反馈和控制器参数重新训练并验证
```

## 收敛训练当前状态

2026-12-15 17:10 启动的收敛训练仍在服务器运行，周报数字以训练完成后的 `metrics.json` 为准

- NEXT：
  - 日志：`/root/lfy/g1_force_estimation/runs/next_converged.log`
  - 输出目录：`/root/lfy/g1_force_estimation/runs/next_g1_12min_converged_single_20261215_171011/`
  - 最近记录：epoch 84，train 0.012239，val 0.022467，val_rmse_nm 0.0560，val_mae_nm 0.0339
  - 结束条件：最多 120 epochs，patience 15，min_delta 1e-4
- LETS（周报不写）：`/root/lfy/g1_force_estimation/runs/lets_g1_12min_converged/`，日志 `runs/lets_converged.log`

服务器访问：`ssh cap4090`

训练结束后取最终 NEXT 指标：

```bash
ssh cap4090 "cat /root/lfy/g1_force_estimation/runs/next_g1_12min_converged_single_*/metrics.json"
```

`metrics.json` 中字段：

- `train_loss` / `val_loss`：list，取最优 epoch 对应值（`best_epoch`）
- `val_rmse_nm` / `val_mae_nm`：list，取 `best_epoch` 对应值
- `best_epoch`、`best_val_loss`

如果训练还没结束而必须先交周报，使用最新的 epoch 数据，并在提交后用最终 `metrics.json` 更新

## 修改与发布步骤

1. 修改本地 `g1_force_estimation/docs/weekly_20261215.md`，检查：

```bash
cd /d/Research/embodied_research
grep -n "学长\|邬沁峰\|核心逻辑：\|结果：\|。$" g1_force_estimation/docs/weekly_20261215.md
```

期望无输出

2. 覆盖飞书周报：

```bash
cd /d/Research/embodied_research
lark-cli docs +update --doc "S6qfwg4QtitToBkH22DcKyLinbw" --command overwrite --doc-format markdown --content "@g1_force_estimation/docs/weekly_20261215.md" --as user --format json
```

确认返回 `result: success`，`new_blocks` 中包含 image block；再 fetch 检查正文和图片

3. 提交并推送：

```bash
cd /d/Research/embodied_research
git add g1_force_estimation/docs/weekly_20261215.md
git commit -m "docs: simplify weekly report to NEXT reproduction

Co-Authored-By: Claude Code <noreply@anthropic.com>"
git push origin main
```

## 注意

- 不要把 LETS 结果写进周报
- 不要写服务器、端口、SSH alias、Tailscale、TensorBoard、路径、文件清单
- 结果表格使用原生 Markdown 表格，数值保留 4 位小数即可
- 行尾不要句号
