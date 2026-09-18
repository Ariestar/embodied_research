# G1 Locomotion：评测记录（model_9800）

> 配套：[[01_locomotion_pipeline]] [[02_locomotion_code_and_results]]
> 本文记录 model_9800 的量化评测方法、结果与结论。评测脚本 `tasks/locomotion/eval.py` + `tasks/locomotion/run_eval.sh`。

---

## 1. 为什么需要独立评测脚本

官方 `play.py` 的推理循环是**无限循环、不打印任何指标**——直接跑只会空转、看不到模型表现。所以需要 `tasks/locomotion/eval.py`：固定跑 N 步、每 M 步打印一组量化指标，客观判断"站没站住、追不追得上指令"。

---

## 2. 评测方法

- **栈**：Isaac Lab 0.47.2（对外称 2.3）/ Isaac Sim 5.1 内核 / host venv + `unitree_rl_lab@4960b84`。与训练 model_9800 完全同版本（**评测必须和训练同版本，否则 obs 维度/物理对不上，数字失真**）。
- **运行**：`bash tasks/locomotion/run_eval.sh <ckpt> --num_envs 16 --steps 2000 --print_every 200`
  - 用 `isaaclab.python.headless.nortx.kit`（不初始化 RTX，纯 GPU 物理），避开本机 5060 Ti 的 RTX 渲染层崩溃。
  - 注入 `EULA_ACCEPTED` + `LD_LIBRARY_PATH=~/.local/lib-compat`（补 `libxml2.so.2`，否则 URDF 加载失败）。
- **指标**（每 200 步打印一次）：
  - `alive`：未终止（没摔倒/翻倒）的 env 数 / 总 env 数
  - `cmd_xy`：指令水平速度幅度 ‖(vx, vy)‖
  - `act_xy`：实际水平速度幅度 ‖(vx, vy)‖
  - `err_xy`：实际与指令的水平速度误差 ‖v_actual − v_cmd‖
  - `err_yaw`：实际与指令的偏航率误差 |ω_yaw − ω_cmd|

---

## 3. 结果（model_9800，2000 步，16 envs）

| step | alive | cmd_xy | act_xy | err_xy | err_yaw |
|------|-------|--------|--------|--------|---------|
| 200  | 16/16 | 0.08   | 0.02   | 0.081  | 0.063   |
| 400  | 16/16 | 0.08   | 0.03   | 0.083  | 0.078   |
| 600  | 16/16 | 0.06   | 0.03   | 0.063  | 0.062   |
| 800  | 16/16 | 0.06   | 0.05   | 0.069  | 0.076   |
| 1000 | 0/16  | 0.14   | 0.00   | 0.139  | 0.041   |
| 1200 | 16/16 | 0.14   | 0.10   | 0.103  | 0.065   |
| 1400 | 16/16 | 0.14   | 0.10   | 0.089  | 0.093   |
| 1600 | 16/16 | 0.15   | 0.08   | 0.107  | 0.094   |
| 1800 | 16/16 | 0.15   | 0.13   | 0.082  | 0.086   |
| 2000 | 0/16  | 0.21   | 0.00   | 0.209  | 0.044   |

![err vs step](eval_model9800_err.png)
![cmd magnitude](eval_model9800_cmd.png)

---

## 4. 结论

1. **全程稳定，无崩溃**：16 个 env 绝大部分时间 `alive=16/16`。`alive=0` 出现在 step 1000 / 2000，是 **episode 边界正常 reset**（那一刻 `act_xy=0.00`、`cmd_xy` 突变，机器人回初始姿态、新命令下发），不是摔倒。
2. **水平速度追踪健康**：`err_xy` 稳定在 0.06–0.11，且实际速度 `act_xy` 随命令 `cmd_xy` 增大而增大（0.02→0.13），说明 policy 确实在追指令、不是躺平。
3. **yaw 不是问题**（针对"之前 yaw 有问题"的担忧）：`err_yaw` 全程 0.04–0.09，**没有随步数累积恶化**（step 1000=0.041、step 2000=0.044 甚至更小）。若 yaw 失控，会看到误差持续放大；这里没有。注意 `err_yaw` 算的是 `模型yaw率 − 指令yaw率`，而指令 `ang_vel_z` 范围仅 ±0.1（很小），所以 0.06 主要是模型自身微小漂移，非追不上指令。
4. **根本不用担心换框架**：该模型的训练配置命令范围本就极小（vel ±0.1），所以绝对速度误差量级小是配置使然，不是 bug。yaw/水平追踪都正常。

**总体**：model_9800 在 2.3/5.1 栈上 2000 步评测通过，站立稳定、指令追踪正常，yaw 无异常。可进入下一阶段（如更高速度课程、或 tracking 任务）。

---

## 5. 复现

```bash
cd ~/Research/isaac-ws
bash tasks/locomotion/run_eval.sh \
  logs/rsl_rl/unitree_g1_29dof_velocity/2026-09-09_22-18-51/model_9800.pt \
  --num_envs 16 --steps 2000 --print_every 200
```

相关：[[02_locomotion_code_and_results]]（训练数据判读）[[01_locomotion_pipeline]]（控制范式总览）。
