# G1 Locomotion：Command → Motion 控制范式

> 代码锚点：`unitree_rl_lab/.../tasks/locomotion/robots/g1/29dof/velocity_env_cfg.py`
> 任务：`Unitree-G1-29dof-Velocity`

## 这是什么

课程的第一种控制范式 **Command → Motion**：网络自己学会保持平衡并达成速度指令，没有"标准动作"可抄（区别于 Motion Tracking 的 Reference Motion → Control）。

## 三层软件栈

```
RSL-RL (PPO)   ── 更新 policy 权重、存 checkpoint、写 TensorBoard
Isaac Lab      ── 把仿真包成 gym env；管 obs/reward/termination/DR（你写的 env cfg 在这层）
Isaac Sim      ── PhysX 物理积分（只需物理层，不须 RTX 渲染；本机 RTX 渲染崩，headless 物理正常）
```

## 一次决策的控制闭环

```
v_cmd=(vx,vy,yaw) ──► Policy(obs) ──► action∈[-1,1]^29（关节目标角偏移，叠默认姿态）
   └──► 低层 PD: torque=Kp·(q_target-q)+Kd·(dq_target-dq) ──► PhysX ──► 新状态 + reward
```
Policy 输出宽松目标，PD 把目标稳成力矩 — 系统更稳、更易训。

## 频率链（Sim2Sim 成败关键，训练/部署必须一致）

| 频率 | 值 | 来源 |
|---|---|---|
| 仿真 | 200 Hz | `sim.dt=0.005` |
| Policy 决策 | 50 Hz | `decimation=4` |
| PD | 200 Hz | 每仿真步 |

## env 的 8 个配置块（按一段 episode 的用途）

- `RobotSceneCfg`：场景/地形/机器人/传感器/光照（已去 Nucleus 依赖，纯物理可离线跑）
- `ObservationsCfg`：Policy/Critic 各看什么（本体感知，历史 5 帧；actor 加噪，critic 用特权信息）
- `ActionsCfg`：29 关节目标角，`scale=0.25`（≈±14°），`use_default_offset=True`
- `CommandsCfg`：`UniformLevelVelocityCommandCfg`，速度指令按课程递增加难
- `RewardsCfg`：5 类（详见 02）
- `EventCfg`：随机化与重置（含 Domain Randomization）
- `TerminationsCfg`：超时(20s)/摔倒(height<0.2)/翻倒(orient>0.8)
- `CurriculumCfg`：地形 + 速度指令难度递进

详见 [[02_locomotion_code_and_results]]。

## 评测（Quantitative Eval）

训练完的 policy 需要独立量化评测——官方 `play.py` 的推理循环是无限循环、不打印任何指标，看不到模型表现。

- **评测脚本**：`tasks/locomotion/eval.py`（固定跑 N 步、每 M 步打印 `alive / cmd_xy / act_xy / err_xy / err_yaw`）+ 固化启动环境的 `tasks/locomotion/run_eval.sh`。
- **评测栈 = 训练栈**（关键）：Isaac Lab 0.47.2（2.3）/ Isaac Sim 5.1 内核 / host venv + `unitree_rl_lab@4960b84`。**评测必须和训练同版本**，否则 obs 维度/物理对不上，数字失真。本机 RTX 5060 Ti 只崩 RTX 渲染层，所以用 `headless.nortx.kit` 跑纯 GPU 物理即可，无需 Docker。
- **结果（model_9800，2000 步）**：16/16 env 稳定存活，水平速度误差 `err_xy≈0.06–0.11`、偏航误差 `err_yaw≈0.04–0.09` 且**不随步数累积恶化**——站立稳、指令追得上、yaw 无异常。

![eval errors](eval_model9800_err.png)

详见 [[03_evaluation]]（完整数据表、图表、复现命令）。
