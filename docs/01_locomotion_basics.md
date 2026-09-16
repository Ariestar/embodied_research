# Locomotion 基础知识体系（以 G1 速度控制为例）

> 配套代码：`unitree_rl_lab/source/unitree_rl_lab/unitree_rl_lab/tasks/locomotion/robots/g1/29dof/velocity_env_cfg.py`
> 任务名：`Unitree-G1-29dof-Velocity`（G1 29 自由度，速度控制）
> 这是路线 5.2「基础必跑」的第一项。本文件只讲**地基概念**，对应上面那份 env cfg 的每一块。

---

## 0. 一句话定位

**Locomotion = 用 PPO 在一个带 Domain Randomization 的仿真里，训练一个「看指令 + 本体感知 → 出关节目标」的 Policy；低层 PD 把目标变成力矩，让 G1 走稳并跟住速度指令。**

它是路线说的第一种范式：**Command → Motion**（指令→运动）。
和 GMR（Motion Tracking，Reference Motion → Control）本质不同：locomotion 是**自己学会保持平衡并达成指令**，不是抄人的动作。

---

## 1. 控制闭环（先建立这张图）

```
你下指令 v_cmd = (vx, vy, yaw_rate)
        │
        ▼
   Policy（神经网络, Actor）
   obs ──► action  (每个关节的「目标角度」)
        │                 ↑ action 不是力矩！
        ▼
   低层 PD 控制器（每个关节一个）
   torque = Kp*(q_target - q) + Kd*(dq_target - dq)
        │
        ▼
   电机力矩 ──► 机器人（Isaac Lab / MuJoCo 物理仿真）
        │
        ▼
   仿真反馈：新 obs + reward
        │
        ▼
   PPO 用 reward 更新 Policy（让累计 reward 变大）
```

**关键角色关系**：
- **Policy（Actor）**：学「状态→动作」，是我们要训出来的东西。
- **低层 PD 控制器**：固定的、不学的闭环，把「目标角度」稳成「力矩」。Policy 只需要输出宽松的目标，PD 负责精确跟踪 → 系统更稳、更易训。
- **仿真环境**：提供 obs、执行 action、算 reward、判定 episode 结束。
- **PPO / RSL-RL**：强化学习算法，负责更新 Policy 参数。

---

## 2. Observation（Policy 看到了什么）

代码位置：`ObservationsCfg`（env cfg 第 190–236 行）。

Policy 观测（第 195–204 行）：
| 观测项 | 含义 | 代码 |
|---|---|---|
| `base_ang_vel` | 身体角速度 | `mdp.base_ang_vel`，scale=0.2，加噪声 |
| `projected_gravity` | 重力在身体坐标系的投影（判断「歪没歪」） | `mdp.projected_gravity` |
| `velocity_commands` | 当前速度指令（PD 之外，Policy 也要知道目标） | `mdp.generated_commands` |
| `joint_pos_rel` | 各关节角相对默认姿态的偏差 | `mdp.joint_pos_rel` |
| `joint_vel_rel` | 各关节角速度 | `mdp.joint_vel_rel` |
| `last_action` | 上一帧动作（提供时序信息） | `mdp.last_action` |

**三个要理解的点**：
1. **全部是「本体感知」（proprioception）**：没有相机/激光，只有机器人自己身上的传感器（IMU、关节编码器）。视觉 locomotion 是另一回事。
2. **`history_length = 5`（第 208 行）**：每个观测项保留最近 5 帧拼起来 → Policy 能看到「趋势」，不只瞬时值。
3. **噪声（`Unoise`）**：训练时给观测加均匀噪声 → 这是 Domain Randomization 的一种，让 Policy 抗噪声、利于 Sim2Real。
4. **Actor vs Critic 观测不同**：`PolicyCfg` 是 Policy 用的；`CriticCfg`（第 216 行）多给了 `base_lin_vel` 等——Critic 评估价值时可用「特权信息」，训练时常见（ASymmetric actor-critic）。

---

## 3. Action（Policy 输出什么）

代码位置：`ActionsCfg`（env cfg 第 181–187 行）：

```python
JointPositionAction = mdp.JointPositionActionCfg(
    asset_name="robot", joint_names=[".*"], scale=0.25, use_default_offset=True
)
```

**核心结论**：Action = **关节目标角度（position target）**，不是力矩。
- `joint_names=[".*"]`：所有 29 个关节都受 Policy 控制。
- `scale=0.25`：Policy 输出 ∈ [-1,1]，实际目标偏移 = action × 0.25 rad（≈±14°），围绕默认姿态。
- `use_default_offset=True`：动作叠加在默认站立姿态上。

> 为什么是「目标角度」而非「力矩」？因为 PD 在低层把它稳成力矩（见第 1 节）。让 Policy 输出宽松目标，PD 负责精确跟踪，系统更稳、更易训。

---

## 4. Control Frequency（控制频率——Sim2Sim 最易错之处）

代码位置：`RobotEnvCfg.__post_init__`（env cfg 第 375–389 行）：

```python
self.decimation = 4          # 每 4 个仿真步，Policy 决策一次
self.sim.dt = 0.005          # 仿真步长 = 5ms → 仿真频率 200Hz
self.sim.render_interval = self.decimation
```

频率链（务必分清三层）：
| 频率 | 值 | 含义 |
|---|---|---|
| **仿真频率** | 1/0.005 = **200 Hz** | 物理积分步长 |
| **Policy 决策频率** | 200/decimation = 200/4 = **50 Hz** | 每 4 仿真步 Policy 输出一次 action |
| **PD 控制频率** | 通常 = 仿真频率 = 200 Hz（每步都跑 PD） | 力矩实时闭环 |

> **Sim2Sim / Sim2Real 成败关键**：Isaac Lab 训出的 Policy 部署到 MuJoCo / 真机时，**obs 维度、action 含义（目标角度 + scale）、PD 的 Kp/Kd、决策频率（decimation）必须完全一致**，否则动作全错。路线 5.3 明确要求对齐这四项。

---

## 5. Reward（PPO 优化的目标）

代码位置：`RewardsCfg`（env cfg 第 239–339 行）。分几类：

**① 任务奖励（跟指令）**
- `track_lin_vel_xy`（weight=1.0）：水平速度跟指令误差小 → 奖。
- `track_ang_vel_z`（weight=0.5）：转向角速度跟指令 → 奖。
- 这是 locomotion 的灵魂：**Command Tracking**。

**② 存活 / 稳定惩罚**
- `alive`（+0.15）：活着就奖。
- `base_linear_velocity`（z 方向, -2.0）：不让上下跳。
- `base_height`（target=0.78m, -10）：保持站立身高。
- `flat_orientation_l2`（-5.0）：身体别翻。

**③ 动作 / 能量惩罚（让动作平滑、省电）**
- `action_rate`（-0.05）：相邻 action 变化别太大（平滑）。
- `joint_vel` / `joint_acc` / `energy`：惩罚高速、高加速度、高能耗。
- `dof_pos_limits`：别顶到关节限位。

**④ 步态奖励（feet 相关）**
- `feet_gait` / `feet_slide`（-0.2，脚滑惩罚）/ `feet_clearance`：鼓励「抬脚-落地」自然步态，脚着地时不滑。

**⑤ 关节偏差惩罚（人形特有）**
- `joint_deviation_arms` / `waists` / `legs`：手/腰/腿别乱动（保持默认姿态附近）。

**理解 reward 设计哲学**：正奖给「达成指令 + 稳定」，负惩罚给「抖动/耗能/摔倒/怪异姿态」。Policy 最终在「跟指令」和「别乱动」之间找平衡。

---

## 6. Domain Randomization（Sim2Real 的关键）

代码位置：`EventCfg`（env cfg 第 87–156 行），两类：
- **startup（每 episode 开始随机一次）**：
  - `physics_material`：摩擦系数随机 (0.3, 1.0)（第 92–102 行）。
  - `add_base_mass`：躯干质量随机加 (-1kg, +3kg)（第 104–112 行）→ 模拟负载/重量不确定性。
- **interval（周期性）**：
  - `push_robot`：每 5s 随机推一下机器人（第 151–156 行）→ 学抗扰动。
- 观测噪声（第 2 节 `Unoise`）也算一种。

**为什么重要**：真实机器人永远和仿真有出入（摩擦、质量、延迟、传感器噪声）。训练时把这些随机化，Policy 才能「以不变应万变」，部署到真机不崩。这是 locomotion 能从仿真迁移到真机的核心技巧。

---

## 7. Termination（episode 何时结束）

代码位置：`TerminationsCfg`（env cfg 第 342–348 行）：
- `time_out`：达到 `episode_length_s = 20.0`（第 379 行）正常结束。
- `base_height` < 0.2m：摔了 → 结束。
- `bad_orientation` > 0.8 rad：翻了 → 结束。

---

## 8. Curriculum（课程学习，可选但常用）

代码位置：`CurriculumCfg`（env cfg 第 351–356 行）：
- `terrain_levels`：地形难度从易到难（平地→坡→障碍）。
- `lin_vel_cmd_levels`：速度指令难度递增。

让 Policy 先学走平地，再逐步加难，比一上来就难训得快、稳。

---

## 9. 本机运行注意（RTX 5060 Ti 限制）

- Isaac Sim 的 **RTX 视口在本机崩溃**（librtx.scenedb SIGSEGV，Blackwell 不支持）。
- 训练必须 **headless**，用「删 RTX 插件」的镜像（`isaac-sim:5.1.0-nortxrm2`）。
- 「看」机器人走 → 走 **MuJoCo / GMR**，不走 Isaac RTX 视口。
- 定量评测可在 MuJoCo（Sim2Sim）里做，避开渲染限制。

---

## 下一步阅读顺序建议

1. 先读这份笔记对应代码（上面每节都给了行号）。
2. 再读 `mdp.py`（`unitree_rl_lab/tasks/locomotion/mdp.py`）看每个 `mdp.xxx` 函数具体怎么算（如 `track_lin_vel_xy_yaw_frame_exp`）。
3. 然后跑一次 `train.py --task Unitree-G1-29dof-Velocity --headless`，看 reward 曲线。
4. 最后 Sim2Sim 部署到 MuJoCo，严格对齐第 4 节的四个量。
