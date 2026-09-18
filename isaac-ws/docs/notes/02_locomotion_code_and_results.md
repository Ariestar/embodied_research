# G1 Locomotion：代码实现、训练数据判读与本次根因

> 配套：[[01_locomotion_pipeline]]
> 本文讲两件事：代码里 reward/指令怎么实现；以及**怎么看 train 的输出、怎么判断在不在学**。

---

## 1. 代码：mdp 包与核心函数

unitree 的 `tasks/locomotion/mdp/` 很薄，真正逻辑在 Isaac Lab 的 `isaaclab_tasks`。

- `commands/velocity_command.py`：`UniformLevelVelocityCommandCfg` 在 Isaac Lab 的 `UniformVelocityCommandCfg` 上只加 `limit_ranges`。`ranges` 是当前采样范围（窄），`limit_ranges` 是课程上限（宽）。每 `resampling_time_range=(10,10)s` 重采样 (vx,vy,yaw)；`rel_standing_envs=0.02` 给 2% 零指令环境学站立。课程 `lin_vel_cmd_levels` 只在 `track_lin_vel_xy` reward > 阈值时才放宽范围（自增难度，不会一上来就拉满）。
- `rewards.py`：自定义奖励函数，签名统一 `(env, asset_cfg, **params) -> [num_envs]` 标量，再乘 `RewTerm.weight`。关键几个：
  - `energy`：`Σ|qvel|·|applied_torque|`（关节功率），weight −2e-5
  - `foot_clearance_reward`：`exp(−Σ(foot_z−target)²/std)`，仅摆动脚（有水平速度）给奖，target=0.1m
  - `feet_gait`：按 `global_phase=(episode_length_buf·step_dt)%period/period`，两足 offset=[0,0.5]（交替），threshold=0.55 区分 stance/swing，实际接触与期望一致才给奖 → 自然步态
- `observations.py`：仅 `gait_phase`（默认未启用；Policy 靠 5 帧历史自己推断周期）
- 唯一兼容 shim：`rewards.py` 第 6-9 行 `quat_apply_inverse` 的 try/except fallback（Isaac Lab 2.3 改名），必要且单一，保留。

---

## 2. Reward 设计：5 类

| 类 | 项 | weight | 作用 |
|---|---|---|---|
| 任务 | `track_lin_vel_xy` | 1.0 | 水平速度跟指令（Command Tracking 灵魂） |
| 任务 | `track_ang_vel_z` | 0.5 | 转向跟指令 |
| 稳定 | `alive` | +0.15 | 活着 |
| 稳定 | `base_height`(0.78m)/`flat_orientation_l2`/`base_linear_velocity`(z) | −10/−5/−2 | 防摔倒/翻/跳 |
| 动作 | `action_rate`/`joint_vel`/`energy` | 负 | 平滑、省电 |
| 步态 | `gait`/`feet_slide`(−0.2)/`foot_clearance` | 正 | 自然抬脚、防脚滑 |
| 关节偏差 | `joint_deviation_arms/waists/legs` | 负 | 手腰腿别乱动（人形特有） |

设计哲学：正奖给"达成指令+稳定"，负惩罚给"抖动/耗能/摔倒/怪姿"，Policy 在二者间找平衡。

---

## 3. 怎么看 train 的结果数据

### 数据从哪来
RSL-RL 把标量写进 `logs/rsl_rl/<task>/<timestamp>/events.out.tfevents.*`（TensorBoard 格式）。**注意：TensorBoard 的 x 轴是 iter 序号（0,1,2,...），不是 timesteps**——之前误把单点当成趋势，是读错了轴。正确读取：

```python
from tensorboard.backend.event_processing import event_accumulator as EA
ea = EA.EventAccumulator("events.out.tfevents.xxx"); ea.Reload()
series = [(x.step, x.value) for x in ea.Scalars("Episode_Termination/time_out")]
```
`x.step` 是 iter，`x.value` 是该 iter 的均值。**必须看整条时间序列，不能看单点。**

### 四个要盯的量

| 量 | 含义 | 上升=好 | 何时看 |
|---|---|---|---|
| `Episode_Reward/track_lin_vel_xy` | 水平速度跟指令 | ✅ | 全程 |
| `Episode_Termination/time_out` | 活满 20s 的 episode 比例 | ✅ **站稳里程碑** | 早期为 0，爬升=会站 |
| `Episode_Termination/bad_orientation` | 因翻倒终止比例 | ❌ 应下降 | 中期 |
| `Metrics/base_velocity/error_vel_xy` | 实际与指令速度误差 | ❌ 应下降 | 全程 |

---

## 4. 本次真实数据与正确理解（关键教训）

第一次训练（后台 `b89qc7rkd`，~11M steps / 65 iter / 5min）的真实曲线：

```
Episode_Termination/bad_orientation : 0 → 1.0（第4 iter 起恒为 1.0）
Episode_Termination/time_out         : 0.012 → 0（之后恒为 0）
Episode_Reward/track_lin_vel_xy      : 0.008 → 0.02 → 衰减到 0.0036
Metrics/base_velocity/error_vel_xy   : 0.007 → 0.05 → 卡在 0.0086 不降
```

**正确理解**：这不是"在学"，是**训练在变差**：
- 100% episode 翻倒、从不活满 20s → 机器人根本站不起来
- track reward 短暂冲高后持续衰减、速度误差卡死 → policy 退化成躺平/乱蹬
- 5min/65iter 对人形从零训练只是 warm-up 的零头（官方 50k iter），但这组数据本身已表明**方向错了**，不是单纯时间不够

### 易误判点
- `bad_orientation` 恒为 1.0 看似吓人，但在**早期**是正常的（初始随机策略一上来就翻，采到的 batch 全是翻倒）。**真正的判断依据是 `time_out` 是否从 0 爬升**——它恒为 0 才说明彻底没站住。
- 不要被 `track_lin_vel_xy` 的瞬时高值骗了：exp kernel 下只要误差< std(0.5) 就近 1.0，得看**趋势**。

---

## 5. 根因与修复

**根因**：`velocity_env_cfg.py` 的 `PolicyCfg` 被误删了 `base_lin_vel` 观测项（HEAD 官方版本第 217 行有，当前改动里掉了，但 CriticCfg 里还留着）。**Policy 看不到自己的水平速度，却要跟踪水平速度指令** → 人形靠积分推断速度极难学 → 站不起来、reward 退化。

**修复**：恢复 `PolicyCfg.base_lin_vel`（带噪声，与官方一致）：
```python
base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1))
```
这是唯一改动，对齐 HEAD 官方与 Isaac Lab 标准 velocity env。其余 4 处 modified（去 Nucleus 依赖、URDF 替代 USD、RSL-RL 3.x obs_groups）保留。

> 验证方式：先做 env smoke check（初始零动作跑 4s，确认 obs 维度正确、不崩），再后台重训，盯 `time_out` 是否从 0 爬升。
