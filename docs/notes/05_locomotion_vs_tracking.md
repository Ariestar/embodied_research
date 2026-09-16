# Locomotion(速度控制) vs Motion Tracking(Mimic)：workflow、术语与参数地图

> 配套：[[01_locomotion_pipeline]] [[03_evaluation]] · GUIDE.md §3 §5 §6
> 目的：把这两个任务放在**同一套骨架**下对照，并明确哪些参数可以动、动了会连锁什么。
> 所有路径以 `unitree_rl_lab@4960b84`（含本机 4 处改动）为准。

---

## 1. 先弄清两个基础件

### 1.1 seed（随机种子）——干什么用的

**它固定的是"环境初始化时那些随机化的抽样结果"，不是训练结果。**

两种任务里被随机化的东西（`EventCfg`）：

| 事件 | 模式 | velocity | mimic |
|---|---|---|---|
| 摩擦系数 | startup | static/dynamic 0.3–1.0，restitution 0 | 0.3–1.6 / 0.3–1.2，restitution 0–0.5 |
| 躯干质量 | startup | `torso_link` 加 −1.0…+3.0 kg | — |
| 躯干质心 | startup | — | `torso_link` com x±0.025 y±0.05 z±0.05 |
| 关节零位 | startup | — | 全部关节 ±0.01 rad |
| 初始位姿/速度 | reset | x/y±0.5，yaw±π | 跟随参考动作 + pose_range / velocity_range |
| 外力推 | interval | 每 5 s，x/y ±0.5 m/s | 每 1–3 s，6 自由度（见 §4） |

实现：`env_cfg.seed = 42` → `ManagerBasedEnv.seed(42)` → `isaacsim.core.utils.torch.maths.set_seed()`：

```python
random.seed(seed); np.random.seed(seed)
torch.manual_seed(seed); torch.cuda.manual_seed(_all)(seed)
os.environ["PYTHONHASHSEED"] = str(seed)
wp.rand_init(seed)          # Warp
```

**注意 `seed == -1` 时它取 `np.random.randint(0, 10000)`——即"看起来设了、其实每次都不同"。而 `cfg.seed is None` 时连 `seed()` 都不调用**，日志会打印 `Seed not set for the environment`。这就是评测数字会漂的原因（实测同一 checkpoint 的 `error_anchor_pos` 在 0.39–0.51 之间跳）。修法见 `tasks/tracking/eval.py` 的 `--seed`。

两条使用规则：
- **训练**：同一份配置比效果时，seed 必须一致，否则差异里混着"初始化运气"。
- **评测**：必须固定，否则你分不清"权重改动了有没有用"和"这次抽签抽得好"。
- seed 只管**随机化抽样**。它不会让"不同 seed 训出来的策略"变得一样——那是初始权重和采样轨迹的差异，属于正常方差。

### 1.2 checkpoint ——干什么用的

`model_<iter>.pt` 是一个 `torch.save` 的字典（`rsl_rl/runners/on_policy_runner.py:289`）：

| 键 | 内容 | 用途 |
|---|---|---|
| `model_state_dict` | actor(154→512→256→128→29) + critic(286→…) + `std`(29)，17 个张量 / 558,651 参数 | **推理**（评测只取这部分）；**续训** |
| `optimizer_state_dict` | Adam 的 exp_avg / exp_avg_sq（17 条） | **续训**——没有它就不是真续训 |
| `iter` | 2999 | 记录进度 |

6.7 MB ≈ 权重 2.2 MB + 两份动量 4.5 MB。

**编号为什么是 2999 不是 3000**：`for it in range(start_iter, tot_iter)` 是 **0 起算**（`on_policy_runner.py:97`）→ 最后一个是 `total-1`。存盘触发两处：`it % save_interval == 0`（:159）和收尾那次（:175）。所以 `--max_iterations 50` 得到 `model_49.pt`，30000 得到 `model_29999.pt`。

**两种用法别混**：
- `runner.load(ckpt)` = 连优化器一起恢复 → **续训**（用 `--resume`）
- 只取 `model_state_dict` → **推理**（评测脚本走的是这条）

---

## 2. 同一套骨架

两个任务都是 Isaac Lab 的 `ManagerBasedRLEnv`，只是配置不同：

```
gym.make("Unitree-G1-29dof-…")
├── Scene              机器人 articulation + 接触传感器(+ velocity 的 height scanner)+ 地面
├── ObservationManager 按 group 组装观测 → policy / critic
├── ActionManager      网络输出(29 维)→ 关节目标位置
├── CommandManager     产生"参考信号"：速度指令 / 动作轨迹
├── RewardManager      加权求和 → 标量 reward
├── TerminationManager 判定 episode 结束
├── EventManager       startup / reset / interval 随机化
└── CurriculumManager  逐步加难度（**只有 velocity 有**）

每个 env step:
  obs ──► policy ──► action ──► [decimation=4 次物理子步 @ dt=0.005] ──► reward / done
                                 └─ 控制频率 = 1/(4×0.005) = 50 Hz

训练循环（rsl_rl PPO，on_policy_runner.py:97）:
  for it in range(max_iterations):
      rollout: num_steps_per_env(24) 步 × num_envs 并行采样
      GAE 估优势 → 5 个 epoch × 4 个 minibatch 更新 actor/critic
      it % 500 == 0 → 存 checkpoint；每 it 写 tfevents
```

---

### 2.1 逐步拆开 `obs → policy → action → [物理子步] → reward/done`

**`obs`（观测）** —— 策略这一步"看到"的东西。
不是世界真值，而是 `ObservationManager` 按 group 组装出的向量：默认从仿真真实状态读（`robot.data.*`），可选加噪声、可选缩放、可选堆历史帧。
- velocity `policy`：**495 = 99×5**。99 = base_lin_vel(3)+base_ang_vel(3)+projected_gravity(3)+velocity_commands(3)+joint_pos_rel(29)+joint_vel_rel(29)+last_action(29)，再堆 5 帧。
- mimic `policy`：**154**（不堆历史）。
- 描述任何 obs 项都要写清四件事：**单位、坐标系、是否归一化、是否加噪声**。例：`base_ang_vel` 在机身系；`projected_gravity` 是重力方向投到机身系；velocity 的 `joint_vel_rel` 乘了 0.05 且噪声 ±1.5；policy 组加噪声、critic 组不加（这是"特权 critic"的一种最简形式）。

**`policy`（策略）** —— 神经网络 π(a|o)，就是 checkpoint 里的 `actor`。
`154 → 512 → 256 → 128 → 29`。它输出的不是动作，而是**动作分布的均值** `mean`，外加一个可学习的 `std`：
- 训练：`a ~ N(mean, std²)` ← 这就是"探索"
- 推理：直接取 `mean`（确定性）→ 所以 `std` 不影响推理结果
- `std` 随训练下降（mimic 末帧 0.998 → 0.323）：从"乱试"收敛到"有主见"

**`action`（动作）** —— 29 维向量，**不是关节角，是残差**。
`JointPositionActionCfg(scale=…, use_default_offset=True)`：

```
目标关节角 = default_joint_pos + scale × action
```

- velocity：`scale = 0.25`（全关节统一）
- mimic：`scale = 0.25 × effort_limit/stiffness`（**逐关节**，用执行能力标定"一步能走多远"）

要残差而不要绝对角度：动作空间更小更好学，且 `scale` 直接限死单步位移上限。

**`[decimation=4 次物理子步 @ dt=0.005]`** —— 频率分层。
`ManagerBasedRLEnv.step()`（`envs/manager_based_rl_env.py:154`）的循环体：

```python
for _ in range(self.cfg.decimation):        # 4 次
    self.action_manager.apply_action()      # 同一个目标关节角写进 articulation
    self.scene.write_data_to_sim()
    self.sim.step(render=False)             # 一次物理步, dt = 0.005 s
    self.scene.update(dt=self.physics_dt)
```

→ 物理 **200 Hz**（0.005 s），策略 **50 Hz**（4 × 0.005 = 0.02 s）。这 4 个子步里**动作保持不变**，由底层 PD 控制器去追该目标角。这正是"网络决定学什么，控制器决定怎么安全执行"。
梯度意义上的"一步" = 0.02 s。

**由它推出 episode 步数上限**（`envs/manager_based_rl_env.py:102`）：

```python
@property
def max_episode_length(self) -> int:
    return math.ceil(self.max_episode_length_s / self.step_dt)
```

| | velocity | mimic(track) | mimic(play) |
|---|---|---|---|
| `episode_length_s` | 20.0 s | 30.0 s | 1e9（≈无限） |
| `max_episode_length` | **1000** 步 | **1500** 步 | — |
| 对应物理步 | 4000 | 6000 | — |

`time_out` 就是拿它判的（`envs/mdp/terminations.py:32`）：`episode_length_buf >= max_episode_length`。

**注意上限 1500 不等于参考动作长度。** Dance-102 的 npz 是 1457 帧 @ 50 Hz = 29.14 s，比 30 s 短。所以 episode 撑过第 1457 步时，`MotionCommand._update_command` 会重采样并把机器人状态写到新 phase：

```python
self.time_steps += 1
env_ids = torch.where(self.time_steps >= self.motion.time_step_total)[0]
self._resample_command(env_ids)   # 自适应采样挑新起点 + write_root_state_to_sim
```

即**一个 episode 内最多含一次参考动作的不连续**（机器人被瞬移到新 phase 的初始姿态）。这也是为什么 `mean_episode_length` 不可能无痛地超过 1457。

**`reward`（奖励）** —— 每个 policy step 算一次的标量。
`RewardManager.compute(dt=step_dt)`（`managers/reward_manager.py:149`）：

```python
value = term_cfg.func(env, **params) * term_cfg.weight * dt
reward_buf += value                            # 这才是交给 agent 的
episode_sums[name] += value
_step_reward[:, term_idx] = value / dt         # 存的是"每秒"值
```

两个要点：
- **每项都乘了 `dt`**。所以那些看着奇怪的权重（`joint_acc = -2.5e-7`）是"按秒累加"的 L2 惩罚，不能按单步去理解。
- 这一个标量是 **RL 唯一的学习信号**。19 / 11 项怎么加权，就是任务定义本身。

**`done`（终止）** —— 两种语义**必须分开**：

| | 含义 | velocity | mimic |
|---|---|---|---|
| `time_out`（truncated） | 到 `episode_length_s` 被**截断，不是失败** | 20 s | 30 s |
| 真终止（terminated） | 真的失败 | 高度 < 0.2 / 姿态 > 0.8 | 锚点 z > 0.25 / 锚点姿态 / 末端 z > 0.25 |

为什么要分开：截断把后续回报用"时间墙"切掉了。若不处理，价值函数会学出"30 秒后一切归零"，策略于是学会**在时限前自毁以躲惩罚**。rsl_rl 的补救是给截断补 bootstrap（`algorithms/ppo.py:161`）：

```python
if "time_outs" in extras:
    rewards += gamma * values * time_outs    # 用 V(s_末) 顶替被切掉的未来
```

`dones = terminated | truncated` 只用于"要不要 reset"（wrapper 里合成）；`time_outs` 单独传给算法做 bootstrap。

**顺带一个数感**：`gamma = 0.99`、50 Hz → 折扣视野 ≈ `1/(1−γ) = 100` 步 = **2 秒**。策略直接"看得见"的只有未来 2 秒，更远处靠 critic 的 `V(s)` 自举往回传。这是 30 秒长动作跟踪的固有难点之一。

---

## 3. 逐项对照

| | **Velocity** | **Mimic Dance-102** |
|---|---|---|
| task id | `Unitree-G1-29dof-Velocity` | `Unitree-G1-29dof-Mimic-Dance-102` |
| 配置文件 | `tasks/locomotion/robots/g1/29dof/velocity_env_cfg.py` | `tasks/mimic/robots/g1_29dof/dance_102/tracking_env_cfg.py` |
| agent 配置 | `tasks/locomotion/agents/rsl_rl_ppo_cfg.py` | `tasks/mimic/agents/rsl_rl_ppo_cfg.py` |
| **参考信号** | `base_velocity`：恒定速度指令，每 10 s 换一次 | `motion`：整段动作轨迹（npz 1457 帧），**逐帧推进** |
| 参考从哪来 | 均匀采样，被 curriculum 逐步放宽 | GMR retargeting 产出 npz + **自适应 phase 采样** |
| **obs `policy`** | **495** = 99×5 帧 | **154** = 58+6+3+29+29+29，**1 帧** |
| obs `critic` | 495（同维度，只是不加噪声） | **286**（真·特权：body_pos/ori、base_lin_vel 等策略看不到） |
| 历史长度 | `history_length = 5` | 无（1 帧） |
| 观测噪声 | ±0.1 / ±0.2 / ±0.05 / ±0.01 / ±1.5 | ±0.05 / ±0.2 / ±0.01 / ±0.5 |
| **动作** | 29 关节位置增量，scale **0.25**（统一） | 29 关节位置增量，scale **`0.25 × effort_limit/stiffness`（逐关节）** |
| episode | 20 s = **1000** 步 | 30 s = **1500** 步 |
| **终止** | `time_out` / 高度<0.2 / 姿态>0.8 | `time_out` / 锚点 z>0.25 / 锚点姿态>0.8 / 末端 z>0.25 |
| 终止含义 | **摔倒类** | **跟踪误差类** |
| 奖励项数 | 19 | 11 |
| 任务项 | `track_lin_vel_xy`(1.0)、`track_ang_vel_z`(0.5)、`alive`(0.15) | 6 项跟踪：anchor pos/ori(各 0.5) + body pos/ori/lin_vel/ang_vel(各 1.0) |
| 正则项 | 质量/能耗/关节偏差/足滑/步态…共 16 项 | 5 项（action_rate −0.1、joint_limit −10 为主） |
| 课程 | 地形 + 速度范围（2 项） | 无；命令采样自适应（按失败 bin 加权） |
| 场景 | 地形生成器（当前只有 flat） | 纯平面 |

**一句话概括差别**：velocity 学的是"对一个**慢变指令**做稳态响应"（所以靠 5 帧历史补信息，critic 不需要特权）；mimic 学的是"**复现一条逐帧轨迹**"（所以信息来自 command 本身，critic 才需要特权观测来估价值）。

---

## 4. 数字怎么读（最容易踩的四个坑）

**坑 1：`Episode_Reward/<term>` 不是"每步值"。**
`reward_manager.py:119` 是 `episodic_sum_avg / self._env.max_episode_length_s`——**episode 累计值 ÷ 30 s**，单位是"每秒"。

**坑 2：`Train/mean_reward` 和上面那些项是不同窗口的量。**
`on_policy_runner.py:130` 把 `cur_reward_sum` 塞进 `rewbuffer`（最近 100 个**已结束** episode 的**原始累计回报**）。所以：

```
Train/mean_reward  ≈  Σ(Episode_Reward 各项) × max_episode_length_s
```

实测末帧：Σ = 2.8881 × 30 = 86.6，而 `mean_reward` = 79.1 —— 差在"最近 100 episode"和"本迭代完成的 episode"两个窗口不同，不是算错。

**坑 3：别用 `error_anchor_pos` 的绝对值判好坏。**
参考 body 位置是**以机器人自身 xy 为原点**重建的（`mimic/mdp/commands.py:_update_command` 里 `delta_pos_w = robot_anchor_pos_w_repeat`，只有 z 用参考值）。所以机器人整体在 xy 飘走，`motion_body_pos` 照样满分——`error_anchor_pos` 会随 episode 变长而单调上涨，这是设计使然。

**判断"哪里还差"用「占该项上限的百分比」**：exp 形式的跟踪奖励上限就是它的 weight。

| 奖励项 | 上限 | 末帧(iter 2999) | 占用率 |
|---|---|---|---|
| `motion_body_pos` | 1.0 | 0.9068 | **91%** |
| `motion_global_anchor_ori` | 0.5 | 0.4358 | **87%** |
| `motion_body_lin_vel` | 1.0 | 0.7839 | **78%** |
| `motion_body_ori` | 1.0 | 0.6613 | 66% |
| `motion_body_ang_vel` | 1.0 | 0.5442 | **54%** |
| `motion_global_anchor_pos` | 0.5 | 0.2019 | **40%** |

用法：**占用率高且还在涨 → 没训够；占用率低且躺平 → 目标函数没在要求它。** 这两者要区分开，否则会去调一个本来就不打算优化的项。

**坑 4：训练指标 ≠ 评测指标。**
训练里 `Metrics/motion/*` 是**带探索噪声的策略**采样的运行均值；评测是**确定性动作 + 固定种子**的 rollout。评测数字通常更好，两者不能直接比。

---

## 5. 参数地图：能调什么 × 该不该动

按"改动的层级"从外到内五层。越往下越动根本，越容易失去可比性。

### 5.1 命令行（不改任何文件）

| 类别 | 参数 |
|---|---|
| 任务与规模 | `--task`、`--num_envs`、`--max_iterations`、`--seed` |
| 断点续训 | `--resume`、`--load_run`、`--checkpoint` |
| 记录与命名 | `--experiment_name`、`--run_name`、`--logger {tensorboard,wandb,neptune}`、`--log_project_name` |
| 运行环境 | `--headless`、`--device`、`--experience`、`--enable_cameras`、`--livestream`、`--rendering_mode`、`--cpu`、`--kit_args`、`--verbose` |
| 录视频 | `--video`、`--video_length`、`--video_interval` —— **需能开相机；本机 5060 Ti 的 RTX 不通，用不了** |
| 多卡 | `--distributed` |

### 5.2 agent 超参（`tasks/<task>/agents/rsl_rl_ppo_cfg.py`）

只管"怎么学"，不改任务。

| 组 | 参数（括号内为当前值） |
|---|---|
| runner | `num_steps_per_env`(24)、`max_iterations`(30000)、`save_interval`(500)、`empirical_normalization`、`obs_groups` |
| policy | `init_noise_std`(1.0)、`actor_hidden_dims`([512,256,128])、`critic_hidden_dims`、`activation`(elu)、`noise_std_type`(scalar) |
| PPO | `num_learning_epochs`(5)、`num_mini_batches`(4)、`learning_rate`(1e-3)、`schedule`(adaptive)、`desired_kl`(0.01)、`gamma`(0.99)、`lam`(0.95)、`entropy_coef`(0.005)、`clip_param`(0.2)、`value_loss_coef`(1.0)、`use_clipped_value_loss`、`max_grad_norm`(1.0) |
| 钩子（现为 null） | `rnd_cfg`（随机网络蒸馏，加内在奖励）、`symmetry_cfg`（对称性增强） |

### 5.3 时序与规模（cfg 的 `__post_init__` 与 `RobotSceneCfg`）

| 参数 | 值 | 动了会连锁什么 |
|---|---|---|
| `decimation` | 4 | 改控制频率 → 奖励的时间尺度、动作平滑程度全变 |
| `sim.dt` | 0.005 | 同上，同时改物理精度 |
| `episode_length_s` | 30 / 20 | 改 `max_episode_length`，也改 `mean_reward` 的量级 |
| `scene.num_envs` | 4096 | 只影响吞吐与显存 |
| `env_spacing` | 2.5 | 场景排布 |
| `sim.physx.gpu_max_rigid_patch_count` | 10×2¹⁵ | 接触多的场景需要调 |

### 5.4 MDP 五件套（同一个 cfg 文件里分块，就是"任务定义"本身）

| 块 | 可调 |
|---|---|
| `ObservationsCfg` | 增删项、顺序、`noise`、`scale`、`clip`、`history_length`、`enable_corruption`、`concatenate_terms` |
| `ActionsCfg` | `scale`、`use_default_offset`、`joint_names` |
| `CommandsCfg` | **mimic**：`motion_file`、`anchor_body_name`、`body_names`、`pose_range`、`velocity_range`、`joint_position_range`、`adaptive_kernel_size/lambda/uniform_ratio/alpha`<br>**velocity**：`ranges`、`limit_ranges`、`resampling_time_range`、`rel_standing_envs`、`heading_command` |
| `RewardsCfg` | 每项 `weight` + `params`（`std` / `threshold` / `target_height` / `period` / `body_names` …） |
| `TerminationsCfg` | 每项 `threshold` |
| `EventCfg` | 随机化范围与模式；push 的 `interval_range_s`、`velocity_range` |
| `CurriculumCfg` | `terrain_levels`、`lin_vel_cmd_levels` —— **只有 velocity 有** |

### 5.5 资产与数据（改完必须重训，且与旧结果不可比）

| 参数 | 位置 |
|---|---|
| 参考动作 `motion_file` | mimic cfg；换/加 clip 前要先跑 `scripts/mimic/csv_to_npz.py` |
| 机器人 URDF/USD 来源 | `unitree.py` 的 `UNITREE_ROS_DIR` / `UNITREE_MODEL_DIR` |
| 执行器 `stiffness` / `damping` / `effort_limit` | `unitree.py` 的 articulation cfg |
| action scale 常量 | `UNITREE_G1_29DOF_MIMIC_ACTION_SCALE` = `0.25 × effort/stiffness`（逐关节） |

### 5.6 判断"该不该动"：先问三个问题

1. 它改的是"**学得多快**"，还是"**任务是什么**"？
2. 会不会改 **obs 维度**？→ 会的话旧 checkpoint 直接加载失败
3. 会不会改 **奖励尺度 / 时间尺度**？→ 会的话所有超参的平衡要重走

然后按风险落到下面三类。

---

### A 类：动了不影响可比性（安全）

| 参数 | 位置 | 说明 |
|---|---|---|
| `--num_envs` | CLI | 实测 2048 env 只占 **4.5 GB / 16 GB**，余量很大 |
| `--max_iterations` | CLI | 覆盖 cfg 默认值（mimic 30000 / velocity 在 agent cfg 里） |
| `--seed` | CLI | 见 §1.1 |
| `save_interval` | agent cfg | mimic 500 / velocity 100 |
| `num_steps_per_env` | agent cfg | 24。改它会改 rollout 批大小和 PPO 的方差 |

### B 类：改训练难度 / 随机化（影响收敛速度，旧 checkpoint 仍能加载）

| 参数 | velocity | mimic |
|---|---|---|
| push 频率与幅度 | 每 5 s，x/y ±0.5 m/s | **每 1–3 s，x/y/z ±0.5 m/s + roll/pitch ±0.52 rad + yaw ±0.78 rad** |
| 摩擦范围 | 0.3–1.0 | 0.3–1.6 / 0.3–1.2 |
| 质量 / 质心 | 躯干 −1…+3 kg | 躯干 com ±(0.025/0.05/0.05) |
| 观测噪声 | ±1.5（joint_vel scale 0.05 后）| ±0.5 |
| 命令范围 | `ranges` 与 `limit_ranges` + curriculum | — |

**mimic 的 push 是把 6 个自由度当"速度"一次性施加**，对 30 秒精确跟踪来说相当强。**先别动它**——它是不是拖慢收敛，要靠跑完 baseline 才知道；现在改就失去参照。

### C 类：改任务定义（**旧 checkpoint 作废 / 训练结果不可比**）

| 改动 | 后果 |
|---|---|
| policy obs 增删项 | 观测维度变（154→157）→ `model_state_dict` 的 actor 第一层形状不匹配，**旧 checkpoint 直接加载失败** |
| 奖励权重 / std | 改变奖励尺度 → PPO 的自适应学习率、entropy 平衡全部重新走一遍 |
| 终止阈值 | 改变 episode 长度分布 → `mean_reward`、`mean_episode_length` 的基线全变 |
| `motion_file` 换多 clip 数据集 | 任务本身变了，与单 clip 的结果不可比 |
| action scale | 改变动作空间有效范围 |

**做 C 类改动必须当"新实验"对待：一个变量、一个基线、固定 seed。**

---

## 6. 术语速查

| 术语 | 含义 |
|---|---|
| `sim.dt` | 物理子步长 = 0.005 s |
| `decimation` | 每个 policy step 走几次物理子步 = 4 |
| policy dt | `decimation × sim.dt` = 0.02 s → **50 Hz** |
| `episode_length_s` | episode 上限时长（velocity 20 s / mimic 30 s） |
| `num_envs` | 并行环境数，用于把样本吞吐拉起来 |
| `num_steps_per_env` | 每次迭代每个 env 采多少步（rollout 长度） |
| rollout batch | `num_envs × num_steps_per_env`，PPO 每次更新的数据量 |
| `time_out` | 到 `episode_length_s` 被截断，**不是失败** |
| 早停 | 因终止条件（摔倒 / 跟踪误差超限）结束 |
| curriculum | 逐步加难度（地形等级、命令范围），velocity 有、mimic 无 |
| 自适应采样 | mimic 的 `MotionCommand` 按"哪个 phase 失败多"加权抽起点（`sampling_*` 指标） |
| retargeting | 人体/其他机器人动作 → G1 关节轨迹（`gmr/` + `scripts/mimic/csv_to_npz.py`） |
| 非对称 actor-critic | critic 用特权观测（286）估价值、actor 只用可部署观测（154） |
| `std` | 策略的探索噪声标准差，随训练下降（0.998 → 0.323）；推理不用它 |
| `desired_kl` | 自适应学习率的目标 KL，用来在更新幅度过大时自动降 lr |

---

## 7. 两个任务各自"想调好"时该看哪些项

- **velocity**：`track_lin_vel_xy` / `track_ang_vel_z` 的占用率、`Episode_Termination/bad_orientation`（跌倒率）、`base_height` 与 `feet_clearance`（是否"能走但身体塌陷"）、`joint_deviation_*`（姿态是否猥琐）。
- **mimic**：6 项跟踪的占用率、`Episode_Termination/ee_body_pos`（末端是否稳住）、`Episode_Termination/time_out`（是否撑满整段）、`sampling_top1_bin`（自适应采样是否长期卡在某个 phase）。
