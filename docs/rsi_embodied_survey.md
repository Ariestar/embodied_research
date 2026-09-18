# 具身智能 RSI（Recursive Self-Improvement）调研

> 整理日期：2026-09-18　工作区：`~/Research`
> 范围：同事推荐的 5 篇 + 归类框架。所有信息取自论文/项目页原文，链接见 §6。

---

## 0. 先划清范围：这里的 "RSI" 指什么

在具身智能语境下，RSI 不是"模型改自己的代码"这种强意义自举，而是指：

> **机器人不依赖（或极少依赖）人类提供的新标注/新演示/新奖励函数，就能从自己产生的交互数据里持续变强。**

它要解决的是机器人学习最贵的三个环节，这三件事决定了所有方法的形态：

| 贵的环节 | 传统做法 | RSI 的做法 |
|---|---|---|
| **数据** | 人遥操作演示 | 机器人自己 rollout，自主收集 |
| **奖励** | 人工设计 reward / 人工标注 | 从演示或基础模型**推断**出奖励与成功判据 |
| **环境重置** | 每 episode 人工复位 | backward policy / 提议新任务 / 在想象里试 / 游戏自带 |

**贯穿 5 篇的共同前提**：必须有某种**自主的"进展/成功"判据**。这是替代 reward engineering 的关键，也是各篇差异最大的地方（见 §2）。

---

## 1. 逐篇摘要

### 1.1 Self-Improving Embodied Foundation Models
**Google DeepMind**（Seyed Kamyar Seyed Ghasemipour, Ayzaan Wahid, Jonathan Tompson, Pannag Sanketi, Igor Mordatch）
NeurIPS 2025 · [arXiv:2509.15155](https://arxiv.org/abs/2509.15155) · [项目页](https://self-improving-efms.github.io/)

**思路**：直接照搬 LLM 的后训练范式——先 SFT，再 RL。

- **Stage 1（SFT）**：两个目标一起训：(a) 目标条件行为克隆；(b) **"steps-to-go" 预测**（从当前观测预测还差多少步完成目标）。基础模型用 PaLI-3B，动作按 RT-2 方式 token 化。
- **Stage 2（Self-Improvement）**：用冻结的 Stage-1 checkpoint 当"评委"，把 steps-to-go 的**期望值差分**当奖励：

  ```
  d(o,g) = E[steps-to-go | o, g]
  r = d(o_t, g) − d(o_{t+1}, g)          # 离目标近了多少
  success = 1[ d(o,g) ≤ s ]              # 阈值化即成功检测器
  ```

  训练用 on-policy REINFORCE（γ=0.9，无数据复用），并配一个冻结的成功检测器来终结 episode。一个人类操作员可以同时看管整队机器人。

**最漂亮的一点（值得单独记）**：论文给出数学直觉——若把"每一步 −1，达成目标为 0"的奖励下的价值函数记为 V^μ（μ 是数据集策略），则

```
r = V^μ(o_{t+1}) − V^μ(o_t) = (1−γ)·V^μ(o_{t+1})  +  [γ·V^μ(o_{t+1}) − V^μ(o_t)]
                              └── core reward ──┘     └──── reward shaping ────┘
```

也就是说这个奖励**隐式地是带塑造的**：它奖励"走到数据集策略擅长的状态"，从而在追求更高效达成目标的同时，**隐式地把策略约束在 μ 的能力范围内**（与常见的 KL 正则机制不同）。

**结果**：
| 场景 | 结果 |
|---|---|
| 仿真 LanguageTable | 10% 数据 + 自提升 → 45%→**75%**；作为对照，把模仿数据加 8× 只到 45%→60% |
| 真机 LanguageTable | 62–63% → **87–88%**，只需额外 ~3% 的 episode；1 人管 3–4 个工位，每次实验约 20 小时 |
| 仿真 Aloha 双手插销 | 5K(模仿)+2.5K(自提升) 超过 10K 纯模仿，逼近 15K |
| 消融 | 奖励模型质量 PaLI > Uni-PaLI > 随机初始化 → **网络规模预训练是自提升生效的前提** |
| Real2Sim 迁移 | 目标域只加 3% episode，22% → **59%**（等价于 80% 目标域模仿数据） |
| BananaTable（**训练集里没有香蕉**） | 2 个工位自提升 ~8 小时，63% → **85%**，且学到"从中段或两端推、避免香蕉自转"的新策略 |

**局限（作者自陈）**：自提升推过头会导致成功率下降，需要更好的停止判据或自适应正则。

---

### 1.2 RISE: Self-Improving Robot Policy with Compositional World Model
Jiazhi Yang 等（上海 AI Lab / 清华 / 港大等）
**RSS 2026**（Session: World Models & Memory）· [arXiv:2602.11075](https://arxiv.org/abs/2602.11075) · [RSS 页面](https://roboticsconference.org/2026/program/papers/12/)

**问题**：VLA 在**接触密集/动态**操作上很脆——执行中微小偏差会累积成失败。而真机 on-policy RL 受限于安全风险、硬件成本和环境重置。

**思路**：**把学习环境整体搬到世界模型里**（RL via imagination）。

- **Compositional World Model** 由两部分组成，各自用最适合的架构与目标：
  1. **可控动力学模型** → 预测**多视角**未来观测
  2. **progress value model** → 评估"想象出来的结果"有多好
- 两者组合给出 informative 的 advantage；形成闭环：**生成想象 rollout → 估优势 → 在想象空间更新策略**，全程不需要物理交互。
- "Compositional" 的要点：**state 和 value 用不同架构分开建模**，而不是塞进一个大模型。

**结果**（三个真机任务，相对此前最优的**绝对提升**）：
| 任务 | 提升 |
|---|---|
| 动态砖块分拣 | **+35%** |
| 背包打包 | **+45%** |
| 纸箱封口 | **+35%** |

**为什么它在这批工作里特殊**：其他四篇都要真实（或仿真）交互，只有 RISE 主张**用世界模型消掉交互成本**——这直接对应我们"9 小时跑 30000 迭代"的仿真开销瓶颈。

---

### 1.3 SOAR: Autonomous Improvement of Instruction Following Skills via Foundation Models
UC Berkeley（Zhiyuan Zhou*, Pranav Atreya*, Abraham Lee, Homer Walke, Oier Mees, Sergey Levine）
CoRL 2024 · [arXiv:2407.20635](https://arxiv.org/abs/2407.20635) · [项目页](https://auto-improvement.github.io)

**思路**：把"指令跟随"**拆成语义部分和功能部分**，因为只有功能部分能用无标注自主数据自监督地改进。

四个组件：

1. **VLM 提议任务**：CogVLM 判断"当前场景下哪些任务可做"（把可行性判定转成 VQA 问答对），再用 **UCB 多臂老虎机**挑任务（目标是降低各任务成功率的估计不确定性 → 兼顾探索）。
2. **把语言条件控制转成目标图像条件控制**：语言指令 + 当前观测 → **SuSIE**（图像编辑扩散模型，Internet 规模预训练）生成**子目标图像** → 目标条件策略（GCBC）朝它走固定 20 步，然后重新生成下一个子目标（每条轨迹 5 个子目标）。扩散采样的随机性本身起到**目标导向的探索噪声**作用。
3. **VLM 判成功**：只保留成功轨迹用于改进。
4. **自监督改进**：GCBC + **hindsight goal relabeling**（把轨迹里实际到达的未来状态当作目标）。

**关键设计哲学**：VLM 提议/判成功**只需要看得准方向，不需要完美**——因为改进用的是 goal-conditioned 目标 + hindsight 重标注，**不依赖 VLM 给的语言标签和成功标签**。实测 VLM 成功检测准确率只有 78.87%（precision 0.63，recall 1.0），系统依然能大幅提升。这是和"直接学语言条件策略（LCBC）"最大的区别：LCBC 会被错误的成功标签带坏。

**结果**：5 台 WidowX、10 个场景、~120 机器人小时、自主采集 **30,582 条轨迹（33M transitions）**（已开源）。

| | 预训练基线 | +单场景自主数据 | +全部自主数据 |
|---|---|---|---|
| SOAR (GCBC+SuSIE) | 33% | 58% | **65%** |
| LCBC（语言条件 BC） | 0% | 32% | 28%（**反而变差**） |

对比 RoboFuME、DIAL 均为 0 —— 两者都依赖额外专家演示，无法从次优自主数据提升。

**可复用点**：SOAR-Data（含失败轨迹的 30.5K 自主轨迹）是少见的公开**次优自主数据**基准。

---

### 1.4 Self-Improving Robots: End-to-End Autonomous Visuomotor RL
Stanford（Archit Sharma, Ahmed M. Ahmed, Rehaan Ahmad, Chelsea Finn）
CoRL 2023 · [arXiv:2303.01488](https://arxiv.org/abs/2303.01488) · [项目页](https://architsharma97.github.io/self-improving-robots/)

**提出的方法叫 MEDAL++**。设定：只给**少量**专家演示（每任务 50 条正向 + 50 条反向），无奖励函数，非 episodic（不频繁重置）。

三个必需组件：

1. **学一个会撤销任务的 backward policy** —— 用来把环境"复位"，从而免掉人工重置。forward policy 跑固定步数后切换给 backward policy。
2. **用 VICE 从演示里推断奖励** —— 不需要人工设计 reward。取每条演示轨迹的**最后 K 帧**当目标状态集 G；训练分类器 C_f 区分"接近目标的状态"和"策略在线访问的状态"，奖励取 `log C_f(s) − log(1−C_f(s))`。因为在线状态不断被加进负样本，**这个奖励函数会自己持续变得更难被 exploit**。
3. **端到端从 RGB 学** —— 用 DrQ-v2 式的卷积编码器 + 随机裁剪/平移增强来正则化 Q 学习，**不需要显式的状态估计，也不需要为视觉编码器做任务相关的预训练**（这是相对前作 R3L 的关键简化）。

额外的效率改进：Q 值集成、BC 正则、对专家 transition 过采样、提高 update-to-data 比。

**结果**：
- 仿真（EARL 像素版）：比同期 SOTA 更省数据，最终性能高最多 **30%**
- 真机（Franka Panda，4 个任务，10–30 小时自主训练，~300k transition）：

| 任务 | BC（仅专家数据） | MEDAL++ |
|---|---|---|
| 抓方块（同分布） | 0.85 | **1.00** |
| 抓方块（**分布外**） | 0.08 | **0.82** |
| 挂布到钩上 | 0.26 | **0.62** |
| 用布盖碗 | 0.12 | **0.46** |
| 插销（软体） | 0.04 | **0.52** |

那个 0.08 → 0.82 的分布外提升很说明问题：**自主练习的价值有一部分来自"练到了演示数据覆盖不到的初始状态"**，而不只是"练得更熟"。

**局限**：真机采集速度受限（控制 10 Hz 但实际采集约 3.5 Hz，因为采集与训练串行）；仍需要**间歇性人工干预**（平均约每小时一次）来保证回放缓冲区里状态的多样性，否则策略会卡死在某个状态。

---

### 1.5 Voyager: An Open-Ended Embodied Agent with Large Language Models
NVIDIA / Caltech / UT Austin / Stanford / ASU（Guanzhi Wang 等）
2023 · [arXiv:2305.16291](https://arxiv.org/abs/2305.16291) · [项目页](https://voyager.minedojo.org/)

**它是这五篇里唯一的"符号层"自提升**：不改任何模型参数，只对代码和技能库做增改。

三个组件：

1. **Automatic curriculum**：GPT-4 基于"尽可能发现多样的东西"这个总目标，结合当前进度与状态提议下一个任务 —— 本质是**in-context 的新颖性搜索**。
2. **Skill library（不断增长的代码库）**：每个技能是一段可执行代码，按**描述文本的 embedding** 索引；遇到新任务时检索 top-5 相关技能；复杂技能由简单程序**组合**而成。→ 能力快速复利增长，且**缓解灾难性遗忘**。
3. **Iterative prompting**：把**环境反馈**（如"还差 2 块木板才能做木棍"）、**执行报错**（如"没有金合欢木斧这个物品"）、**自我验证**（让 GPT-4 当 critic 判断程序是否完成任务，失败则给出修改建议）回灌给模型，迭代改进程序。

**关键选择**：**用"代码"当动作空间**，而不是底层电机指令。因为程序天然表达**时序延展、可组合**的行为，这正是长时程任务需要的。

**结果**（对比 AutoGPT / ReAct / Reflexion）：
- 160 次 prompting 内发现 **63 个独特物品**，是基线的 **3.3×**
- 移动距离 **2.3×**
- 科技树解锁速度：木器 **15.3×**、石器 8.5×、铁器 6.4× 更快；**唯一**解锁到钻石级的
- **零样本泛化**：清空背包、换到一个全新世界，仍能用技能库解决新任务；而技能库甚至是"即插即用"的——接到 AutoGPT 上也能提升它的表现

---

## 2. 横向对比：按"自提升的信号从哪来"排

这是这批工作最本质的差异轴。

| 工作 | 自提升信号 | 被提升的对象 | 环境重置怎么解 | 要不要真实交互 |
|---|---|---|---|---|
| **Voyager** | 代码执行结果 + LLM 自评 | **技能库（代码）** | 游戏世界自带、无 episode 概念 | 要（游戏内） |
| **MEDAL++** | VICE 判别器从专家演示推断奖励 | 策略参数（端到端视觉） | **学一个 backward policy 撤销任务** | 要（真机 10–30 h） |
| **Self-Improving EFM** | 模型自预测的 **steps-to-go 差分** | 基础模型参数（online RL） | 1 人管多机 + 成功检测器自动终结 | 要（真机 ~20 h/次） |
| **SOAR** | VLM 提议任务 + VLM 判成功 + **hindsight 目标重标注** | 策略参数（GCBC） | **VLM 提议新任务**（失败也无需复位，场景变了就换个任务） | 要（5 台机 × ~120 h） |
| **RISE** | **世界模型想象出的 rollout + progress value** | 策略参数 | **不需要**（在想象里 reset） | **不要** |

另外两个正交的观察：

**① "被改进的东西"可以不是参数。** Voyager 改的是代码/技能库，EFM/MEDAL++/SOAR/RISE 改的是参数。Voyager 路线的优势是**可解释、可组合、无灾难性遗忘、能即插即用**；代价是能力上限受限于底层模块的原语。

**② 越依赖模型自己当评委，就越依赖预训练的规模。** EFM 的消融把这一点量化得很干净：奖励模型质量 PaLI > Uni-PaLI（单模态分别预训练）> Scratch（随机初始化），而且**数据越少差距越大**——20% 数据下用 PaLI 奖励模型的自提升，好于 80% 数据下用 Uni-PaLI 的。作者的原话是：多模态预训练对自提升有"immense value"。

**③ 一个反复出现的工程结论**：让"学习者"和"评委"分开。EFM 用**冻结**的 checkpoint 算奖励，改进的是另一个；SOAR 的 VLM 和 SuSIE **全程冻结**，只改 GCBC 策略。这样避免了"自己给自己打分，分数跟着一起漂"。

---

## 3. 对我们的工作区（G1 locomotion / motion tracking）能借鉴什么

先说清适配度：**我们目前的 tracking 任务不在 RSI 的问题域里**——它有 ground-truth 参考轨迹（每帧误差就是现成的奖励）、有精确的成功判据、仿真里重置免费。所以 §1 那些"推断奖励/自主重置"的核心机制对我们**没有直接收益**。

但有 4 个点是真实可迁移的：

1. **自适应采样 ≈ automatic curriculum**。我们的 `MotionCommand` 已经按"哪个 phase 失败多"加权采样（`sampling_*` 指标）。Voyager 的 automatic curriculum 和 SOAR 的 **UCB 任务选择**给了更原则化的做法：SOAR 用的是"最小化各任务成功率的估计不确定性"而非"只挑最难的"。**多 clip 训练时，任务采样策略值得按这个思路重写。**

2. **用一个"进展预测器"替掉粗糙的失败计数**。EFM 的 `steps-to-go` 我们**天然就有**——参考动作的剩余帧数是已知量。可以让模型额外预测"还剩多少帧能追上"，用预测误差当**更细粒度的困难度信号**，比现在的二值"这个 bin 失败过"更informative。

3. **世界模型降本（RISE 路线）**。我们的成本结构很集中：9 小时 / 30000 迭代，瓶颈在仿真（collection:learning ≈ 12:1）。RISE 的思路值得做个可行性评估——但注意**我们的状态空间是本体感知而非图像**，动力学预测可能比 RISE 的视觉场景容易得多。

4. **多 clip + 技能库（Voyager 路线）**。当前只有 1 个 29 秒片段。若要往"技能组合/长时程"走，Voyager 的**代码即动作空间 + 技能检索组合**是一种可选架构（对应到我们这里就是"动作原语库 + 组合"），比端到端长时程策略更容易解释和调试。

**不建议照搬的**：backward policy（仿真里没有重置成本）、VICE 类奖励推断（我们奖励已知）、VLM 提议任务（我们的任务由参考动作定义）。

---

## 4. 如果要在这条线上做工作，三个可能的切入点

按"投入 / 可验证性"排：

1. **把自适应采样升级成有原则的课程**（对标 SOAR 的 UCB / Voyager 的 curriculum）。多 clip 数据到位后即可验证：收敛速度、`sampling_entropy`、以及跨片段成功率。
2. **加一个"进展预测"辅助任务**（对标 EFM 的 steps-to-go）。在我们的设定里目标值已知，属于**低风险、可量化**的改动：预测误差 vs 实际跟踪误差的相关性可以直接测。
3. **评估世界模型降低仿真开销的可行性**（对标 RISE）。收益明确（当前 12:1 的仿真瓶颈），但需要先确认本体感知动力学能否被准确预测 —— 这是最需要先做小实验验证的一步。

---

## 5. 一句话总结每篇

- **Voyager**：不改参数，靠"LLM 提议课程 + 代码技能库 + 迭代自评"在开放世界里持续变强。
- **MEDAL++**：不改奖励，靠"从演示推断的判别器奖励 + 学会撤销任务的 backward policy"在真机上自主练习。
- **Self-Improving EFM**：不改奖励，靠"模型自预测的 steps-to-go 差分"，把 LLM 式"先 SFT 后 RL"搬到机器人基础模型上，并实现训练集外的技能获取。
- **SOAR**：不改奖励，靠"语义/功能解耦"——VLM 挑任务和判成功、扩散模型出目标图、GCBC 用 hindsight 自监督改进。
- **RISE**：连真实交互都省掉，把策略改进整个放进组合式世界模型的想象里。

---

## 6. 参考链接

- [Self-Improving Embodied Foundation Models (arXiv:2509.15155)](https://arxiv.org/abs/2509.15155) · [项目页](https://self-improving-efms.github.io/) · [NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/a3ac59dc0bf607fa35535f546110fc34-Abstract-Conference.html)
- [RISE: Self-Improving Robot Policy with Compositional World Model (arXiv:2602.11075)](https://arxiv.org/abs/2602.11075) · [RSS 2026](https://roboticsconference.org/2026/program/papers/12/)
- [SOAR: Autonomous Improvement of Instruction Following Skills via Foundation Models (arXiv:2407.20635)](https://arxiv.org/abs/2407.20635) · [CoRL 2024 (PMLR v270)](https://proceedings.mlr.press/v270/zhou25b.html) · [项目页](https://soar-autonomous-improvement.github.io/)
- [Self-Improving Robots: End-to-End Autonomous Visuomotor RL (arXiv:2303.01488)](https://arxiv.org/abs/2303.01488) · [CoRL 2023 (PMLR v229)](https://proceedings.mlr.press/v229/sharma23b.html)
- [Voyager: An Open-Ended Embodied Agent with LLMs (arXiv:2305.16291)](https://arxiv.org/abs/2305.16291) · [项目页](https://voyager.minedojo.org/) · [代码](https://github.com/MineDojo/Voyager)
