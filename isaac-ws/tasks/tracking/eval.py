"""Quantitative tracking evaluation for a trained G1 Mimic policy.

Reuses play.py's load path, but instead of only replaying, it accumulates the
ground-truth tracking errors stored in MotionCommand.metrics every step and
reports mean / p50 / p90 / max per metric. Also records per-step CSV for plots.

Usage (从任意 CWD 均可):
  python tasks/tracking/eval.py --checkpoint <model_xxx.pt> --num_envs 16 --steps 1457
  python tasks/tracking/eval.py --checkpoint <model_xxx.pt> --seed 42   # 默认即 42,与训练一致
"""
from __future__ import annotations
import os, sys, time, argparse

# 本脚本位于 <工作区>/tasks/tracking/，用自身位置反推工作区与仓库根，不依赖 CWD。
_HERE = os.path.dirname(os.path.abspath(__file__))
_WS = os.path.abspath(os.path.join(_HERE, "..", ".."))  # isaac-ws/
_REPO = os.path.dirname(_WS)                            # ~/Research/

sys.path.insert(0, os.path.join(_REPO, "unitree_rl_lab", "scripts"))
sys.path.insert(0, os.path.join(_REPO, "unitree_rl_lab", "scripts", "rsl_rl"))
import torch
import numpy as np
from isaaclab.app import AppLauncher
import cli_args  # local import

parser = argparse.ArgumentParser()
# NOTE: --checkpoint is provided by cli_args.add_rsl_rl_args()
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=1457, help="frames of motion to roll out (Dance-102 npz = 1457)")
parser.add_argument("--task", default="Unitree-G1-29dof-Mimic-Dance-102")
parser.add_argument(
    "--seed",
    type=int,
    default=42,
    help="环境种子,默认 42(与训练一致)。不固定的话,事件的随机化(摩擦/质心/"
         "关节偏置/push)每次不同,同一 checkpoint 的指标会漂。",
)
parser.add_argument(
    "--warmup",
    type=int,
    default=2,
    help="前 N 步不记录。见下方注释:第一步的参考帧尚未建立,会污染 body_pos/body_rot。",
)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, _ = parser.parse_known_args()
args_cli.headless = True
args_cli.experience = os.path.join(_REPO, "isaaclab-src", "apps", "isaaclab.python.headless.nortx.kit")
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from unitree_rl_lab.utils.parser_cfg import parse_env_cfg  # noqa  (after app launch)

import gymnasium as gym
from rsl_rl.runners import OnPolicyRunner
import isaaclab_tasks  # noqa
import unitree_rl_lab.tasks  # noqa  (registers G1 Mimic gym envs)
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.assets import retrieve_file_path
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

env_cfg = parse_env_cfg(args_cli.task, device="cuda:0", num_envs=args_cli.num_envs)
env_cfg.sim.render_interval = env_cfg.decimation
# 固定种子。ManagerBasedRLEnv 会据此播种 torch/numpy/random,
# 覆盖物理材质、质心、关节零位和 push_robot 这些 interval/startup 随机化。
# 不设的话日志会打印 "Seed not set for the environment",
# 且同一 checkpoint 每次评测的数字都不同(实测 anchor_pos 在 0.39~0.51 之间跳)。
env_cfg.seed = args_cli.seed
env = gym.make(args_cli.task, cfg=env_cfg)
if isinstance(env.unwrapped, DirectMARLEnv):
    env = multi_agent_to_single_agent(env)
env = RslRlVecEnvWrapper(env, clip_actions=None)

agent_cfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)
# retrieve_file_path uses the asset resolver and fails on plain absolute paths;
# for a local checkpoint we resolve it directly (works since the file exists).
resume_path = os.path.abspath(args_cli.checkpoint)
if not os.path.exists(resume_path):
    resume_path = retrieve_file_path(args_cli.checkpoint)
print(f"[EVAL] loading {resume_path}")
print(f"[EVAL] seed={args_cli.seed}  num_envs={args_cli.num_envs}  steps={args_cli.steps}")
runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device="cuda:0")
runner.load(resume_path)
policy = runner.get_inference_policy(device="cuda:0")

METRIC_KEYS = ["error_anchor_pos", "error_anchor_rot", "error_anchor_lin_vel", "error_anchor_ang_vel",
               "error_body_pos", "error_body_rot", "error_joint_pos", "error_joint_vel"]
buf = {k: [] for k in METRIC_KEYS}

obs = env.get_observations()
if hasattr(env.unwrapped, "get_observations"):
    try:
        obs, _ = env.get_observations()
    except ValueError:
        pass

t0 = time.time()
step = 0
while step < args_cli.steps and simulation_app.is_running():
    with torch.inference_mode():
        actions = policy(obs)
        obs, _, _, _ = env.step(actions)
    step += 1

    # 跳过预热步的原因:
    # CommandManager.compute() 里 _update_metrics() 跑在 _update_command() 之前
    # (isaaclab/managers/command_manager.py:151-166),所以第一次记录时
    # body_pos_relative_w / body_quat_relative_w 还是 MotionCommand.__init__ 里的全零值
    # —— 相当于拿"世界原点"当参考去算误差。
    # 实测第 0 步 error_body_pos = 3.84,恰是 16 个 env(间距 2.5 的 4×4 网格)到世界原点
    # 的平均距离;不剔除会把该项均值抬高约 8%,并让 max 变成无意义的 5.45。
    if step <= args_cli.warmup:
        continue

    cmd = env.unwrapped.command_manager.get_term("motion")
    for k in METRIC_KEYS:
        buf[k].append(cmd.metrics[k].detach().cpu().numpy())

dt = time.time() - t0
n_rec = len(buf[METRIC_KEYS[0]])
print(f"[EVAL] done {step} steps in {dt:.1f}s  (记录 {n_rec} 步,跳过前 {args_cli.warmup} 步预热)")

# 统计
rows = []
print(f"\n{'metric':24s} {'mean':>10s} {'p50':>10s} {'p90':>10s} {'max':>10s}")
for k in METRIC_KEYS:
    a = np.concatenate(buf[k])
    rows.append((k, a.mean(), np.percentile(a, 50), np.percentile(a, 90), a.max()))
    print(f"{k:24s} {a.mean():10.4f} {np.percentile(a,50):10.4f} {np.percentile(a,90):10.4f} {a.max():10.4f}")

# 保存 CSV。每行 = 一个 (step, env) 样本,行序 step-major:
# 前 num_envs 行是第 1 个记录步的全部 env,以此类推。
# 所以行数 = 记录步数 × num_envs(不含跳过的预热步)。
out_csv = os.path.join(os.path.dirname(resume_path), "eval_metrics_perstep.csv")
arr = np.stack([np.concatenate(buf[k]) for k in METRIC_KEYS], axis=1)
import csv
with open(out_csv, "w", newline="") as f:
    w = csv.writer(f); w.writerow(METRIC_KEYS)
    for r in arr: w.writerow(r.astype(float))
print(f"[EVAL] per-step csv -> {out_csv}")

env.close(); simulation_app.close()
