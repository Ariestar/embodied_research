from __future__ import annotations

import os
import sys
import time

# 本脚本位于 <工作区>/tasks/locomotion/，用自身位置反推工作区与仓库根，
# 不再依赖调用者的 CWD（原来写死 "../unitree_rl_lab/scripts" 必须从工作区根启动）。
_HERE = os.path.dirname(os.path.abspath(__file__))
_WS = os.path.abspath(os.path.join(_HERE, "..", ".."))  # isaac-ws/
_REPO = os.path.dirname(_WS)                            # ~/Research/

# 加 scripts/ 的父目录，使 `import unitree_rl_lab` 能正确找到包（train.py 的做法）。
sys.path.insert(0, os.path.join(_REPO, "unitree_rl_lab", "scripts"))
sys.path.insert(0, os.path.join(_REPO, "unitree_rl_lab", "scripts", "rsl_rl"))

import cli_args  # local import from scripts/rsl_rl

from isaaclab.app import AppLauncher

import argparse

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
cli_args.add_rsl_rl_args(parser)
parser.add_argument("--ckpt", required=True)
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=2000, help="max env steps to run")
parser.add_argument("--print_every", type=int, default=200)
# 用 isaaclab-src/apps 里的 no-RTX headless kit：它和原版 headless.kit 完全一致，
# 只去掉了 `renderer.enabled = "rtx"` 一行 —— 这样 host 不会去初始化 RTX 渲染后端
# （本机 5060 Ti 的 librtx.scenedb 在 kit 初始化时会崩），纯 GPU 物理 + 打印量化指标。
# 放在 isaaclab-src/apps/ 而非 isaac-ws/apps/ 是关键：扩展搜索路径靠 ${app}/../source
# 解析，只有这里能正确找到 2.3 源码版 isaaclab。
_ISAACLAB_SRC = os.path.join(_REPO, "isaaclab-src", "apps")
args_cli, _ = parser.parse_known_args()
# 强制 headless：否则 AppLauncher._hide_stop_button() 会 import omni.kit.widget.toolbar，
# 该扩展在纯 host 安装里没有，导致启动即崩。强制 True 还能跳过 viewport/渲染初始化。
args_cli.headless = True
args_cli.experience = os.path.join(_ISAACLAB_SRC, "isaaclab.python.headless.nortx.kit")

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch  # noqa: E402
import gymnasium as gym  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import isaaclab_tasks  # noqa: F401  # noqa: E402
import unitree_rl_lab.tasks  # noqa: F401  # triggers gym.register(Unitree-G1-29dof-Velocity)
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent  # noqa: E402
from isaaclab.utils.assets import retrieve_file_path  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from unitree_rl_lab.utils.parser_cfg import parse_env_cfg  # noqa: E402

env_cfg = parse_env_cfg(
    "Unitree-G1-29dof-Velocity",
    device="cuda:0",
    num_envs=args_cli.num_envs,
)
env_cfg.sim.render_interval = env_cfg.decimation

env = gym.make("Unitree-G1-29dof-Velocity", cfg=env_cfg)
if isinstance(env.unwrapped, DirectMARLEnv):
    env = multi_agent_to_single_agent(env)
env = RslRlVecEnvWrapper(env, clip_actions=None)

# parse agent (rl) cfg the same way play.py does
agent_cfg = cli_args.parse_rsl_rl_cfg("Unitree-G1-29dof-Velocity", args_cli)

# load checkpoint
resume_path = retrieve_file_path(args_cli.ckpt)
print(f"[EVAL] loading {resume_path}")
runner = OnPolicyRunner(env, agent_cfg.to_dict(), device="cuda:0")
runner.load(resume_path)
policy = runner.get_inference_policy(device="cuda:0")

obs = env.get_observations()
print(f"[EVAL] env ready, running {args_cli.steps} steps, printing every {args_cli.print_every}")

# RslRlVecEnvWrapper doesn't expose managers/scene; reach the underlying env
base_env = env.unwrapped
cmd_mgr = base_env.command_manager
robot = base_env.scene["robot"]

t0 = time.time()
step = 0
while step < args_cli.steps and simulation_app.is_running():
    with torch.inference_mode():
        actions = policy(obs)
        obs_dict, _, dones, extras = env.step(actions)
        obs = obs_dict
        terminated = dones.bool()

    step += 1
    if step % args_cli.print_every == 0:
        # command: [vx, vy, yaw]
        cmd = cmd_mgr.get_command("base_velocity")
        lin_vel = robot.data.root_lin_vel_b  # body-frame [vx, vy, vz]
        ang_vel = robot.data.root_ang_vel_b[:, 2:3]  # yaw rate
        # mask alive episodes (not terminated)
        alive = (~terminated).float()
        n_alive = int(alive.sum().item())
        with torch.no_grad():
            cmd_xy = torch.norm(cmd[:, :2], dim=-1).mean().item()
            act_xy = torch.norm(lin_vel[:, :2], dim=-1).mean().item()
            err_xy = torch.norm(lin_vel[:, :2] - cmd[:, :2], dim=-1).mean().item()
            err_yaw = torch.abs(ang_vel[:, 0] - cmd[:, 2]).mean().item()
        print(
            f"[step {step:4d}] alive={n_alive}/{args_cli.num_envs} | "
            f"cmd_xy={cmd_xy:.2f} act_xy={act_xy:.2f} err_xy={err_xy:.3f} | "
            f"err_yaw={err_yaw:.3f} | {(time.time()-t0):.1f}s",
            flush=True,
        )

print(f"[EVAL] done in {time.time()-t0:.1f}s")
env.close()
simulation_app.close()
