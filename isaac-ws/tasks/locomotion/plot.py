#!/usr/bin/env python
"""Plot G1 velocity-control training curves from RSL-RL TensorBoard events.

Reads scalar series (x-axis = iter, NOT timesteps) from
<工作区>/logs/rsl_rl/unitree_g1_29dof_velocity/<run>/events.out.tfevents*
and renders PNGs into <工作区>/docs/results/.

路径由 __file__ 反推,可从任意 CWD 运行。
No GPU / Isaac Sim needed -- only tensorboard + matplotlib.
"""
from tensorboard.backend.event_processing import event_accumulator as EA
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import glob, os

_WS = Path(__file__).resolve().parents[2]  # <工作区>/ (tasks/locomotion/plot.py 上溯两级)
BASE = _WS / "logs/rsl_rl/unitree_g1_29dof_velocity"
OUT = _WS / "docs/results"
OUT.mkdir(parents=True, exist_ok=True)

SUCCESS = "2026-09-09_22-18-51"  # 9819 iters


def load(run):
    evs = glob.glob(str(BASE / run / "events.out.tfevents*"))
    ea = EA.EventAccumulator(evs[0]); ea.Reload()
    return ea


def series(ea, tag):
    if tag not in ea.Tags().get("scalars", []):
        return None
    s = ea.Scalars(tag)
    return [p.step for p in s], [p.value for p in s]


def smooth(vals, w=0.9):
    out, ema = [], None
    for v in vals:
        ema = v if ema is None else ema * w + v * (1 - w)
        out.append(ema)
    return out


def plot(run, items, title, fname, ylabel="value", logy=False, legend=True):
    ea = load(run)
    plt.figure(figsize=(9, 5))
    for tag, label, color in items:
        r = series(ea, tag)
        if not r:
            continue
        x, y = r
        plt.plot(x, y, color=color, alpha=0.25, lw=0.8)
        plt.plot(x, smooth(y), color=color, lw=1.8, label=label)
    plt.title(title, fontsize=12)
    plt.xlabel("iteration (not timesteps)")
    plt.ylabel(ylabel)
    if logy:
        plt.yscale("log")
    if legend:
        plt.legend(fontsize=9, loc="best")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT / fname, dpi=130)
    plt.close()
    print("wrote", OUT / fname)


# 1) Standing milestone: time_out (climb = learned to stand) vs bad_orientation
plot(SUCCESS,
     [("Episode_Termination/time_out", "time_out (survived 20s)", "#1f77b4"),
      ("Episode_Termination/bad_orientation", "bad_orientation (fell)", "#d62728")],
     "G1 Locomotion: standing milestone (run 22-18-51, 9819 iters)",
     "01_standing_milestone.png")

# 2) Velocity-tracking error
plot(SUCCESS,
     [("Metrics/base_velocity/error_vel_xy", "error_vel_xy", "#2ca02c"),
      ("Metrics/base_velocity/error_vel_yaw", "error_vel_yaw", "#ff7f0e")],
     "G1 Locomotion: command-tracking error",
     "02_tracking_error.png", ylabel="error (m/s, rad/s)")

# 3) Reward terms (the rewards that climbed)
plot(SUCCESS,
     [("Episode_Reward/track_lin_vel_xy", "track_lin_vel_xy", "#1f77b4"),
      ("Episode_Reward/feet_clearance", "feet_clearance", "#2ca02c"),
      ("Episode_Reward/gait", "gait", "#9467bd"),
      ("Episode_Reward/total", "total", "#8c564b")],
     "G1 Locomotion: reward terms",
     "03_rewards.png", ylabel="reward")

# 4) Root-cause comparison: 09-07 stuck runs (1 iter each) vs successful run time_out
ea = load(SUCCESS)
x, y = series(ea, "Episode_Termination/time_out")
plt.figure(figsize=(9, 5))
plt.plot(x, smooth(y), color="#1f77b4", lw=2, label="success run 22-18-51")
for i, run in enumerate([
    "2026-09-07_17-52-34", "2026-09-07_18-06-05", "2026-09-07_18-08-04",
    "2026-09-07_18-10-15", "2026-09-07_18-10-36", "2026-09-07_18-16-26",
    "2026-09-07_18-17-59"]):
    r = series(load(run), "Episode_Termination/time_out")
    if r:
        plt.scatter([r[0][0]], [r[1][0]], color="#d62728", zorder=5,
                    label="early 09-07 death" if i == 0 else None)
plt.title("Root-cause: early runs killed at step 0 (time_out=0) vs 12h background run",
          fontsize=11)
plt.xlabel("iteration")
plt.ylabel("Episode_Termination/time_out")
plt.legend(fontsize=9)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(OUT / "04_rootcause_comparison.png", dpi=130)
plt.close()
print("wrote", OUT / "04_rootcause_comparison.png")
