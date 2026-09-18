"""Plot G1 Mimic (motion tracking) results.

Outputs two figures per run (写到 <工作区>/docs/results/):
  1. mimic_dance102_<run>_train.png -- 训练曲线,来自 RSL-RL 的 tensorboard events
  2. mimic_dance102_<run>_eval.png  -- 评测逐帧误差,来自 tasks/tracking/eval.py 落的 CSV

Usage (从任意 CWD 均可):
  python tasks/tracking/plot.py                          # 自动取最新一次 run
  python tasks/tracking/plot.py --run 2026-09-15_15-19-05
  python tasks/tracking/plot.py --steps 1457 --num-envs 16
"""
from __future__ import annotations

import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# 本脚本位于 <工作区>/tasks/tracking/，反推工作区根,不依赖 CWD
_WS = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
TASK_DIR = os.path.join(_WS, "logs", "rsl_rl", "unitree_g1_29dof_mimic_dance_102")
# 图片落到 docs/results/(入库、可被笔记与周报引用),与 tasks/locomotion/plot.py 一致。
# 不要落到 run 目录 —— logs/ 在 .gitignore 里,图会丢在版本控制之外。
OUT_DIR = os.path.join(_WS, "docs", "results")

# 策略控制频率: sim.dt 0.005 * decimation 4 = 0.02s -> 50Hz
POLICY_HZ = 50.0

plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# (CSV 列名, 图标题, 单位)
EVAL_METRICS = [
    ("error_anchor_pos", "锚点位置误差", "m"),
    ("error_anchor_rot", "锚点姿态误差", "rad"),
    ("error_anchor_lin_vel", "锚点线速度误差", "m/s"),
    ("error_anchor_ang_vel", "锚点角速度误差", "rad/s"),
    ("error_body_pos", "body 位置误差", "m"),
    ("error_body_rot", "body 姿态误差", "rad"),
    ("error_joint_pos", "关节位置误差", "rad"),
    ("error_joint_vel", "关节速度误差", "rad/s"),
]

# (tensorboard tag, 图标题, 单位)
TRAIN_SCALARS = [
    ("Train/mean_reward", "平均回报", ""),
    ("Train/mean_episode_length", "平均 episode 长度", "step"),
    ("Metrics/motion/error_anchor_pos", "锚点位置误差", "m"),
    ("Metrics/motion/error_anchor_rot", "锚点姿态误差", "rad"),
    ("Metrics/motion/error_body_pos", "body 位置误差", "m"),
    ("Metrics/motion/error_body_rot", "body 姿态误差", "rad"),
    ("Metrics/motion/error_joint_pos", "关节位置误差", "rad"),
    ("Metrics/motion/error_joint_vel", "关节速度误差", "rad/s"),
]


def ema(y: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """指数滑动平均,用于压掉训练曲线的毛刺。"""
    out = np.empty_like(y)
    acc = y[0]
    for i, v in enumerate(y):
        acc = alpha * v + (1.0 - alpha) * acc
        out[i] = acc
    return out


def latest_run() -> str:
    runs = sorted(d for d in glob.glob(os.path.join(TASK_DIR, "*")) if os.path.isdir(d))
    if not runs:
        raise SystemExit(f"没有找到 run 目录: {TASK_DIR}")
    return os.path.basename(runs[-1])


def plot_train(run_dir: str, out_path: str) -> None:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    events = glob.glob(os.path.join(run_dir, "events.out.tfevents.*"))
    if not events:
        print(f"[skip] 没有 tensorboard events: {run_dir}")
        return
    ea = EventAccumulator(events[0], size_guidance={"scalars": 0})
    ea.Reload()
    tags = set(ea.Tags()["scalars"])

    fig, axes = plt.subplots(2, 4, figsize=(20, 8))
    for ax, (tag, title, unit) in zip(axes.flat, TRAIN_SCALARS):
        if tag not in tags:
            ax.set_visible(False)
            continue
        ev = ea.Scalars(tag)
        x = np.array([e.step for e in ev])
        y = np.array([e.value for e in ev])
        ax.plot(x, y, color="0.75", lw=0.8, label="原始")
        ax.plot(x, ema(y), color="C0", lw=1.8, label="EMA(0.05)")
        ax.set_title(title)
        ax.set_xlabel("iteration")
        ax.set_ylabel(unit)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    run_name = os.path.basename(run_dir.rstrip("/"))
    fig.suptitle(f"G1 Mimic Dance-102 训练曲线 — {run_name}", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"[ok] {out_path}")


def plot_eval(csv_path: str, num_envs: int, out_path: str) -> None:
    data = np.genfromtxt(csv_path, delimiter=",", names=True)
    cols = list(data.dtype.names)
    n = len(data)

    # 行数是 step-major 排列的 (step, env) 样本,所以步数由行数除以 env 数得到。
    # 不去依赖调用者传对 --steps —— 评测的 --warmup 会改变行数。
    if num_envs and n % num_envs == 0:
        steps = n // num_envs
        mat = {c: data[c].reshape(steps, num_envs) for c in cols}
        print(f"[info] {n} 行 -> reshape 为 ({steps} step, {num_envs} env)")
    else:
        mat = {c: data[c][:, None] for c in cols}
        print(f"[warn] {n} 行不能被 num_envs={num_envs} 整除,按单序列绘制")

    fig, axes = plt.subplots(2, 4, figsize=(20, 8), sharex=True)
    for ax, (key, title, unit) in zip(axes.flat, EVAL_METRICS):
        if key not in mat:
            ax.set_visible(False)
            continue
        m = mat[key]
        x = np.arange(m.shape[0]) / POLICY_HZ
        mean = m.mean(axis=1)
        std = m.std(axis=1)
        ax.plot(x, mean, color="C0", lw=1.2, label=f"env 均值 (mean={mean.mean():.4f})")
        ax.fill_between(x, mean - std, mean + std, color="C0", alpha=0.2, label="±1σ")
        ax.axhline(m.mean(), color="C3", ls="--", lw=1.0, label=f"总体均值 {m.mean():.3f}")
        ax.set_title(title)
        ax.set_ylabel(unit)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    for ax in axes[1]:
        ax.set_xlabel("参考动作时间 (s)")
    run_name = os.path.basename(os.path.dirname(csv_path))
    fig.suptitle(f"G1 Mimic Dance-102 评测逐帧跟踪误差 — {run_name}", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    print(f"[ok] {out_path}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", default=None, help="run 目录名,默认最新一次")
    p.add_argument(
        "--num-envs",
        type=int,
        default=16,
        help="评测时的 env 数,用于把 CSV 还原成 step×env(步数由行数推出)",
    )
    args = p.parse_args()

    run = args.run or latest_run()
    run_dir = os.path.join(TASK_DIR, run)
    if not os.path.isdir(run_dir):
        raise SystemExit(f"run 不存在: {run_dir}")
    print(f"run: {run_dir}")

    plot_train(run_dir, os.path.join(OUT_DIR, f"mimic_dance102_{run}_train.png"))

    csv_path = os.path.join(run_dir, "eval_metrics_perstep.csv")
    if os.path.isfile(csv_path):
        plot_eval(
            csv_path,
            args.num_envs,
            os.path.join(OUT_DIR, f"mimic_dance102_{run}_eval.png"),
        )
    else:
        print(f"[skip] 没有评测 CSV: {csv_path}")


if __name__ == "__main__":
    main()
