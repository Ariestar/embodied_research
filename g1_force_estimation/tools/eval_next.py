"""Evaluate a NEXT checkpoint on one or more protocol H5 files."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "third_party" / "factr2_next" / "src" / "factr2_next"))

from factr2_next.inference.checkpoint import load_checkpoint  # noqa: E402
from factr2_next.training.dataset import NextTorqueDataset  # noqa: E402

KEYS = {
    "joint_pos": "joint_pos",
    "joint_vel": "joint_vel",
    "joint_cmd": "joint_cmd",
    "measured_joint_torque": "measured_joint_torque",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--h5-paths", nargs="+", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    loaded = load_checkpoint(args.run_dir, "cpu")
    dataset = NextTorqueDataset(
        [str(p) for p in args.h5_paths], KEYS, loaded.history
    )
    x = dataset.x
    y = dataset.y
    norm = loaded.normalization
    xn = (x - norm["x_mean"]) / norm["x_std"]
    preds = []
    with torch.no_grad():
        for i in range(0, len(xn), args.batch_size):
            batch = torch.from_numpy(xn[i : i + args.batch_size])
            preds.append(loaded.model(batch).numpy())
    pred = np.concatenate(preds) * norm["y_std"] + norm["y_mean"]
    err = pred - y
    sst = np.sum((y - y.mean(axis=0)) ** 2, axis=0)
    sse = np.sum(err**2, axis=0)
    r2 = np.where(sst > 0, 1.0 - sse / sst, 0.0)
    metrics = {
        "windows": int(len(y)),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(np.mean(np.abs(err))),
        "per_joint_rmse": np.sqrt(np.mean(err**2, axis=0)).round(4).tolist(),
        "per_joint_mae": np.mean(np.abs(err), axis=0).round(4).tolist(),
        "per_joint_r2": r2.round(4).tolist(),
    }
    print(json.dumps(metrics, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
