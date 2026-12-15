"""Evaluate a LETS checkpoint on held-out step-level NPZ files."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from lets.dataset import WindowDataset
from lets.model import LetsResidualGRU


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/lets"))
    parser.add_argument("--val-count", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    history = int(ckpt["history"])
    hidden = int(ckpt["hidden"])
    files = sorted(args.data_dir.glob("*.npz"))
    if len(files) <= args.val_count:
        raise ValueError("not enough runs for validation split")
    x_mean = np.asarray(ckpt["x_mean"], dtype=np.float32)
    x_std = np.asarray(ckpt["x_std"], dtype=np.float32)
    y_mean = np.asarray(ckpt["y_mean"], dtype=np.float32)
    y_std = np.asarray(ckpt["y_std"], dtype=np.float32)

    runs = []
    for path in files[-args.val_count :]:
        with np.load(path, allow_pickle=False) as data:
            features = np.asarray(data["features"], dtype=np.float32)
            target = np.asarray(data["target"], dtype=np.float32)
        runs.append(((features - x_mean) / x_std, (target - y_mean) / y_std))

    dataset = WindowDataset(runs, history)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    model = LetsResidualGRU(hidden_size=hidden)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    preds_norm, targets_norm = [], []
    with torch.no_grad():
        for x, y in loader:
            preds_norm.append(model(x).numpy())
            targets_norm.append(y.numpy())
    pred = np.concatenate(preds_norm) * y_std + y_mean
    y = np.concatenate(targets_norm) * y_std + y_mean
    err = pred - y
    sst = np.sum((y - y.mean(axis=0)) ** 2, axis=0)
    sse = np.sum(err**2, axis=0)
    r2 = np.where(sst > 0, 1.0 - sse / sst, 0.0)
    metrics = {
        "windows": int(len(y)),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(np.mean(np.abs(err))),
        "baseline_rms": float(np.sqrt(np.mean(y**2))),
        "rmse_reduction_vs_rnea": float(1.0 - np.sqrt(np.mean(err**2)) / np.sqrt(np.mean(y**2))),
        "per_joint_rmse": np.sqrt(np.mean(err**2, axis=0)).round(4).tolist(),
        "per_joint_mae": np.mean(np.abs(err), axis=0).round(4).tolist(),
        "per_joint_baseline_rms": np.sqrt(np.mean(y**2, axis=0)).round(4).tolist(),
        "per_joint_r2": r2.round(4).tolist(),
    }
    print(json.dumps(metrics, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
