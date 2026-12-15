"""Train official NEXT with validation early stopping and best-checkpoint export."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "third_party" / "factr2_next" / "src" / "factr2_next"))

from factr2_next.training.models import build_model  # noqa: E402
from factr2_next.training.train import (  # noqa: E402
    apply_normalization_pair,
    dataset_arrays,
    fit_normalization,
    load_yaml,
    make_datasets,
    make_run_dir,
    normalized_model_cfg,
    resolve_arms,
    run_epoch,
    save_run,
    set_seed,
    unwrap_dataset,
)


def evaluate(model, loader, device, y_std):
    model.eval()
    sq_norm = 0.0
    sq_raw = 0.0
    abs_raw = 0.0
    total = 0
    elements = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x)
            loss = torch.mean((pred - y) ** 2)
            sq_norm += float(loss) * len(x)
            err_raw = (pred - y) * y_std
            sq_raw += float(torch.sum(err_raw**2))
            abs_raw += float(torch.sum(torch.abs(err_raw)))
            total += len(x)
            elements += err_raw.numel()
    if total == 0:
        raise ValueError("empty validation set")
    return sq_norm / total, (sq_raw / elements) ** 0.5, abs_raw / elements


def train_arm(cfg, arm, patience, min_delta):
    label = arm if arm is not None else "single"
    data_cfg = cfg["data"]
    train_dataset, val_dataset = make_datasets(data_cfg, arm)
    train_x, train_y = dataset_arrays(train_dataset)
    norm = fit_normalization(train_x, train_y)
    apply_normalization_pair(train_dataset, val_dataset, norm)

    device = torch.device(cfg["train"].get("device", "cpu"))
    if device.type == "cuda" and not torch.cuda.is_available():
        device = torch.device("cpu")
    base_dataset = unwrap_dataset(train_dataset)
    model_cfg = normalized_model_cfg(cfg["model"])
    model = build_model(
        model_cfg, base_dataset.input_size, base_dataset.output_size, base_dataset.history
    ).to(device)
    opt = torch.optim.Adam(
        model.parameters(), lr=float(cfg["train"].get("learning_rate", 1e-3))
    )
    train_loader = DataLoader(
        train_dataset, batch_size=int(cfg["train"].get("batch_size", 2048)), shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=int(cfg["train"].get("batch_size", 2048)), shuffle=False
    )
    y_std = torch.as_tensor(norm["y_std"], dtype=torch.float32, device=device)

    out_dir = make_run_dir(cfg["save"], arm)
    metrics = {
        "arm": label,
        "train_loss": [],
        "val_loss": [],
        "val_rmse_nm": [],
        "val_mae_nm": [],
        "best_epoch": 0,
        "best_val_loss": None,
    }
    best_val = float("inf")
    best_state = None
    bad_epochs = 0
    epochs = int(cfg["train"].get("epochs", 20))
    print(f"{label}: run dir {out_dir}; epochs={epochs} patience={patience}", flush=True)
    for epoch in range(1, epochs + 1):
        train_loss = run_epoch(model, train_loader, device, opt)
        val_loss, val_rmse, val_mae = evaluate(model, val_loader, device, y_std)
        metrics["train_loss"].append(train_loss)
        metrics["val_loss"].append(val_loss)
        metrics["val_rmse_nm"].append(val_rmse)
        metrics["val_mae_nm"].append(val_mae)
        print(
            f"{label}: epoch {epoch:03d} train={train_loss:.6f} val={val_loss:.6f} "
            f"val_rmse_nm={val_rmse:.4f} val_mae_nm={val_mae:.4f}",
            flush=True,
        )
        if val_loss < best_val - min_delta:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
            metrics["best_epoch"] = epoch
            metrics["best_val_loss"] = val_loss
        else:
            bad_epochs += 1
            if patience > 0 and bad_epochs >= patience:
                print(f"{label}: early stop at epoch {epoch:03d}", flush=True)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    save_run(out_dir, model, cfg, norm, metrics, base_dataset, model_cfg)
    print(f"{label}: saved best epoch {metrics['best_epoch']} to {out_dir}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--min-delta", type=float, default=1e-4)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.device is not None:
        cfg["train"]["device"] = args.device
    if args.seed is not None:
        cfg["train"]["seed"] = args.seed
    cfg["train"]["patience"] = args.patience
    cfg["train"]["min_delta"] = args.min_delta
    set_seed(int(cfg["train"].get("seed", 0)))
    for arm in resolve_arms(cfg["data"]):
        train_arm(cfg, arm, args.patience, args.min_delta)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
