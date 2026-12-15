"""Train LETS residual GRU on prepared step-level NPZ files.

Input NPZ keys: features (N, 28), target (N, 7) at 200 Hz.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from lets.dataset import WindowDataset
from lets.model import LetsResidualGRU


def load_runs(data_dir: Path) -> list[tuple[np.ndarray, np.ndarray]]:
    files = sorted(data_dir.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"no .npz files in {data_dir}")
    runs = []
    for path in files:
        with np.load(path, allow_pickle=False) as data:
            features = np.asarray(data["features"], dtype=np.float32)
            target = np.asarray(data["target"], dtype=np.float32)
        if features.ndim != 2 or features.shape[1] != 28:
            raise ValueError(f"{path}: features must be (N, 28)")
        if target.shape != (len(features), 7):
            raise ValueError(f"{path}: target must be (N, 7)")
        runs.append((features, target))
    return runs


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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/lets"))
    parser.add_argument("--out", type=Path, default=Path("runs/lets_g1_12min"))
    parser.add_argument("--val-count", type=int, default=2)
    parser.add_argument("--history", type=int, default=160)
    parser.add_argument("--hidden", type=int, default=96)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--patience", type=int, default=0, help="early-stop patience; 0 disables")
    parser.add_argument("--min-delta", type=float, default=1e-4)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    runs = load_runs(args.data_dir)
    if len(runs) <= args.val_count:
        raise ValueError("need at least one training run")
    train_runs, val_runs = runs[:-args.val_count], runs[-args.val_count:]

    train_x = np.concatenate([r[0] for r in train_runs])
    train_y = np.concatenate([r[1] for r in train_runs])
    x_mean, x_std = train_x.mean(0), train_x.std(0) + 1e-6
    y_mean, y_std = train_y.mean(0), train_y.std(0) + 1e-6

    def normalize(runs_):
        return [
            ((x - x_mean) / x_std, (y - y_mean) / y_std)
            for x, y in runs_
        ]

    train_set = WindowDataset(normalize(train_runs), args.history)
    val_set = WindowDataset(normalize(val_runs), args.history)
    device = torch.device(args.device)
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False, num_workers=0
    )

    model = LetsResidualGRU(hidden_size=args.hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    y_std_t = torch.as_tensor(y_std, dtype=torch.float32, device=device)

    metrics = {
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
    print(
        f"runs: train={len(train_runs)} val={len(val_runs)} "
        f"windows: train={len(train_set)} val={len(val_set)}",
        flush=True,
    )
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, n = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            pred = model(x)
            loss = torch.mean((pred - y) ** 2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.detach().item() * len(x)
            n += len(x)
        train_loss = total / n
        val_loss, val_rmse, val_mae = evaluate(model, val_loader, device, y_std_t)
        metrics["train_loss"].append(train_loss)
        metrics["val_loss"].append(val_loss)
        metrics["val_rmse_nm"].append(val_rmse)
        metrics["val_mae_nm"].append(val_mae)
        print(
            f"epoch {epoch:03d} train={train_loss:.6f} val={val_loss:.6f} "
            f"val_rmse_nm={val_rmse:.4f} val_mae_nm={val_mae:.4f}",
            flush=True,
        )
        if val_loss < best_val - args.min_delta:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
            metrics["best_epoch"] = epoch
            metrics["best_val_loss"] = val_loss
        else:
            bad_epochs += 1
            if args.patience > 0 and bad_epochs >= args.patience:
                print(f"early stop at epoch {epoch:03d}", flush=True)
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "history": args.history,
            "hidden": args.hidden,
            "x_mean": x_mean,
            "x_std": x_std,
            "y_mean": y_mean,
            "y_std": y_std,
        },
        args.out / "lets_gru.pt",
    )
    with (args.out / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with (args.out / "config.json").open("w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, default=str)
    print(f"saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
