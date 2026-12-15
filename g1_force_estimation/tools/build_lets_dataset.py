"""Build step-level LETS arrays: features (N, 28) and residual target (N, 7)."""

import argparse
from pathlib import Path

import numpy as np

from lets.dataset import build_features, load_run
from lets.rnea import RneaRig


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5-glob", default="data/free/free_*.h5")
    parser.add_argument("--out-dir", type=Path, default=Path("data/lets"))
    parser.add_argument("--target-hz", type=float, default=200.0)
    parser.add_argument("--ddq-alpha", type=float, default=0.3)
    args = parser.parse_args()

    paths = sorted(Path().glob(args.h5_glob))
    if not paths:
        raise FileNotFoundError(f"no files match {args.h5_glob}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rig = RneaRig()
    for path in paths:
        data = load_run(path, target_hz=args.target_hz, ddq_alpha=args.ddq_alpha)
        tau_rnea = rig.inverse_dynamics(data["q"], data["dq"], data["ddq"])
        features = build_features(data["q"], data["dq"], data["ddq"])
        target = (data["tau"] - tau_rnea).astype(np.float32)
        out = args.out_dir / f"{path.stem}.npz"
        np.savez(out, features=features, target=target, tau_rnea=tau_rnea.astype(np.float32))
        print(f"{out}: frames={len(features)} residual_rms={np.sqrt(np.mean(target**2)):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
