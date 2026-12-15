"""LETS feature/target construction from 500 Hz simulation HDF5."""

from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


def _resample(values: np.ndarray, timestamps: np.ndarray, target_hz: float) -> np.ndarray:
    duration = timestamps[-1] - timestamps[0]
    n = int(round(duration * target_hz)) + 1
    target = timestamps[0] + np.arange(n, dtype=float) / target_hz
    cols = [np.interp(target, timestamps, values[:, j]) for j in range(values.shape[1])]
    return np.column_stack(cols)


def causal_ddq(dq: np.ndarray, target_hz: float, alpha: float = 0.3) -> np.ndarray:
    """Finite difference on dq plus a causal EMA low-pass."""
    raw = np.zeros_like(dq)
    raw[1:] = (dq[1:] - dq[:-1]) * target_hz
    filtered = np.empty_like(raw)
    filtered[0] = raw[0]
    for i in range(1, len(raw)):
        filtered[i] = alpha * raw[i] + (1.0 - alpha) * filtered[i - 1]
    return filtered


def load_run(path: Path, target_hz: float = 200.0, ddq_alpha: float = 0.3) -> dict:
    with h5py.File(path, "r") as f:
        timestamps = np.asarray(f["timestamp"], dtype=float)
        q = _resample(np.asarray(f["q"], dtype=float), timestamps, target_hz)
        dq = _resample(np.asarray(f["dq"], dtype=float), timestamps, target_hz)
        tau = _resample(np.asarray(f["tau"], dtype=float), timestamps, target_hz)
    ddq = causal_ddq(dq, target_hz, ddq_alpha)
    return {"q": q, "dq": dq, "ddq": ddq, "tau": tau}


def build_features(q: np.ndarray, dq: np.ndarray, ddq: np.ndarray) -> np.ndarray:
    """LETS input: [sin(q), cos(q), dq, ddq], 28 dims at 200 Hz."""
    x = np.concatenate([np.sin(q), np.cos(q), dq, ddq], axis=1)
    return x.astype(np.float32)


class WindowDataset(Dataset):
    """Sliding windows of history length; predicts the residual at the last frame."""

    def __init__(self, runs: list[tuple[np.ndarray, np.ndarray]], history: int) -> None:
        self.history = int(history)
        self.runs = []
        self.index = []
        for features, target in runs:
            n_windows = len(features) - self.history + 1
            if n_windows <= 0:
                continue
            run_id = len(self.runs)
            self.runs.append((features, target))
            self.index.extend((run_id, start) for start in range(n_windows))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, item: int):
        run_id, start = self.index[item]
        features, target = self.runs[run_id]
        x = features[start : start + self.history]
        y = target[start + self.history - 1]
        return torch.from_numpy(x), torch.from_numpy(y)
