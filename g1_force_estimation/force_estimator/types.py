"""Data contracts between the main simulation loop and the estimator."""

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class EstimatorConfig:
    """Fixed estimator configuration; joint order is part of the contract."""

    joint_names: tuple[str, ...]
    side: str = "right"
    history_len: int = 1
    warmup_steps: int = 0
    max_gap_s: float = 0.05
    max_force_n: float | None = 500.0
    rank_tol: float = 1e-10

    def __post_init__(self) -> None:
        if len(self.joint_names) != 7:
            raise ValueError(f"expected 7 joints, got {len(self.joint_names)}")
        if self.side not in ("left", "right"):
            raise ValueError("side must be 'left' or 'right'")
        if self.history_len < 1:
            raise ValueError("history_len must be >= 1")
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps must be >= 0")


@dataclass
class EstimatorSample:
    """One synchronous control tick. All arrays are copies owned by the caller."""

    timestamp: float
    step: int
    q: np.ndarray
    dq: np.ndarray
    q_cmd: np.ndarray
    tau: np.ndarray
    jacobian: np.ndarray
    tcp_pos: np.ndarray
    joint_names: Sequence[str] | None = None
    side: str | None = None
    run_id: str | None = None


@dataclass
class EstimateResult:
    """Estimator output. Invalid ticks carry zero force and a machine-readable reason."""

    timestamp: float
    side: str
    force: np.ndarray = field(default_factory=lambda: np.zeros(3))
    force_norm: float = 0.0
    tau_free: np.ndarray = field(default_factory=lambda: np.zeros(7))
    tau_ext: np.ndarray = field(default_factory=lambda: np.zeros(7))
    frame: str = "world"
    ready: bool = False
    valid: bool = False
    reason: str | None = None
    rank: int = 0
