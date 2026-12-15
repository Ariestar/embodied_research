"""Map an external joint torque to a 3-D Cartesian force at the TCP."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ProjectionInfo:
    rank: int
    singular_values: np.ndarray
    residual_norm: float


class RankDeficientError(ValueError):
    """J is not full row rank, so the 3-D force is not identifiable."""

    def __init__(self, info: ProjectionInfo) -> None:
        super().__init__(f"jacobian rank {info.rank} < 3; force direction unidentifiable")
        self.info = info


def project_torque_to_force(
    jacobian: np.ndarray,
    tau_ext: np.ndarray,
    rank_tol: float = 1e-10,
) -> tuple[np.ndarray, ProjectionInfo]:
    """Solve ``J.T @ force = tau_ext`` in the least-squares sense.

    ``jacobian`` is the 3 x n translational Jacobian at the TCP, so ``J.T`` is
    n x 3. A rank below 3 means at least one force direction produces no joint
    torque (e.g. a zero row); the caller must not reuse a previous arrow.
    """
    J = np.asarray(jacobian, dtype=float)
    tau = np.asarray(tau_ext, dtype=float)
    if J.ndim != 2 or J.shape[0] != 3:
        raise ValueError(f"jacobian must have shape (3, n), got {J.shape}")
    if tau.shape != (J.shape[1],):
        raise ValueError(f"tau_ext must have shape ({J.shape[1]},), got {tau.shape}")
    if not np.all(np.isfinite(J)) or not np.all(np.isfinite(tau)):
        raise ValueError("jacobian and tau_ext must be finite")

    force, _, rank, singular_values = np.linalg.lstsq(J.T, tau, rcond=rank_tol)
    scale = float(singular_values[0]) if singular_values.size else 0.0
    rank = int(np.sum(singular_values > rank_tol * scale)) if scale > 0.0 else 0
    info = ProjectionInfo(
        rank=rank,
        singular_values=singular_values,
        residual_norm=float(np.linalg.norm(J.T @ force - tau)),
    )
    if rank < 3:
        raise RankDeficientError(info)
    return force, info
