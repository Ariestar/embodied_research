"""F0 single-arm estimator: state validation, history, and force projection."""

from collections import deque
from collections.abc import Callable, Sequence

import numpy as np

from .projection import RankDeficientError, project_torque_to_force
from .types import EstimateResult, EstimatorConfig, EstimatorSample

FreeTorquePredictor = Callable[[Sequence[EstimatorSample]], np.ndarray]


class JointOrderError(ValueError):
    """Sample joint order does not match the configured order."""


class SideMismatchError(ValueError):
    """Sample side does not match this estimator's side."""


class ForceEstimator:
    """One estimator per arm.

    F0 has no learned model: ``tau_free`` is zero unless a predictor is
    supplied. The interface, history, and anomaly handling are the deliverable.
    """

    def __init__(
        self,
        config: EstimatorConfig,
        predictor: FreeTorquePredictor | None = None,
    ) -> None:
        self.config = config
        self._predictor = predictor
        self._history: deque[EstimatorSample] = deque(maxlen=config.history_len)
        self._last_timestamp: float | None = None
        self._valid_steps = 0
        self._side = config.side

    @property
    def side(self) -> str:
        return self._side

    def reset(self, side: str | None = None) -> None:
        if side is not None:
            if side not in ("left", "right"):
                raise ValueError("side must be 'left' or 'right'")
            self._side = side
        self._history.clear()
        self._last_timestamp = None
        self._valid_steps = 0
        reset = getattr(self._predictor, "reset", None)
        if callable(reset):
            reset()

    def update(self, sample: EstimatorSample) -> EstimateResult:
        self._check_identity(sample)
        try:
            self._check_arrays(sample)
            self._check_timestamp(sample.timestamp)
        except (TimestampError, InputDataError) as exc:
            return EstimateResult(
                timestamp=sample.timestamp,
                side=self._side,
                ready=False,
                reason=str(exc),
            )

        self._history.append(sample)
        self._last_timestamp = sample.timestamp
        self._valid_steps += 1
        ready = self._valid_steps > self.config.warmup_steps

        tau_free = self._predict_free_torque()
        tau_ext = np.asarray(sample.tau, dtype=float) - tau_free
        result = EstimateResult(
            timestamp=sample.timestamp,
            side=self._side,
            tau_free=tau_free,
            tau_ext=tau_ext,
            ready=ready,
        )
        if not ready:
            result.reason = "warming_up"
            return result

        try:
            force, info = project_torque_to_force(
                sample.jacobian, tau_ext, rank_tol=self.config.rank_tol
            )
        except RankDeficientError as exc:
            result.reason = "jacobian_rank_deficient"
            result.rank = exc.info.rank
            return result

        result.rank = info.rank
        norm = float(np.linalg.norm(force))
        if self.config.max_force_n is not None and norm > self.config.max_force_n:
            result.reason = "force_exceeds_limit"
            return result

        result.force = force
        result.force_norm = norm
        result.valid = True
        return result

    def _check_identity(self, sample: EstimatorSample) -> None:
        if sample.side is not None and sample.side != self._side:
            raise SideMismatchError(
                f"estimator side is {self._side!r}, sample side is {sample.side!r}"
            )
        if sample.joint_names is not None:
            names = tuple(sample.joint_names)
            if names != self.config.joint_names:
                raise JointOrderError(
                    "sample joint order does not match config: "
                    f"expected {self.config.joint_names}, got {names}"
                )

    def _check_arrays(self, sample: EstimatorSample) -> None:
        arrays = {
            "q": (sample.q, (7,)),
            "dq": (sample.dq, (7,)),
            "q_cmd": (sample.q_cmd, (7,)),
            "tau": (sample.tau, (7,)),
            "jacobian": (sample.jacobian, (3, 7)),
            "tcp_pos": (sample.tcp_pos, (3,)),
        }
        for name, (value, shape) in arrays.items():
            arr = np.asarray(value, dtype=float)
            if arr.shape != shape:
                raise ValueError(f"{name} must have shape {shape}, got {arr.shape}")
            if not np.all(np.isfinite(arr)):
                raise InputDataError("non_finite_input")

    def _check_timestamp(self, timestamp: float) -> None:
        if not np.isfinite(timestamp):
            raise ValueError("timestamp must be finite")
        if self._last_timestamp is None:
            return
        dt = timestamp - self._last_timestamp
        if dt <= 0.0:
            self.reset()
            raise TimestampError("timestamp_non_monotonic")
        if dt > self.config.max_gap_s:
            self.reset()
            raise TimestampError("timestamp_gap")

    def _predict_free_torque(self) -> np.ndarray:
        if self._predictor is None:
            return np.zeros(7)
        tau_free = np.asarray(self._predictor(tuple(self._history)), dtype=float)
        if tau_free.shape != (7,) or not np.all(np.isfinite(tau_free)):
            raise ValueError("predictor must return a finite shape (7,) array")
        return tau_free


class TimestampError(ValueError):
    """A timestamp discontinuity invalidated the estimator history."""


class InputDataError(ValueError):
    """A runtime sample is unusable but does not break the interface contract."""
