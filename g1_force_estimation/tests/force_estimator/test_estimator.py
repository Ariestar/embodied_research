import numpy as np
import pytest

from force_estimator.estimator import (
    ForceEstimator,
    JointOrderError,
    SideMismatchError,
)
from force_estimator.types import EstimatorConfig, EstimatorSample

JOINTS = tuple(f"joint_{i}" for i in range(7))
J = np.array(
    [
        [0.2, 0.0, 0.0, 0.1, 0.0, 0.0, 0.1],
        [0.0, 0.2, 0.0, 0.0, 0.1, 0.0, 0.1],
        [0.0, 0.0, 0.2, 0.0, 0.0, 0.1, 0.1],
    ]
)
TAU = J.T @ np.array([2.0, -3.0, 6.0])


def sample(timestamp: float, *, tau=TAU, jacobian=J, side="right", names=JOINTS):
    return EstimatorSample(
        timestamp=timestamp,
        step=int(timestamp * 500),
        q=np.zeros(7),
        dq=np.zeros(7),
        q_cmd=np.zeros(7),
        tau=np.asarray(tau, dtype=float),
        jacobian=np.asarray(jacobian, dtype=float),
        tcp_pos=np.zeros(3),
        joint_names=names,
        side=side,
    )


def estimator(**overrides) -> ForceEstimator:
    config = EstimatorConfig(joint_names=JOINTS, **overrides)
    return ForceEstimator(config)


def test_first_tick_is_valid_without_warmup() -> None:
    result = estimator().update(sample(0.0))
    assert result.valid
    assert result.ready
    assert np.allclose(result.force, [2.0, -3.0, 6.0])
    assert result.reason is None


def test_warmup_returns_invalid_without_force() -> None:
    est = estimator(warmup_steps=2)
    assert est.update(sample(0.0)).reason == "warming_up"
    assert est.update(sample(0.002)).reason == "warming_up"
    result = est.update(sample(0.004))
    assert result.valid and result.ready


def test_non_monotonic_timestamp_resets_and_recovers() -> None:
    est = estimator()
    assert est.update(sample(0.0)).valid
    bad = est.update(sample(0.0))
    assert not bad.valid and bad.reason == "timestamp_non_monotonic"
    assert est.update(sample(0.002)).valid


def test_gap_invalidates_and_resets() -> None:
    est = estimator(max_gap_s=0.05)
    assert est.update(sample(0.0)).valid
    bad = est.update(sample(0.1))
    assert not bad.valid and bad.reason == "timestamp_gap"
    assert est.update(sample(0.102)).valid


def test_non_finite_input_returns_invalid() -> None:
    est = estimator()
    bad = sample(0.0)
    bad.q[3] = np.inf
    result = est.update(bad)
    assert not result.valid and result.reason == "non_finite_input"


def test_wrong_joint_order_raises() -> None:
    names = ("wrong",) + JOINTS[1:]
    with pytest.raises(JointOrderError):
        estimator().update(sample(0.0, names=names))


def test_side_mismatch_raises() -> None:
    with pytest.raises(SideMismatchError):
        estimator(side="right").update(sample(0.0, side="left"))


def test_predictor_output_is_subtracted() -> None:
    config = EstimatorConfig(joint_names=JOINTS)
    est = ForceEstimator(config, predictor=lambda history: np.full(7, 0.1))
    result = est.update(sample(0.0, tau=TAU + 0.1))
    assert np.allclose(result.tau_ext, TAU)
    assert np.allclose(result.force, [2.0, -3.0, 6.0])


def test_rank_deficient_returns_empty_force() -> None:
    deficient = J.copy()
    deficient[2, :] = 0.0
    result = estimator().update(sample(0.0, jacobian=deficient))
    assert not result.valid
    assert result.reason == "jacobian_rank_deficient"
    assert result.rank == 2
    assert np.allclose(result.force, 0.0)
