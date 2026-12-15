import numpy as np
import pytest

from force_estimator.projection import (
    RankDeficientError,
    project_torque_to_force,
)

J = np.array(
    [
        [0.2, 0.0, 0.0, 0.1, 0.0, 0.0, 0.1],
        [0.0, 0.2, 0.0, 0.0, 0.1, 0.0, 0.1],
        [0.0, 0.0, 0.2, 0.0, 0.0, 0.1, 0.1],
    ]
)
FORCE = np.array([2.0, -3.0, 6.0])


def test_exact_projection_matches_handoff_example() -> None:
    force, info = project_torque_to_force(J, J.T @ FORCE)
    assert np.allclose(force, FORCE, atol=1e-9)
    assert info.rank == 3
    assert info.residual_norm < 1e-12


def test_reversing_torque_reverses_force() -> None:
    force, _ = project_torque_to_force(J, -(J.T @ FORCE))
    assert np.allclose(force, -FORCE, atol=1e-9)


def test_zero_row_is_rank_deficient() -> None:
    deficient = J.copy()
    deficient[2, :] = 0.0
    with pytest.raises(RankDeficientError) as excinfo:
        project_torque_to_force(deficient, J.T @ FORCE)
    assert excinfo.value.info.rank == 2


def test_bad_shapes_raise() -> None:
    with pytest.raises(ValueError):
        project_torque_to_force(np.zeros((2, 7)), np.zeros(7))
    with pytest.raises(ValueError):
        project_torque_to_force(J, np.zeros(6))


def test_non_finite_raises() -> None:
    tau = J.T @ FORCE
    tau[0] = np.nan
    with pytest.raises(ValueError):
        project_torque_to_force(J, tau)
