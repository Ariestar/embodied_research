"""F0 self-check: projection, rank failure, timing, and side isolation.

Run from the project root::

    python -m force_estimator.selfcheck --case synthetic

Exit code 0 means every check passed. Failure prints the failing check and a
machine-readable reason.
"""

import argparse
import sys

import numpy as np

from .estimator import ForceEstimator, JointOrderError
from .types import EstimatorConfig, EstimatorSample

JOINTS = (
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)
SYNTHETIC_J = np.array(
    [
        [0.2, 0.0, 0.0, 0.1, 0.0, 0.0, 0.1],
        [0.0, 0.2, 0.0, 0.0, 0.1, 0.0, 0.1],
        [0.0, 0.0, 0.2, 0.0, 0.0, 0.1, 0.1],
    ]
)
SYNTHETIC_FORCE = np.array([2.0, -3.0, 6.0])
SYNTHETIC_TAU = SYNTHETIC_J.T @ SYNTHETIC_FORCE


def make_sample(
    timestamp: float,
    *,
    jacobian: np.ndarray = SYNTHETIC_J,
    tau: np.ndarray = SYNTHETIC_TAU,
    side: str = "right",
    joint_names: tuple[str, ...] = JOINTS,
) -> EstimatorSample:
    return EstimatorSample(
        timestamp=timestamp,
        step=int(round(timestamp * 500)),
        q=np.zeros(7),
        dq=np.zeros(7),
        q_cmd=np.zeros(7),
        tau=np.asarray(tau, dtype=float),
        jacobian=np.asarray(jacobian, dtype=float),
        tcp_pos=np.zeros(3),
        joint_names=joint_names,
        side=side,
    )


def check(name: str, condition: bool, detail: str) -> None:
    if not condition:
        raise AssertionError(f"{name}: {detail}")


def run_synthetic() -> None:
    config = EstimatorConfig(joint_names=JOINTS, side="right", max_force_n=100.0)
    estimator = ForceEstimator(config)

    result = estimator.update(make_sample(0.0))
    check("f0.1_direction", result.valid, f"expected valid, got {result.reason}")
    check(
        "f0.1_direction",
        np.allclose(result.force, SYNTHETIC_FORCE, atol=1e-9),
        f"force {result.force} != {SYNTHETIC_FORCE}",
    )
    check(
        "f0.1_norm",
        abs(result.force_norm - 7.0) < 1e-9,
        f"norm {result.force_norm} != 7",
    )
    print("[PASS] f0.1 direction and norm", result.force.tolist(), result.force_norm)

    reverse = estimator.update(make_sample(0.002, tau=-SYNTHETIC_TAU))
    check(
        "f0.1_reverse",
        reverse.valid and np.allclose(reverse.force, -SYNTHETIC_FORCE, atol=1e-9),
        f"reverse force {reverse.force}",
    )
    print("[PASS] f0.1 reverse torque reverses force", reverse.force.tolist())

    degenerate_j = SYNTHETIC_J.copy()
    degenerate_j[2, :] = 0.0
    bad = estimator.update(make_sample(0.004, jacobian=degenerate_j))
    check(
        "f0.2_rank",
        not bad.valid and bad.reason == "jacobian_rank_deficient",
        f"valid={bad.valid} reason={bad.reason}",
    )
    check("f0.2_rank", bad.rank == 2, f"rank {bad.rank} != 2")
    check("f0.2_rank", np.allclose(bad.force, 0.0), f"force {bad.force} not empty")
    print("[PASS] f0.2 rank deficiency is rejected", bad.reason, "rank", bad.rank)

    out_of_order = estimator.update(make_sample(0.003))
    check(
        "f0.3_order",
        not out_of_order.valid and out_of_order.reason == "timestamp_non_monotonic",
        f"valid={out_of_order.valid} reason={out_of_order.reason}",
    )
    resumed = estimator.update(make_sample(0.006))
    check("f0.3_resume", resumed.valid, f"expected valid after reset, got {resumed.reason}")
    gap = estimator.update(make_sample(0.500))
    check(
        "f0.3_gap",
        not gap.valid and gap.reason == "timestamp_gap",
        f"valid={gap.valid} reason={gap.reason}",
    )
    print("[PASS] f0.3 timestamp order/gap reset history")

    right = ForceEstimator(config)
    left = ForceEstimator(EstimatorConfig(joint_names=JOINTS, side="left"))
    left.update(make_sample(0.0, jacobian=degenerate_j, side="left"))
    right_result = right.update(make_sample(0.0))
    check("f0.4_isolation", right_result.valid, "right estimator affected by left")
    print("[PASS] f0.4 left/right estimators are isolated")

    bad_names = ("elbow",) + JOINTS[1:]
    try:
        right.update(make_sample(0.002, joint_names=bad_names))
    except JointOrderError:
        print("[PASS] f0.4 wrong joint order raises JointOrderError")
    else:
        raise AssertionError("f0.4_joint_order: expected JointOrderError")

    missing = make_sample(0.004)
    missing.tau = missing.tau.copy()
    missing.tau[0] = np.nan
    nonfinite = right.update(missing)
    check(
        "f0.4_nonfinite",
        not nonfinite.valid and nonfinite.reason == "non_finite_input",
        f"valid={nonfinite.valid} reason={nonfinite.reason}",
    )
    print("[PASS] f0.4 non-finite input returns invalid with reason")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", default="synthetic", choices=["synthetic", "all"])
    args = parser.parse_args(argv)
    try:
        if args.case in ("synthetic", "all"):
            run_synthetic()
    except AssertionError as exc:
        print(f"RESULT FAIL {exc}")
        return 1
    print("RESULT PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
