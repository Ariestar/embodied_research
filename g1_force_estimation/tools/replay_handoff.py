"""Replay handoff truth through the TCP projection.

For each contact frame, rebuild tau_ext = J.T @ force_truth and check that the
projection returns the same 3-D force. This validates the joint order, TCP
Jacobian convention, and force sign without any learned model.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from force_estimator import project_torque_to_force


def replay(run: str, root: Path) -> int:
    inputs = np.load(root / "inputs" / run / "proprio.npz", allow_pickle=False)
    with (root / "evaluation" / run / "metadata.json").open(encoding="utf-8") as f:
        metadata = json.load(f)
    with (root / "evaluation" / run / "truth.jsonl").open(encoding="utf-8") as f:
        truth = [json.loads(line) for line in f]

    forces = np.array([row["force_world"] for row in truth])
    jacobians = inputs["jacobian"]
    if forces.shape != (jacobians.shape[0], 3):
        raise ValueError(f"{run}: truth/input length mismatch")
    if str(inputs["run_id"]) != metadata["run_id"]:
        raise ValueError(f"{run}: run_id mismatch")

    contact = np.linalg.norm(forces, axis=1) > 1e-9
    if not contact.any():
        print(f"{run}: no contact frames, skip")
        return 0
    errors = []
    for i in np.flatnonzero(contact):
        force, _ = project_torque_to_force(jacobians[i], jacobians[i].T @ forces[i])
        errors.append(float(np.linalg.norm(force - forces[i])))
    print(
        f"{run}: {contact.sum()} contact frames, "
        f"max projection error {max(errors):.3e} N"
    )
    return 0 if max(errors) < 1e-8 else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handoff", type=Path, default=Path("handoff"))
    args = parser.parse_args()
    status = 0
    for run in ("r01", "r02"):
        status |= replay(run, args.handoff)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
