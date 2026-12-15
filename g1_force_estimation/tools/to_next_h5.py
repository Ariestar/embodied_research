"""Convert flat recorder HDF5 to the official NEXT H5 schema.

Output layout:
    ep_0000/joint_pos/{data,timestamps}
    ep_0000/joint_vel/{data,timestamps}
    ep_0000/joint_cmd/{data,timestamps}
    ep_0000/measured_joint_torque/{data,timestamps}
"""

import argparse
from pathlib import Path

import h5py
import numpy as np

KEY_MAP = {
    "q": "joint_pos",
    "dq": "joint_vel",
    "q_cmd": "joint_cmd",
    "tau": "measured_joint_torque",
}


def convert(source: Path, output: Path, target_hz: float | None) -> None:
    with h5py.File(source, "r") as src:
        timestamp = np.asarray(src["timestamp"], dtype=np.float64)
        arrays = {dst: np.asarray(src[src_key]) for src_key, dst in KEY_MAP.items()}
        source_hz = float(src.attrs.get("control_hz", 1.0 / np.median(np.diff(timestamp))))

    stride = 1
    if target_hz is not None:
        ratio = source_hz / target_hz
        stride = int(round(ratio))
        if stride < 1 or abs(ratio - stride) > 1e-6:
            raise ValueError(
                f"cannot decimate {source_hz:.1f} Hz to {target_hz:.1f} Hz exactly"
            )

    output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output, "w") as dst:
        dst.attrs["schema"] = "factr2_next_h5_v1"
        dst.attrs["session_name"] = source.stem
        episode = dst.create_group("ep_0000")
        stamps = np.round(timestamp[::stride] * 1e9).astype(np.int64)
        for name, data in arrays.items():
            group = episode.create_group(name)
            group.create_dataset("data", data=data[::stride].astype(np.float32))
            group.create_dataset("timestamps", data=stamps)
    print(
        f"{output}: {len(stamps)} frames at {source_hz / stride:.1f} Hz, "
        f"{len(arrays)} keys"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target-hz", type=float, default=100.0)
    args = parser.parse_args()
    convert(args.input, args.output, args.target_hz)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
