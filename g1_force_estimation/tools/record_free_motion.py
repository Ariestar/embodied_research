"""Record contact-free right-arm data for NEXT / LETS.

Example:
    python -m tools.record_free_motion --duration 10 --seed 0
"""

import argparse
from pathlib import Path

from sim.record import RecordConfig, record_free_motion


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/free/free_00.h5"))
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--control-hz", type=float, default=500.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--amplitude-scale", type=float, default=0.5)
    args = parser.parse_args()
    info = record_free_motion(
        args.output,
        RecordConfig(
            duration_s=args.duration,
            control_hz=args.control_hz,
            seed=args.seed,
            amplitude_scale=args.amplitude_scale,
        ),
    )
    print(info)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
