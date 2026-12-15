"""Fetch only unitree_g1 from mujoco_menagerie (sparse checkout)."""

import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TARGET = PROJECT_ROOT / "third_party" / "mujoco_menagerie"
REPO = "https://github.com/google-deepmind/mujoco_menagerie.git"


def main() -> int:
    if not TARGET.exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", REPO, str(TARGET)],
            check=True,
        )
    subprocess.run(
        ["git", "-C", str(TARGET), "sparse-checkout", "set", "unitree_g1"],
        check=True,
    )
    model = TARGET / "unitree_g1" / "g1_with_hands.xml"
    if not model.exists():
        raise FileNotFoundError(model)
    print(model)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
