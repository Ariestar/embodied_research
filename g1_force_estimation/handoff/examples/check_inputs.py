from pathlib import Path
import numpy as np
paths = sorted(Path("inputs").glob("*/proprio.npz"))
assert len(paths) == 2
for path in paths:
    with np.load(path, allow_pickle=False) as p:
        assert p["tau"].shape == (1300, 7)
        assert p["jacobian"].shape == (1300, 3, 7)
        assert np.allclose(np.diff(p["timestamp"]), 0.002)
        print(path.parent.name, p["run_id"].item(), p["side"].item())
