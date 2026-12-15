import numpy as np
J = np.array([[0.2, 0,   0,   0.1, 0,   0,   0.1],
              [0,   0.2, 0,   0,   0.1, 0,   0.1],
              [0,   0,   0.2, 0,   0,   0.1, 0.1]])
tau_ext = np.array([0.4, -0.6, 1.2, 0.2, -0.3, 0.6, 0.5])
force = np.linalg.lstsq(J.T, tau_ext, rcond=None)[0]
assert np.max(np.abs(force - [2, -3, 6])) < 1e-6
print(force, np.linalg.norm(force))
