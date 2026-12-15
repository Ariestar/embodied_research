"""Fixed-base right-arm inverse dynamics via MuJoCo's RNEA."""

import mujoco
import numpy as np

from sim.model import load_g1
from sim.record import FIXED_ANGLES, RIGHT_ARM


class RneaRig:
    """Reusable MuJoCo state for per-frame right-arm inverse dynamics."""

    def __init__(self) -> None:
        self.model = load_g1(fixed_base=True, disable_hand_collisions=True)
        self.data = mujoco.MjData(self.model)
        joint_ids = [
            mujoco.mj_name2id(
                self.model, mujoco.mjtObj.mjOBJ_JOINT, name
            )
            for name in RIGHT_ARM
        ]
        if min(joint_ids) < 0:
            raise RuntimeError("right arm joints missing from G1 model")
        self.qpos_addr = np.array([self.model.jnt_qposadr[j] for j in joint_ids])
        self.dof_addr = np.array([self.model.jnt_dofadr[j] for j in joint_ids])
        self.fixed = []
        for name, value in FIXED_ANGLES.items():
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid >= 0:
                self.fixed.append((self.model.jnt_qposadr[jid], value))
        self.tau = np.zeros(self.model.nv)

    def inverse_dynamics(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        ddq: np.ndarray,
    ) -> np.ndarray:
        q = np.asarray(q, dtype=float)
        dq = np.asarray(dq, dtype=float)
        ddq = np.asarray(ddq, dtype=float)
        n = len(q)
        if q.shape != (n, 7) or dq.shape != (n, 7) or ddq.shape != (n, 7):
            raise ValueError("q, dq, ddq must all have shape (N, 7)")
        out = np.empty((n, 7))
        data = self.data
        for i in range(n):
            data.qpos[:] = 0.0
            for addr, value in self.fixed:
                data.qpos[addr] = value
            data.qpos[self.qpos_addr] = q[i]
            data.qvel[:] = 0.0
            data.qvel[self.dof_addr] = dq[i]
            mujoco.mj_fwdPosition(self.model, data)
            data.qacc[:] = 0.0
            data.qacc[self.dof_addr] = ddq[i]
            self.tau[:] = 0.0
            mujoco.mj_rne(self.model, data, 1, self.tau)
            out[i] = self.tau[self.dof_addr]
        return out
