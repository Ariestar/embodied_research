"""Check MuJoCo 3.3.7, the G1 model, RNEA, and the TCP Jacobian."""

import mujoco
import numpy as np

from sim.model import TCP_NAME, load_g1

RIGHT_ARM = (
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)


def main() -> int:
    model = load_g1()
    data = mujoco.MjData(model)
    key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "stand")
    if key >= 0:
        mujoco.mj_resetDataKeyframe(model, data, key)
    mujoco.mj_forward(model, data)

    joint_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in RIGHT_ARM]
    if min(joint_ids) < 0:
        raise RuntimeError("right arm joints missing from model")
    dof = [model.jnt_dofadr[j] for j in joint_ids]
    qpos = [model.jnt_qposadr[j] for j in joint_ids]
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, TCP_NAME)
    if site < 0:
        raise RuntimeError(f"site {TCP_NAME} missing")

    bias = np.zeros(model.nv)
    mujoco.mj_rne(model, data, 0, bias)
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jacp, jacr, site)

    print(f"mujoco {mujoco.__version__}")
    print(f"nq={model.nq} nv={model.nv} nu={model.nu} timestep={model.opt.timestep}")
    print("right arm qpos:", dict(zip(RIGHT_ARM, qpos)))
    print("right arm dof:", dict(zip(RIGHT_ARM, dof)))
    print("tcp site id:", site, "world pos:", np.round(data.site_xpos[site], 6).tolist())
    print("gravity/bias torque:", np.round(bias[dof], 6).tolist())
    print("tcp translational jacobian:\n", np.round(jacp[:, dof], 6))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
