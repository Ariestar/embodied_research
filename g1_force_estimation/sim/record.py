"""Generate contact-free right-arm trajectories for NEXT / LETS training."""

from dataclasses import dataclass
from pathlib import Path

import h5py
import mujoco
import numpy as np

from .model import TCP_NAME, load_g1

RIGHT_ARM = (
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)
HANDOFF_INITIAL_Q = np.array(
    [-0.6299313, -0.26320034, 0.01532352, 0.46194488, 0.32063593, 0.15925831, -1.55351661]
)
FIXED_ANGLES = {
    "left_shoulder_pitch_joint": 0.2,
    "left_shoulder_roll_joint": 0.2,
    "left_elbow_joint": 1.28,
    "right_hand_thumb_0_joint": -0.9,
    "right_hand_thumb_1_joint": -0.9,
    "right_hand_thumb_2_joint": -1.5,
}


@dataclass(frozen=True)
class RecordConfig:
    duration_s: float = 10.0
    control_hz: float = 500.0
    seed: int = 0
    amplitude_scale: float = 0.5
    ramp_s: float = 1.0


def _smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _joint_ids(model: mujoco.MjModel, names: tuple[str, ...]) -> list[int]:
    ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in names]
    if min(ids) < 0:
        raise RuntimeError(f"missing joints: {names}")
    return ids


def record_free_motion(output: Path, config: RecordConfig) -> dict:
    rng = np.random.default_rng(config.seed)
    model = load_g1(fixed_base=True, disable_hand_collisions=True)
    data = mujoco.MjData(model)
    model.opt.timestep = 0.002
    steps_per_tick = max(1, int(round(1.0 / (config.control_hz * model.opt.timestep))))
    control_dt = steps_per_tick * model.opt.timestep

    arm_joints = _joint_ids(model, RIGHT_ARM)
    arm_qpos = np.array([model.jnt_qposadr[j] for j in arm_joints])
    arm_dof = np.array([model.jnt_dofadr[j] for j in arm_joints])
    arm_act = np.array(
        [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in RIGHT_ARM]
    )
    if min(arm_act) < 0:
        raise RuntimeError("missing right arm actuators")

    data.qpos[:] = 0.0
    for name, value in FIXED_ANGLES.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid >= 0:
            data.qpos[model.jnt_qposadr[jid]] = value
    data.qpos[arm_qpos] = HANDOFF_INITIAL_Q
    for actuator in range(model.nu):
        joint = model.actuator_trnid[actuator, 0]
        data.ctrl[actuator] = data.qpos[model.jnt_qposadr[joint]]
    mujoco.mj_forward(model, data)

    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, TCP_NAME)
    low = model.jnt_range[arm_joints, 0] + 0.05
    high = model.jnt_range[arm_joints, 1] - 0.05
    amplitude = config.amplitude_scale * np.minimum((high - low) / 2.0, 0.6)

    n_ticks = int(config.duration_s / control_dt)
    frequencies = rng.uniform(0.05, 0.45, size=(7, 3))
    phases = rng.uniform(0.0, 2.0 * np.pi, size=(7, 3))
    weights = np.array([1.0, 0.5, 0.25]) / 1.75

    keys = ("timestamp", "q", "dq", "qacc", "q_cmd", "tau", "tcp_pos", "jacobian")
    arrays = {k: [] for k in keys}
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))

    for tick in range(n_ticks):
        t = tick * control_dt
        ramp = _smoothstep(np.array(t / config.ramp_s))
        wave = np.sum(
            weights
            * np.sin(2.0 * np.pi * frequencies * t + phases),
            axis=1,
        )
        q_des = np.clip(HANDOFF_INITIAL_Q + ramp * amplitude * wave, low, high)
        data.ctrl[arm_act] = q_des
        for _ in range(steps_per_tick):
            mujoco.mj_step(model, data)
        if data.ncon:
            raise RuntimeError(f"unexpected contact at t={t:.3f}s: {data.ncon} pairs")
        mujoco.mj_forward(model, data)
        mujoco.mj_jacSite(model, data, jacp, jacr, site)

        arrays["timestamp"].append(data.time)
        arrays["q"].append(data.qpos[arm_qpos].copy())
        arrays["dq"].append(data.qvel[arm_dof].copy())
        arrays["qacc"].append(data.qacc[arm_dof].copy())
        arrays["q_cmd"].append(q_des.copy())
        arrays["tau"].append(data.qfrc_actuator[arm_dof].copy())
        arrays["tcp_pos"].append(data.site_xpos[site].copy())
        arrays["jacobian"].append(jacp[:, arm_dof].copy())

    output.parent.mkdir(parents=True, exist_ok=True)
    run_id = f"free_{config.seed:02d}"
    with h5py.File(output, "w") as f:
        for key, values in arrays.items():
            f.create_dataset(key, data=np.asarray(values))
        f.attrs["run_id"] = run_id
        f.attrs["side"] = "right"
        f.attrs["joint_names"] = np.asarray(RIGHT_ARM, dtype="S")
        f.attrs["mujoco_version"] = mujoco.__version__
        f.attrs["timestep"] = model.opt.timestep
        f.attrs["control_hz"] = 1.0 / control_dt
        f.attrs["seed"] = config.seed
        f.attrs["duration_s"] = config.duration_s

    return {
        "run_id": run_id,
        "output": str(output),
        "frames": n_ticks,
        "duration_s": n_ticks * control_dt,
        "control_hz": 1.0 / control_dt,
    }
