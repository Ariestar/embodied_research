"""Load the public Unitree G1 model and attach the handoff TCP site."""

from pathlib import Path

import mujoco

PROJECT_ROOT = Path(__file__).resolve().parents[1]
G1_XML = (
    PROJECT_ROOT
    / "third_party"
    / "mujoco_menagerie"
    / "unitree_g1"
    / "g1_with_hands.xml"
)

# From handoff inputs/*/model.json: right_palm_tcp on right_wrist_yaw_link.
TCP_NAME = "right_palm_tcp"
TCP_POS = (0.09, 0.015, -0.023)
TCP_QUAT = (0.7071067811865476, -0.7071067811865475, 0.0, 0.0)


def load_g1(
    with_tcp: bool = True,
    fixed_base: bool = False,
    disable_hand_collisions: bool = False,
) -> mujoco.MjModel:
    if not G1_XML.exists():
        raise FileNotFoundError(
            f"{G1_XML} is missing; run `python -m tools.fetch_g1_model` first"
        )
    spec = mujoco.MjSpec.from_file(str(G1_XML))
    if with_tcp:
        body = spec.body("right_wrist_yaw_link")
        site = body.add_site()
        site.name = TCP_NAME
        site.pos = list(TCP_POS)
        site.quat = list(TCP_QUAT)
    if fixed_base:
        spec.delete(spec.joint("floating_base_joint"))
        spec.delete(spec.key("stand"))
        spec.body("pelvis").pos = [0.0, 0.0, 0.79]
    if disable_hand_collisions:
        for body in spec.bodies:
            if "_hand_" not in body.name:
                continue
            for geom in body.geoms:
                geom.contype = 0
                geom.conaffinity = 0
    return spec.compile()
