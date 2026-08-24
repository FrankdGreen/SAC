"""Generate expert files with the same basic layout as the supplied demo."""

import argparse
from pathlib import Path

import mujoco
import numpy as np

from generate_expert import DEFAULT_TARGET, HOME_QPOS
from sac_ur5e.env import UR5eSingleArmEnv

RED_MAT_CENTER = np.array([-0.30, -0.15], dtype=np.float64)
BLUE_MAT_CENTER = np.array([0.45, 0.35], dtype=np.float64)
CUP_INITIAL_Z = 0.115
CUP_TCP_OFFSET = np.array([0.0, 0.0, 0.105], dtype=np.float64)
ALLOWED_CUP_CONTACT_BODIES = {"red_mat", "blue_mat", "world", "wrist_3_link"}


def rotation_matrix_to_rotvec(rotation: np.ndarray) -> np.ndarray:
    trace = float(np.trace(rotation))
    angle = np.arccos(np.clip((trace - 1.0) * 0.5, -1.0, 1.0))
    if angle < 1e-8:
        return np.zeros(3, dtype=np.float32)
    axis = np.array(
        [rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0], rotation[1, 0] - rotation[0, 1]],
        dtype=np.float64,
    )
    axis /= 2.0 * np.sin(angle)
    return (axis * angle).astype(np.float32)


def generate_similar_expert(xml_path: str, output_dir: Path, steps: int = 500) -> None:
    """Save a staged TCP pick-and-place demonstration and its IK joint trajectory."""
    if steps <= 0:
        raise ValueError("steps must be positive")

    env = UR5eSingleArmEnv(xml_path=xml_path)
    cup_joint_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "cup_freejoint")
    if cup_joint_id < 0:
        raise RuntimeError("The scene must contain the cup_freejoint joint.")
    cup_qpos_adr = env.model.jnt_qposadr[cup_joint_id]
    cup_geom_ids = {
        mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "cup_body"),
        mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "cup_rim"),
    }
    env.reset()
    env.data.qpos[:6] = HOME_QPOS
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)
    start_pos = env._get_ee_pos().copy()
    cup_position = np.array([*RED_MAT_CENTER, CUP_INITIAL_Z], dtype=np.float64)
    pre_grasp = np.array([*RED_MAT_CENTER, 0.30], dtype=np.float64)
    grasp = np.array([*RED_MAT_CENTER, 0.22], dtype=np.float64)
    lift = np.array([*RED_MAT_CENTER, 0.80], dtype=np.float64)
    side_waypoint = np.array([-0.55, 0.35, 0.80], dtype=np.float64)
    above_blue = np.array([*BLUE_MAT_CENTER, 0.80], dtype=np.float64)
    place = np.array([*BLUE_MAT_CENTER, 0.22], dtype=np.float64)
    segments = [
        (start_pos, pre_grasp, 80, False),
        (pre_grasp, grasp, 30, False),
        (grasp, lift, 40, True),
        (lift, side_waypoint, 80, True),
        (side_waypoint, above_blue, 100, True),
        (above_blue, place, 40, True),
        (place, place, 30, False),
        (place, place, max(1, steps - 400), False),
    ]
    if sum(segment[2] for segment in segments) != steps:
        raise ValueError("Pick-and-place segment lengths must add up to steps.")

    site_id = env._ee_site_id
    tcp_trajectory = np.empty((steps, 6), dtype=np.float32)
    joint_trajectory = np.empty((steps, 6), dtype=np.float32)
    cup_trajectory = np.empty((steps, 3), dtype=np.float32)
    grasped = False

    index = 0
    for segment_start, segment_end, segment_steps, carrying in segments:
        for segment_index in range(segment_steps):
            progress = (segment_index + 1) / segment_steps
            desired_pos = segment_start + progress * (segment_end - segment_start)
            if carrying and not grasped:
                raise RuntimeError(
                    f"The cup was not contacted by the end-effector before frame {index}."
                )
            if carrying and grasped:
                cup_position = desired_pos - CUP_TCP_OFFSET
                env.data.qpos[cup_qpos_adr:cup_qpos_adr + 3] = cup_position
            env.data.qpos[cup_qpos_adr + 3:cup_qpos_adr + 7] = np.array([1.0, 0.0, 0.0, 0.0])
            env.data.qvel[cup_qpos_adr:cup_qpos_adr + 6] = 0.0
            env.data.qpos[:6] = env.inverse_kinematics(desired_pos)
            mujoco.mj_forward(env.model, env.data)
            if not grasped and env.cup_contact_with_ee():
                grasped = True
            for contact in env.data.contact[:env.data.ncon]:
                if contact.geom1 not in cup_geom_ids and contact.geom2 not in cup_geom_ids:
                    continue
                other_geom = contact.geom2 if contact.geom1 in cup_geom_ids else contact.geom1
                other_body = env.model.geom_bodyid[other_geom]
                other_body_name = mujoco.mj_id2name(
                    env.model, mujoco.mjtObj.mjOBJ_BODY, int(other_body)
                ) or ""
                if other_body_name not in ALLOWED_CUP_CONTACT_BODIES:
                    raise RuntimeError(
                        "Cup collision outside the end-effector at "
                        f"trajectory frame {index} with body {other_body_name}."
                    )
            tcp_trajectory[index, :3] = env.data.site_xpos[site_id].astype(np.float32)
            tcp_trajectory[index, 3:] = rotation_matrix_to_rotvec(
                env.data.site_xmat[site_id].reshape(3, 3)
            )
            cup_trajectory[index] = cup_position.astype(np.float32)
            joint_trajectory[index] = env.data.qpos[:6].astype(np.float32)
            index += 1

    tcp_velocity = np.zeros_like(tcp_trajectory)
    if steps > 1:
        tcp_velocity[1:] = np.diff(tcp_trajectory, axis=0)
    demo = np.concatenate([tcp_trajectory, tcp_velocity], axis=1)
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(output_dir / "expert_demo.npy", demo)
    np.save(output_dir / "expert_qpos.npy", joint_trajectory)
    np.save(output_dir / "expert_cup.npy", cup_trajectory)
    np.savez_compressed(
        output_dir / "expert_initial_state.npz",
        qpos=HOME_QPOS.astype(np.float32),
        qvel=np.zeros(6, dtype=np.float32),
        expert_tcp0=demo[0].astype(np.float32),
        red_mat_center=RED_MAT_CENTER.astype(np.float32),
        blue_mat_center=BLUE_MAT_CENTER.astype(np.float32),
        cup_initial_position=np.array([*RED_MAT_CENTER, CUP_INITIAL_Z], dtype=np.float32),
    )

    env.close()
    print(f"Saved expert_demo.npy TCP pose+velocity: {demo.shape}")
    print(f"Saved expert_qpos.npy IK joint positions: {joint_trajectory.shape}")
    print(f"Saved expert_cup.npy cup positions: {cup_trajectory.shape}")
    print(f"Saved expert_initial_state.npz: qpos {HOME_QPOS.shape}, TCP {demo[0].shape}")
    print(f"Red mat: {RED_MAT_CENTER.tolist()}, blue mat: {BLUE_MAT_CENTER.tolist()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a 500-step UR5e expert dataset.")
    parser.add_argument(
        "--xml-path",
        default="universal_robots_ur5e/scene.xml",
        help="MuJoCo scene XML path.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/similar_expert",
        help="Directory for the three expert files.",
    )
    parser.add_argument("--steps", type=int, default=500, help="Number of trajectory samples.")
    args = parser.parse_args()
    generate_similar_expert(args.xml_path, Path(args.output_dir), args.steps)


if __name__ == "__main__":
    main()