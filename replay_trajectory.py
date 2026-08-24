"""Replay a saved UR5e trajectory in MuJoCo."""

import argparse
import time
from pathlib import Path

import mujoco
import numpy as np

from sac_ur5e.env import UR5eSingleArmEnv


def replay_trajectory(
    trajectory_path: Path,
    xml_path: str | None = None,
    render: bool = False,
    realtime: bool = False,
) -> None:
    data = np.load(trajectory_path)
    if xml_path is None:
        bundled_xml = Path("universal_robots_ur5e/scene.xml")
        if bundled_xml.exists():
            xml_path = str(bundled_xml)
    env = UR5eSingleArmEnv(xml_path=xml_path, render_mode="human" if render else None)
    observation, _ = env.reset()
    del observation
    cup_path = trajectory_path.with_name("expert_cup.npy")
    cup_trajectory = np.asarray(np.load(cup_path), dtype=np.float32) if cup_path.exists() else None
    cup_joint_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_JOINT, "cup_freejoint")
    cup_qpos_adr = env.model.jnt_qposadr[cup_joint_id] if cup_joint_id >= 0 else None

    distances = []
    if trajectory_path.suffix.lower() == ".npy":
        demo = np.asarray(data, dtype=np.float32)
        if demo.ndim != 2 or demo.shape[1] < 12:
            raise ValueError(
                f"{trajectory_path} must have shape (steps, 12) with TCP pose and velocity columns; "
                f"got {demo.shape}."
            )
        tcp_positions = demo[:, :3]
        transitions = len(tcp_positions)
        if cup_trajectory is not None and len(cup_trajectory) != transitions:
            raise ValueError("expert_cup.npy must have the same number of steps as expert_demo.npy.")

        for index, tcp_pos in enumerate(tcp_positions):
            position_action = np.clip(
                (tcp_pos - env._get_ee_pos()) / env._max_ee_step,
                -1.0,
                1.0,
            )
            if cup_trajectory is not None:
                cup_target = np.array([0.45, 0.35, 0.115], dtype=np.float32)
                grasp_command = -1.0 if np.linalg.norm(cup_trajectory[index] - cup_target) < 0.06 else 1.0
            else:
                grasp_command = 1.0
            action = np.concatenate(
                [position_action, np.array([grasp_command], dtype=np.float32)]
            ).astype(np.float32)
            _, _, _, _, info = env.step(action)
            if cup_trajectory is not None and cup_qpos_adr is not None:
                env.data.qpos[cup_qpos_adr:cup_qpos_adr + 3] = cup_trajectory[index]
                env.data.qpos[cup_qpos_adr + 3:cup_qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]
                mujoco.mj_forward(env.model, env.data)
            distances.append(info["distance"])

            if render:
                env.render()
            if realtime:
                time.sleep(0.01)
    else:
        if "actions" not in data:
            raise KeyError(f"{trajectory_path} does not contain an 'actions' array.")

        actions = np.asarray(data["actions"], dtype=np.float32)
        transitions = len(actions)
        for index, action in enumerate(actions):
            _, _, terminated, truncated, info = env.step(action)
            distances.append(info["distance"])

            if render:
                env.render()
            if realtime:
                time.sleep(0.01)

            if terminated or truncated:
                print(f"Replay ended at transition {index + 1}/{transitions}.")
                break

    if distances:
        print(f"Replayed transitions: {len(distances)}")
        print(f"Initial distance: {distances[0]:.4f} m")
        print(f"Final distance: {distances[-1]:.4f} m")
        print(f"Target: {env._target.tolist()}")
    if cup_trajectory is not None:
        print(f"Final cup position: {cup_trajectory[-1].tolist()}")
    env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay a saved UR5e trajectory in MuJoCo.")
    parser.add_argument(
        "trajectory",
        nargs="?",
        default="data/similar_expert/expert_demo.npy",
        help="Path to a TCP expert_demo.npy or an NPZ containing end-effector actions.",
    )
    parser.add_argument("--xml-path", default=None, help="Optional path to the UR5e MuJoCo XML.")
    parser.add_argument("--render", action="store_true", help="Open the MuJoCo viewer during replay.")
    parser.add_argument(
        "--realtime",
        action="store_true",
        help="Add a small delay between transitions when rendering.",
    )
    args = parser.parse_args()
    replay_trajectory(Path(args.trajectory), args.xml_path, args.render, args.realtime)


if __name__ == "__main__":
    main()