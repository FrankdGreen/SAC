"""Generate a deterministic expert demonstration for the UR5e reach task."""

import argparse
from pathlib import Path

import mujoco
import numpy as np

from sac_ur5e.env import UR5eSingleArmEnv


DEFAULT_TARGET = np.array([0.45, 0.10, 0.30], dtype=np.float64)
HOME_QPOS = np.array([0.09319, -1.65091, 2.08823, -1.15862, -1.69686, 0.0], dtype=np.float64)


def find_ee_site(model: mujoco.MjModel) -> int:
    for index in range(model.nsite):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SITE, index) or ""
        name = name.lower()
        if "ee" in name or "tool" in name or "gripper" in name or "attachment" in name:
            return index
    raise RuntimeError("Could not find an end-effector site in the MuJoCo model.")


def solve_position_ik(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    site_id: int,
    target: np.ndarray,
    iterations: int = 300,
) -> np.ndarray:
    """Solve position-only IK with damped least squares."""
    jacobian = np.zeros((3, model.nv), dtype=np.float64)
    damping = 0.05

    for _ in range(iterations):
        mujoco.mj_forward(model, data)
        error = target - data.site_xpos[site_id]
        if np.linalg.norm(error) < 1e-4:
            break

        mujoco.mj_jacSite(model, data, jacobian, None, site_id)
        jacobian = jacobian[:, :6]
        update = jacobian.T @ np.linalg.solve(
            jacobian @ jacobian.T + damping**2 * np.eye(3), error
        )
        data.qpos[:6] += np.clip(update, -0.08, 0.08)

        joint_range = model.jnt_range[:6]
        data.qpos[:6] = np.clip(data.qpos[:6], joint_range[:, 0], joint_range[:, 1])

    mujoco.mj_forward(model, data)
    final_error = np.linalg.norm(target - data.site_xpos[site_id])
    if final_error > 0.01:
        raise RuntimeError(f"IK did not reach the target; final position error is {final_error:.4f} m.")
    return data.qpos[:6].copy()


def generate_demo(xml_path: str | None, output_path: Path, steps: int) -> None:
    env = UR5eSingleArmEnv(xml_path=xml_path)
    env._target = DEFAULT_TARGET.astype(np.float32)

    observations = []
    actions = []
    rewards = []
    next_observations = []
    dones = []
    ee_positions = []
    joint_positions = []

    observation, _ = env.reset()
    start_pos = env._get_ee_pos().copy()
    transition_steps = max(1, int(steps * 0.65))
    for step in range(steps):
        progress = min((step + 1) / transition_steps, 1.0)
        desired_pos = start_pos + progress * (DEFAULT_TARGET - start_pos)
        action = np.clip(
            (desired_pos - env._get_ee_pos()) / env._max_ee_step,
            -1.0,
            1.0,
        ).astype(np.float32)
        next_observation, reward, terminated, truncated, info = env.step(action)

        observations.append(observation)
        actions.append(action)
        rewards.append(reward)
        next_observations.append(next_observation)
        dones.append(terminated or truncated)
        ee_positions.append(info["ee_pos"])
        joint_positions.append(env.data.qpos[:6].copy())
        observation = next_observation

        if terminated or truncated:
            break

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        observations=np.asarray(observations, dtype=np.float32),
        actions=np.asarray(actions, dtype=np.float32),
        rewards=np.asarray(rewards, dtype=np.float32),
        next_observations=np.asarray(next_observations, dtype=np.float32),
        dones=np.asarray(dones, dtype=np.bool_),
        ee_positions=np.asarray(ee_positions, dtype=np.float32),
        joint_positions=np.asarray(joint_positions, dtype=np.float32),
        target=DEFAULT_TARGET.astype(np.float32),
    )

    final_distance = float(np.linalg.norm(ee_positions[-1] - DEFAULT_TARGET))
    print(f"Saved {len(actions)} expert transitions to {output_path}")
    print(f"Target: {DEFAULT_TARGET.tolist()}")
    print(f"Final end-effector distance: {final_distance:.4f} m")
    env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a UR5e expert reach demonstration.")
    parser.add_argument("--xml-path", default=None, help="Optional path to the UR5e MuJoCo XML.")
    parser.add_argument("--output", default="data/expert_reach.npz", help="Output .npz path.")
    parser.add_argument("--steps", type=int, default=120, help="Number of transitions in the demonstration.")
    args = parser.parse_args()
    generate_demo(args.xml_path, Path(args.output), args.steps)


if __name__ == "__main__":
    main()