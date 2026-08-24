"""Run a trained SAC model and save the trajectory it produces."""

import argparse
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC

from sac_ur5e.env import UR5eSingleArmEnv


def rollout_model(
    model_path: Path,
    output_path: Path,
    xml_path: str | None = None,
    episodes: int = 1,
    deterministic: bool = True,
    render: bool = False,
    realtime: bool = False,
) -> None:
    if episodes <= 0:
        raise ValueError("episodes must be positive")

    if xml_path is None:
        bundled_xml = Path("universal_robots_ur5e/scene.xml")
        if bundled_xml.exists():
            xml_path = str(bundled_xml)

    env = UR5eSingleArmEnv(xml_path=xml_path, render_mode="human" if render else None)
    model = SAC.load(model_path, env=env, device="cpu")

    observations = []
    actions = []
    rewards = []
    ee_positions = []
    joint_targets = []
    cup_positions = []
    grasped = []
    placed = []
    contacts = []
    collisions = []
    episode_ends = []

    for episode in range(episodes):
        observation, _ = env.reset()
        done = False
        episode_steps = 0
        episode_reward = 0.0

        while not done:
            action, _ = model.predict(observation, deterministic=deterministic)
            action = np.asarray(action, dtype=np.float32)
            next_observation, reward, terminated, truncated, info = env.step(action)

            observations.append(observation)
            actions.append(action)
            rewards.append(reward)
            ee_positions.append(info["ee_pos"])
            joint_targets.append(info["joint_target"])
            cup_positions.append(info["cup_pos"])
            grasped.append(info["grasped"])
            placed.append(info["placed"])
            contacts.append(info["contact"])
            collisions.append(info["collision"])

            observation = next_observation
            done = terminated or truncated
            episode_steps += 1
            episode_reward += reward

            if render:
                env.render()
            if realtime:
                import time
                time.sleep(0.01)

        episode_ends.append(len(actions))
        print(
            f"Episode {episode + 1}/{episodes}: steps={episode_steps}, "
            f"reward={episode_reward:.3f}, placed={placed[-1]}"
        )

    np.savez_compressed(
        output_path,
        observations=np.asarray(observations, dtype=np.float32),
        actions=np.asarray(actions, dtype=np.float32),
        rewards=np.asarray(rewards, dtype=np.float32),
        ee_positions=np.asarray(ee_positions, dtype=np.float32),
        joint_targets=np.asarray(joint_targets, dtype=np.float32),
        cup_positions=np.asarray(cup_positions, dtype=np.float32),
        grasped=np.asarray(grasped, dtype=np.bool_),
        placed=np.asarray(placed, dtype=np.bool_),
        contacts=np.asarray(contacts, dtype=np.bool_),
        collisions=np.asarray(collisions, dtype=np.bool_),
        episode_ends=np.asarray(episode_ends, dtype=np.int64),
    )
    print(f"Saved model rollout to {output_path}")
    env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Roll out a trained SAC model in MuJoCo.")
    parser.add_argument("--model", default="models/sac_ur5e_single_arm.zip")
    parser.add_argument("--output", default="data/model_rollout.npz")
    parser.add_argument("--xml-path", default=None)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--stochastic", action="store_true")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--realtime", action="store_true")
    args = parser.parse_args()
    rollout_model(
        Path(args.model),
        Path(args.output),
        args.xml_path,
        args.episodes,
        not args.stochastic,
        args.render,
        args.realtime,
    )


if __name__ == "__main__":
    main()
