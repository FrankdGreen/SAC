# SAC_ur5e

This project implements a single-arm UR5e trajectory planning policy trained with Soft Actor-Critic (SAC) in MuJoCo. The policy acts in end-effector position space and the environment converts actions to joint targets with damped-least-squares inverse kinematics.

## Standard scene

The default configuration uses the standard MuJoCo Menagerie UR5e model:

- `~/mujoco_menagerie/universal_robots_ur5e/ur5e.xml`
- or `MUJOCO_MENAGERIE_PATH=/path/to/mujoco_menagerie`

If you already extracted the uploaded zip into another folder, simply set:

```bash
set MUJOCO_MENAGERIE_PATH=C:\path\to\your\mujoco_menagerie
```

or edit the XML path in `sac_ur5e/env.py`.

## Quick start

```bash
cd SAC_ur5e
python -m pip install -r requirements.txt
python train.py
```

## Project structure

```text
SAC_ur5e/
  README.md
  requirements.txt
  train.py
  sac_ur5e/
    __init__.py
    env.py
    train.py
```

## Algorithm

- Policy: SAC from Stable-Baselines3
- Expert trajectories are not used by SAC training
- Four-dimensional actions: end-effector position increment plus grasp/release command
- Actions are converted to six joint targets by IK
- Task reward: approach cup -> contact and grasp -> carry -> place on blue mat
- Single-arm UR5e control in MuJoCo

## Notes

This is designed as a clean base for UR5e trajectory planning research and can be upgraded with grasping objects, contact rewards, task-space control, or curriculum learning.

## Expert demonstration

The configured task is a single-arm reaching task: move the end-effector from the home joint pose to `[0.45, 0.10, 0.30]` and enter the 5 cm goal radius. The deterministic demonstration records TCP pose and velocity while using damped-least-squares position IK to produce the corresponding joint trajectory.

Generate the demonstration with:

```bash
python generate_expert.py --xml-path universal_robots_ur5e/ur5e.xml --output data/expert_reach.npz --steps 300
```

The output NPZ contains `observations`, `actions`, `rewards`, `next_observations`, `dones`, `ee_positions`, and `joint_positions`. The actions are three-dimensional end-effector position increments.

Generate the TCP demonstration files with:

```bash
python generate_similar_expert.py --xml-path universal_robots_ur5e/scene.xml --output-dir data/similar_expert --steps 500
```

SAC training uses only the task state and does not load the expert files. The expert files are available separately for visualization and comparison.
`data/similar_expert/expert_demo.npy` stores 6 TCP pose values followed by 6 TCP velocity values. `expert_qpos.npy` stores the six joint positions obtained by IK.

Run a trained SAC model and export its trajectory:

```bash
python rollout_model.py --model models/sac_ur5e_single_arm.zip --output data/model_rollout.npz --episodes 1
```

The rollout file contains SAC actions, TCP positions, IK joint targets, cup positions, rewards, grasp state, placement state, contacts, and collisions.

Replay a saved trajectory in MuJoCo:

```bash
python replay_trajectory.py data/expert_reach.npz --xml-path universal_robots_ur5e/ur5e.xml --render --realtime
```

Omit `--render` to run a headless replay and print the initial and final end-effector distances.
