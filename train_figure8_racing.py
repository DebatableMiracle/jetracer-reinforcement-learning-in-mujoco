"""
Vector Reinforcement Learning (PPO) for Figure-8 Racing on Waveshare JetRacer.

Trains a PPO agent on the Figure-8 circuit using:
- 36-ray RPLIDAR A1 rangefinder scan
- MPU9250 IMU (accel, gyro, attitude)
- Motor encoder RPMs and commanded steering

Key Features:
- Configurable robot control frequency (--control_freq, default 20 Hz, e.g. 50 Hz)
- Headless and GUI viewer mode (--gui launches passive 3D MuJoCo window)
- Pure -1.0 penalty per timestep: no early termination on fault (crashing or leaving track
  resets position back to start line while time/steps keep ticking).
- Lap completion termination: episode terminates cleanly when entire Figure-8 lap is finished.

Usage:
    # 1. Train PPO agent for 50,000 steps
    python3 train_figure8_racing.py --train --timesteps=50000

    # 2. Train with live 3D desktop GUI viewer enabled
    python3 train_figure8_racing.py --train --gui --timesteps=50000

    # 3. Train with Dual-Motor torque vectoring (3-DOF control) at 50 Hz
    python3 train_figure8_racing.py --train --control_freq=50 --action_mode=dual_motor

    # 4. Evaluate trained checkpoint in 3D GUI mode
    python3 train_figure8_racing.py --eval --gui --model_path=jetracer_figure8_ppo.zip

    # 5. Run random baseline benchmark
    python3 train_figure8_racing.py --random --steps=200
"""

from __future__ import annotations
import argparse
import os
import sys
import time

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback

# Local module import
rl_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.dirname(rl_dir)
if rl_dir not in sys.path:
    sys.path.insert(0, rl_dir)
if project_dir not in sys.path:
    sys.path.insert(0, project_dir)

try:
    from rl.figure8_racing_env import Figure8RacingEnv
except ImportError:
    from figure8_racing_env import Figure8RacingEnv


def make_env(args):
    """Create vector racing environment."""
    scene_xml = getattr(args, "scene_xml", None)
    return Figure8RacingEnv(
        scene_xml=scene_xml,
        action_mode=args.action_mode,
        control_freq=args.control_freq,
        frame_skip=args.frame_skip,
        penalty_per_step=args.penalty_per_step,
        reset_on_fault=args.reset_on_fault,
        out_of_bounds_dist=args.out_of_bounds_dist,
        use_shaping=args.use_shaping,
        max_episode_steps=args.max_steps,
        gui=args.gui,
    )


def train(args):
    print("\n" + "=" * 78)
    print(" 🏁 JETRACER FIGURE-8 VECTOR PPO TRAINING PIPELINE (LiDAR + IMU)")
    print("=" * 78)

    env = make_env(args)
    print(f"[*] Environment:         Figure8RacingEnv")
    print(f"[*] Action Mode:         {args.action_mode} ({env.action_space.shape[0]}-DOF continuous)")
    print(f"[*] Control Frequency:   {env.control_freq:.1f} Hz (dt={env.dt:.4f}s, frame_skip={env.frame_skip})")
    print(f"[*] Display Mode:        {'3D Desktop GUI Window' if args.gui else 'Headless offscreen'}")
    print(f"[*] Observation:         51-D continuous vector (36 LiDAR + Encoders + IMU)")
    print(f"[*] Reward Formulation:  -{args.penalty_per_step:.1f} per timestep (NO early termination; crash resets to start)")
    print(f"[*] RL Algorithm:        Proximal Policy Optimization (PPO)")
    print(f"[*] Target Timesteps:    {args.timesteps:,}")

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=args.lr,
        n_steps=args.n_steps,
        batch_size=args.batch_size,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.005,
        device="cpu",
        verbose=1,
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=max(args.timesteps // 5, 2000),
        save_path="./checkpoints_figure8_ppo/",
        name_prefix="jetracer_figure8_ppo",
    )

    print("\n[+] Starting PPO training loop...")
    t0 = time.time()
    try:
        model.learn(
            total_timesteps=args.timesteps,
            callback=checkpoint_callback,
            progress_bar=True,
        )
    except KeyboardInterrupt:
        print("\n[!] Training interrupted by user.")
    elapsed = time.time() - t0

    save_path = args.save_path
    model.save(save_path)
    print(f"\n[+] Training session finished in {elapsed:.1f}s ({args.timesteps / max(0.1, elapsed):.1f} steps/s)!")
    print(f"[+] Model checkpoint saved to: {save_path}")
    env.close()


def evaluate(args):
    model_path = args.model_path
    if not os.path.exists(model_path):
        print(f"[ERROR] Checkpoint '{model_path}' not found. Train first with --train.")
        sys.exit(1)

    print(f"\n[*] Loading trained PPO agent from: {model_path}")
    model = PPO.load(model_path)

    env = make_env(args)
    obs, info = env.reset(seed=42)

    sleep_time = (1.0 / env.control_freq) if args.gui else 0.0

    print(f"[*] Running {args.eval_episodes} evaluation episode(s) at {env.control_freq:.1f} Hz...")
    for ep in range(args.eval_episodes):
        ep_reward = 0.0
        steps = 0
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            steps += 1

            if sleep_time > 0:
                time.sleep(sleep_time)

            if terminated or truncated:
                reason = "LAP_SUCCESS" if info.get("lap_completed") else ("TIMEOUT" if truncated else "TERMINATED")
                print(f"  - Episode {ep + 1}: Return = {ep_reward:+6.2f} | Steps = {steps:4d} | Speed = {info['speed_m_s']:.2f} m/s | Faults = {info.get('fault_count', 0)} | Laps = {info.get('laps_completed', 0)} | End: {reason}")
                obs, info = env.reset()
                break

    env.close()


def random_baseline(args):
    print(f"\n[*] Running Random Baseline on Figure8RacingEnv (action_mode='{args.action_mode}')...")
    env = make_env(args)
    obs, info = env.reset(seed=42)

    sleep_time = (1.0 / env.control_freq) if args.gui else 0.0
    total_reward = 0.0
    episodes = 0
    ep_reward = 0.0

    for step in range(args.steps):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        ep_reward += reward
        total_reward += reward

        if sleep_time > 0:
            time.sleep(sleep_time)

        if (step + 1) % 50 == 0:
            print(f"  Step {step + 1:4d}: speed={info['speed_m_s']:.2f} m/s, cross_track={info['cross_track_error']:+.3f}m, faults={info.get('fault_count', 0)}, return={ep_reward:+.1f}")

        if terminated or truncated:
            episodes += 1
            obs, info = env.reset()
            ep_reward = 0.0

    print(f"\n[+] Random Baseline finished {args.steps} steps across {episodes} episode(s). Average return: {total_reward / max(1, episodes):.2f}")
    env.close()


def main():
    parser = argparse.ArgumentParser(description="JetRacer Vector PPO Reinforcement Learning")
    parser.add_argument("--scene_xml", type=str, default=None, help="Path to MuJoCo scene.xml (defaults to searching jetracer_mujoco/scene.xml)")
    parser.add_argument("--train", action="store_true", help="Train a PPO policy")
    parser.add_argument("--eval", action="store_true", help="Evaluate a trained checkpoint")
    parser.add_argument("--random", action="store_true", help="Run a random baseline agent")
    parser.add_argument("--gui", action="store_true", help="Launch live passive 3D MuJoCo desktop viewer window")
    parser.add_argument("--action_mode", choices=["unified", "dual_motor"], default="unified", help="Action mode: unified (2-DOF) or dual_motor (3-DOF)")
    parser.add_argument("--control_freq", type=float, default=10.0, help="Robot control frequency in Hz (default: 10.0 Hz = 10 steps/sec, dt=0.1s)")
    parser.add_argument("--frame_skip", type=int, default=None, help="Explicit physics sub-steps (overrides control_freq if given)")
    parser.add_argument("--timesteps", type=int, default=50000, help="Total training timesteps")
    parser.add_argument("--n_steps", type=int, default=512, help="PPO rollout buffer size per update")
    parser.add_argument("--batch_size", type=int, default=64, help="Minibatch size")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--penalty_per_step", type=float, default=1.0, help="Penalty per timestep (default: 1.0, yielding -1.0/step)")
    parser.add_argument("--reset_on_fault", action="store_true", default=True, help="Going out of bounds or crashing resets position to start without terminating (default: True)")
    parser.add_argument("--no_reset_on_fault", dest="reset_on_fault", action="store_false", help="Disable position reset on fault and terminate instead")
    parser.add_argument("--out_of_bounds_dist", type=float, default=0.55, help="Distance from centerline considered out of bounds (default: 0.55m)")
    parser.add_argument("--use_shaping", action="store_true", help="Enable dense shaping rewards (default: False for pure -1.0/step penalty)")
    parser.add_argument("--max_steps", type=int, default=1500, help="Max episode length before truncation")
    parser.add_argument("--save_path", type=str, default="jetracer_figure8_ppo.zip", help="Path to save trained policy checkpoint")
    parser.add_argument("--model_path", type=str, default="jetracer_figure8_ppo.zip", help="Path to checkpoint for evaluation")
    parser.add_argument("--eval_episodes", type=int, default=5, help="Number of evaluation episodes")
    parser.add_argument("--steps", type=int, default=200, help="Number of random steps to run")

    args = parser.parse_args()

    if args.train:
        train(args)
    elif args.eval:
        evaluate(args)
    elif args.random:
        random_baseline(args)
    else:
        print("No mode selected (--train, --eval, or --random). Running random baseline by default.")
        random_baseline(args)


if __name__ == "__main__":
    main()
