"""
End-to-End Vision Reinforcement Learning with ResNet-18 & SAC for Waveshare JetRacer.

Trains a Soft Actor-Critic (SAC) agent on the Figure-8 circuit directly from:
- Front CSI Camera RGB imagery (Sony IMX219) encoded via ResNet-18
- Hardware proprioceptive telemetry (motor encoder RPMs, commanded steering, IMU accel/gyro/attitude)

Key Features:
- Configurable robot control frequency (--control_freq, default 20 Hz, e.g. 50 Hz)
- Headless and GUI viewer mode (--gui launches passive 3D MuJoCo window)
- Periodic GIF Evaluation Callback (evaluating and saving composite broadcast GIFs
  with 3D chase camera, front camera PiP inset, and live telemetry HUD every 1,000 steps
  up to 5,000 steps, then every 25,000 steps)
- Strict minimum-time objective: constant -1.0/s time penalty, zero positive rewards,
  -50 penalty on track departure/collision, and lap completion termination.

Usage:
    # 1. Train Vision SAC agent headless with periodic GIF recording
    python3 train_figure8_vision_sac.py --train --timesteps=50000

    # 2. Train with live 3D desktop GUI viewer enabled
    python3 train_figure8_vision_sac.py --train --gui --timesteps=50000

    # 3. Train at 50 Hz control rate with Dual-Motor torque vectoring
    python3 train_figure8_vision_sac.py --train --control_freq=50 --action_mode=dual_motor

    # 4. Evaluate trained checkpoint in 3D GUI mode
    python3 train_figure8_vision_sac.py --eval --gui --model_path=jetracer_vision_sac.zip

    # 5. Run random visual baseline benchmark in GUI
    python3 train_figure8_vision_sac.py --random --gui --steps=200
"""

from __future__ import annotations
import argparse
import faulthandler
import os
import sys
import time

faulthandler.enable()

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    import gym
    from gym import spaces

from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

# Local module import
rl_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.dirname(rl_dir)
if rl_dir not in sys.path:
    sys.path.insert(0, rl_dir)
if project_dir not in sys.path:
    sys.path.insert(0, project_dir)

try:
    from rl.figure8_vision_racing_env import Figure8VisionRacingEnv
    from rl.callbacks import Figure8GifRecorderCallback
except ImportError:
    from figure8_vision_racing_env import Figure8VisionRacingEnv
    from callbacks import Figure8GifRecorderCallback


class ResNet18CombinedExtractor(BaseFeaturesExtractor):
    """
    Multi-modal feature extractor combining ResNet-18 visual encoding
    with proprioceptive hardware telemetry and optional 360-deg RPLIDAR A1 rangefinder.
    """

    def __init__(self, observation_space: spaces.Dict, features_dim: int = 128):
        self.has_lidar = "lidar" in observation_space.spaces
        proprio_dim = observation_space.spaces["proprio"].shape[0]  # 11
        lidar_dim = observation_space.spaces["lidar"].shape[0] if self.has_lidar else 0
        total_dim = features_dim + proprio_dim + lidar_dim
        super().__init__(observation_space, features_dim=total_dim)

        # ResNet-18 Backbone
        # Use torchvision ResNet-18 (convolutional layers up to adaptive pooling)
        resnet = models.resnet18(weights=None)
        self.conv_backbone = nn.Sequential(*list(resnet.children())[:-1])

        # Projection head to features_dim
        self.visual_proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, features_dim),
            nn.LayerNorm(features_dim),
            nn.ReLU(),
        )

    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        # Visual stream: observations["image"] is (B, 3, H, W) uint8 in [0, 255]
        img = observations["image"].float() / 255.0
        visual_feats = self.visual_proj(self.conv_backbone(img))

        # Proprioceptive stream: (B, 11) float32
        proprio_feats = observations["proprio"].float()

        feature_list = [visual_feats, proprio_feats]
        if self.has_lidar and "lidar" in observations:
            feature_list.append(observations["lidar"].float())

        return torch.cat(feature_list, dim=1)


def make_env(args, force_headless: bool = False):
    """Create vision racing environment with configured control rate and display mode."""
    use_lidar = getattr(args, "use_lidar", True)
    gui_mode = getattr(args, "gui_mode", "both")
    scene_xml = getattr(args, "scene_xml", None)
    return Figure8VisionRacingEnv(
        scene_xml=scene_xml,
        action_mode=args.action_mode,
        control_freq=args.control_freq,
        frame_skip=args.frame_skip,
        penalty_per_step=args.penalty_per_step,
        reset_on_fault=args.reset_on_fault,
        out_of_bounds_dist=args.out_of_bounds_dist,
        use_shaping=args.use_shaping,
        max_episode_steps=args.max_steps,
        camera_width=args.img_size,
        camera_height=args.img_size,
        use_lidar=use_lidar,
        gui_mode=gui_mode,
        gui=(False if force_headless else args.gui),
    )


def train(args):
    print("\n" + "=" * 78)
    print(" 🏁 JETRACER VISION SAC TRAINING PIPELINE (ResNet-18 Backbone)")
    print("=" * 78)

    # 1. Main training environment (GUI enabled if requested)
    env = make_env(args, force_headless=False)

    # 2. Dedicated evaluation environment for periodic GIF generation (always offscreen headless)
    eval_env = make_env(args, force_headless=True)

    device = "cuda" if torch.cuda.is_available() and not args.force_cpu else "cpu"
    print(f"[*] Compute Device:          {device.upper()} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'})")
    print(f"[*] Environment:             Figure8VisionRacingEnv")
    print(f"[*] Action Mode:             {args.action_mode} ({env.action_space.shape[0]}-DOF continuous)")
    print(f"[*] Control Frequency:       {env.control_freq:.1f} Hz (dt={env.dt:.4f}s, frame_skip={env.frame_skip})")
    print(f"[*] Display Mode:            {'3D Desktop GUI Window' if args.gui else 'Headless offscreen'}")
    print(f"[*] Camera Observation:      {args.img_size}x{args.img_size} RGB (Sony IMX219)")
    print(f"[*] Visual Backbone:         ResNet-18 (512 -> {args.features_dim}-D projection)")
    print(f"[*] Reward Formulation:      -{args.penalty_per_step:.1f} per timestep (NO early termination; crash/boundary resets to start)")
    print(f"[*] Evaluation GIF Schedule: Every {args.eval_gif_freq_initial} steps until {args.eval_gif_threshold}, then every {args.eval_gif_freq_late} steps")
    print(f"[*] Target Timesteps:        {args.timesteps:,}")

    policy_kwargs = dict(
        features_extractor_class=ResNet18CombinedExtractor,
        features_extractor_kwargs=dict(features_dim=args.features_dim),
        net_arch=dict(pi=[128, 64], qf=[128, 64]),
    )

    model = SAC(
        "MultiInputPolicy",
        env,
        policy_kwargs=policy_kwargs,
        learning_rate=args.lr,
        buffer_size=args.buffer_size,
        batch_size=args.batch_size,
        ent_coef="auto",
        gamma=0.99,
        tau=0.005,
        train_freq=(args.train_freq, "step"),
        gradient_steps=args.gradient_steps,
        learning_starts=args.learning_starts,
        device=device,
        verbose=1,
    )

    checkpoint_callback = CheckpointCallback(
        save_freq=max(args.timesteps // 5, 2000),
        save_path="./checkpoints_vision_sac/",
        name_prefix="jetracer_vision_sac",
    )

    gif_callback = Figure8GifRecorderCallback(
        eval_env=eval_env,
        gif_dir=args.gif_dir,
        artifact_dir=args.artifact_dir,
        gif_freq_initial=args.eval_gif_freq_initial,
        gif_threshold=args.eval_gif_threshold,
        gif_freq_late=args.eval_gif_freq_late,
        max_eval_steps=args.eval_gif_steps,
        fps=int(round(env.control_freq)),
        verbose=1,
    )

    print("\n[+] Starting SAC training loop...")
    t0 = time.time()
    try:
        model.learn(
            total_timesteps=args.timesteps,
            callback=[checkpoint_callback, gif_callback],
            progress_bar=True,
        )
    except KeyboardInterrupt:
        print("\n[!] Training interrupted by user.")
    elapsed = time.time() - t0

    save_path = args.save_path
    model.save(save_path)
    print(f"\n[+] Training session finished in {elapsed:.1f}s ({args.timesteps / max(0.1, elapsed):.1f} steps/s)!")
    print(f"[+] Model checkpoint saved to: {save_path}")

    gif_callback.close()
    eval_env.close()
    env.close()


def evaluate(args):
    model_path = args.model_path
    if not os.path.exists(model_path):
        print(f"[ERROR] Checkpoint '{model_path}' not found. Train first with --train.")
        sys.exit(1)

    print(f"\n[*] Loading trained Vision SAC agent from: {model_path}")
    model = SAC.load(model_path)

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
                reason = "OUT_OF_BOUNDS" if info.get("is_out_of_bounds") else ("COLLISION" if info.get("is_collision") else ("ROLLOVER" if info.get("is_rollover") else ("LAP_SUCCESS" if info.get("lap_completed") else "TIMEOUT")))
                print(f"  - Episode {ep + 1}: Return = {ep_reward:+6.2f} | Steps = {steps:4d} | Speed = {info['speed_m_s']:.2f} m/s | Laps = {info.get('laps_completed', 0)} | End: {reason}")
                obs, info = env.reset()
                break

    env.close()


def random_baseline(args):
    print(f"\n[*] Running Random Vision Baseline on Figure8VisionRacingEnv (action_mode='{args.action_mode}')...")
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
            print(f"  Step {step + 1:4d}: speed={info['speed_m_s']:.2f} m/s, cross_track={info['cross_track_error']:+.3f}m, return={ep_reward:+.1f}")

        if terminated or truncated:
            episodes += 1
            obs, info = env.reset()
            ep_reward = 0.0

    print(f"\n[+] Random Baseline finished {args.steps} steps across {episodes} episode(s). Average return: {total_reward / max(1, episodes):.2f}")
    env.close()


def main():
    parser = argparse.ArgumentParser(description="JetRacer Vision SAC Reinforcement Learning with ResNet-18")
    parser.add_argument("--scene_xml", type=str, default=None, help="Path to MuJoCo scene.xml (defaults to searching jetracer_mujoco/scene.xml)")
    parser.add_argument("--train", action="store_true", help="Train a Vision SAC policy")
    parser.add_argument("--eval", action="store_true", help="Evaluate a trained checkpoint")
    parser.add_argument("--random", action="store_true", help="Run a random baseline agent")
    parser.add_argument("--gui", action="store_true", help="Launch live GUI visualizer during training")
    parser.add_argument("--gui_mode", choices=["camera", "viewer", "both"], default="both", help="GUI display mode: both (opens both 3D world view & robot eye HUD, default), viewer (3D window only), or camera (robot eye HUD only)")
    parser.add_argument("--action_mode", choices=["unified", "dual_motor"], default="unified", help="Action mode: unified (2-DOF) or dual_motor (3-DOF)")
    parser.add_argument("--control_freq", type=float, default=10.0, help="Robot control frequency in Hz (default: 10.0 Hz = 10 steps/sec, dt=0.1s)")
    parser.add_argument("--frame_skip", type=int, default=None, help="Explicit physics sub-steps (overrides control_freq if given)")
    parser.add_argument("--img_size", type=int, default=84, help="Camera resolution (width & height in pixels)")
    parser.add_argument("--use_lidar", action="store_true", default=True, help="Include 36-beam planar RPLIDAR scan in multi-modal observations (default: True)")
    parser.add_argument("--no_lidar", dest="use_lidar", action="store_false", help="Disable LiDAR and train with pure camera + proprioception")
    parser.add_argument("--features_dim", type=int, default=128, help="ResNet-18 visual embedding dimension")
    parser.add_argument("--timesteps", type=int, default=50000, help="Total training timesteps")
    parser.add_argument("--buffer_size", type=int, default=20000, help="SAC replay buffer size")
    parser.add_argument("--batch_size", type=int, default=64, help="Minibatch size")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--learning_starts", type=int, default=500, help="Initial random exploration steps before gradient updates")
    parser.add_argument("--train_freq", type=int, default=1, help="Update frequency in steps")
    parser.add_argument("--gradient_steps", type=int, default=1, help="Gradient updates per step")
    parser.add_argument("--penalty_per_step", type=float, default=1.0, help="Penalty per timestep (default: 1.0, yielding -1.0/step)")
    parser.add_argument("--reset_on_fault", action="store_true", default=True, help="Going out of bounds or crashing resets position to start without terminating (default: True)")
    parser.add_argument("--no_reset_on_fault", dest="reset_on_fault", action="store_false", help="Disable position reset on fault and terminate instead")
    parser.add_argument("--out_of_bounds_dist", type=float, default=0.55, help="Distance from centerline considered out of bounds (default: 0.55m)")
    parser.add_argument("--use_shaping", action="store_true", help="Enable dense shaping rewards (default: False for pure -1.0/step penalty)")
    parser.add_argument("--max_steps", type=int, default=1500, help="Max episode length before truncation")
    parser.add_argument("--eval_gif_freq_initial", type=int, default=1000, help="GIF evaluation frequency up to threshold (default: 1000)")
    parser.add_argument("--eval_gif_threshold", type=int, default=5000, help="Threshold up to which initial GIF frequency applies (default: 5000)")
    parser.add_argument("--eval_gif_freq_late", type=int, default=25000, help="GIF evaluation frequency after threshold (default: 25000)")
    parser.add_argument("--eval_gif_steps", type=int, default=350, help="Max rollout steps per evaluation GIF episode")
    parser.add_argument("--gif_dir", type=str, default=os.path.join(rl_dir, "eval_gifs"), help="Directory where evaluation GIFs are saved")
    parser.add_argument("--artifact_dir", type=str, default=None, help="Optional directory to mirror evaluation GIFs")
    parser.add_argument("--save_path", type=str, default="jetracer_vision_sac.zip", help="Path to save trained policy checkpoint")
    parser.add_argument("--model_path", type=str, default="jetracer_vision_sac.zip", help="Path to checkpoint for evaluation")
    parser.add_argument("--eval_episodes", type=int, default=5, help="Number of evaluation episodes")
    parser.add_argument("--steps", type=int, default=200, help="Number of random steps to run")
    parser.add_argument("--force_cpu", action="store_true", help="Force CPU training even if CUDA is available")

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
