"""
Training & Evaluation Callbacks for Waveshare JetRacer.

Features:
- Figure8GifRecorderCallback:
    * Records animated evaluation GIFs of the policy on the Figure-8 track.
    * Trigger schedule: every 1,000 steps until 5,000 steps, then every 25,000 steps.
    * Composite broadcast render: Third-person chase camera view with a picture-in-picture
      (PiP) inset showing what the robot's front CSI camera perceives, plus live HUD telemetry.
    * Saves GIFs to rl/eval_gifs/ and the conversation artifact directory.
"""

from __future__ import annotations
import os
import shutil
from typing import Optional

import numpy as np
import mujoco
from PIL import Image, ImageDraw
from stable_baselines3.common.callbacks import BaseCallback


class Figure8GifRecorderCallback(BaseCallback):
    """
    Periodic evaluation callback that records animated GIFs of policy driving.
    Scheduled at:
    - Step 1,000, 2,000, 3,000, 4,000, 5,000
    - Every 25,000 steps thereafter
    """

    def __init__(
        self,
        eval_env,
        gif_dir: Optional[str] = None,
        artifact_dir: Optional[str] = None,
        gif_freq_initial: int = 1000,
        gif_threshold: int = 5000,
        gif_freq_late: int = 25000,
        max_eval_steps: int = 400,
        fps: int = 20,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.eval_env = eval_env
        if gif_dir is None:
            module_dir = os.path.dirname(os.path.abspath(__file__))
            self.gif_dir = os.path.join(module_dir, "eval_gifs")
        else:
            self.gif_dir = os.path.abspath(gif_dir)
        self.artifact_dir = artifact_dir
        self.gif_freq_initial = gif_freq_initial
        self.gif_threshold = gif_threshold
        self.gif_freq_late = gif_freq_late
        self.max_eval_steps = max_eval_steps
        self.fps = fps

        os.makedirs(self.gif_dir, exist_ok=True)
        if self.artifact_dir and os.path.isdir(self.artifact_dir):
            os.makedirs(self.artifact_dir, exist_ok=True)

        # Offscreen renderers for composite GIF
        # Main view: chase camera (420x240)
        self._renderer_main = mujoco.Renderer(self.eval_env.model, height=240, width=420)
        # PiP view: front camera (90x90)
        self._renderer_pip = mujoco.Renderer(self.eval_env.model, height=90, width=90)

    def _should_record(self, step: int) -> bool:
        if step <= 0:
            return False
        if step <= self.gif_threshold:
            return (step % self.gif_freq_initial == 0)
        else:
            return (step % self.gif_freq_late == 0)

    def _on_step(self) -> bool:
        step = self.num_timesteps
        if not self._should_record(step):
            return True

        if self.verbose > 0:
            print(f"\n[GIF Recorder] Triggered at step {step:,}. Recording evaluation rollout...")

        frames = []
        obs, info = self.eval_env.reset(seed=42)

        ep_reward = 0.0
        steps = 0
        end_reason = "MAX_STEPS"

        for s in range(self.max_eval_steps):
            # Predict action from current policy
            action, _ = self.model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = self.eval_env.step(action)
            ep_reward += reward
            steps += 1

            # Render third-person chase camera
            self._renderer_main.update_scene(self.eval_env.data, camera="car_chase_cam")
            rgb_main = self._renderer_main.render()

            # Render first-person front CSI camera
            self._renderer_pip.update_scene(self.eval_env.data, camera="front_camera")
            rgb_pip = self._renderer_pip.render()

            # Composite Picture-in-Picture Frame
            img_main = Image.fromarray(rgb_main)
            img_pip = Image.fromarray(rgb_pip)

            # Draw white border around PiP box
            pip_x = img_main.width - img_pip.width - 10
            pip_y = 10
            draw = ImageDraw.Draw(img_main)
            draw.rectangle(
                [pip_x - 2, pip_y - 2, pip_x + img_pip.width + 2, pip_y + img_pip.height + 2],
                outline=(240, 240, 240),
                width=2,
            )
            img_main.paste(img_pip, (pip_x, pip_y))

            # Live HUD telemetry text
            speed_val = info.get("speed_m_s", 0.0)
            cross_val = info.get("cross_track_error", 0.0)
            faults_val = info.get("fault_count", 0)
            draw.text((10, 8), f"JETRACER VISION SAC | Step: {step:,}", fill=(255, 215, 0))
            draw.text((10, 22), f"Speed: {speed_val:.2f} m/s | Dev: {cross_val:+.2f}m", fill=(255, 255, 255))
            draw.text((10, 36), f"Return: {ep_reward:+6.0f} | Faults: {faults_val} | Laps: {info.get('laps_completed', 0)}", fill=(200, 240, 200))
            if info.get("respawned"):
                draw.text((10, 50), f"FAULT #{faults_val}: RESPAWN AT START", fill=(255, 80, 80))
            draw.text((pip_x + 5, pip_y + 5), "ROBOT EYE (IMX219)", fill=(255, 255, 100))

            frames.append(img_main)

            if terminated or truncated:
                if info.get("lap_completed"):
                    end_reason = "LAP_COMPLETED"
                elif truncated:
                    end_reason = "MAX_STEPS"
                else:
                    end_reason = "TERMINATED"
                break

        if len(frames) > 0:
            gif_filename = f"eval_step_{step:07d}.gif"
            gif_path = os.path.join(self.gif_dir, gif_filename)

            # Save animated GIF (duration in milliseconds per frame)
            frame_duration = int(1000.0 / self.fps)
            frames[0].save(
                gif_path,
                save_all=True,
                append_images=frames[1:],
                duration=frame_duration,
                loop=0,
                optimize=True,
            )

            file_size_kb = os.path.getsize(gif_path) / 1024.0
            if self.verbose > 0:
                print(f"[GIF Recorder] Saved {len(frames)} frames to: {gif_path} ({file_size_kb:.1f} KB)")
                print(f"               Rollout: {steps} steps | Return: {ep_reward:+6.2f} | End: {end_reason}")

            # Also copy to artifacts directory for agent / user review
            if self.artifact_dir and os.path.isdir(self.artifact_dir):
                artifact_path = os.path.join(self.artifact_dir, gif_filename)
                shutil.copyfile(gif_path, artifact_path)

        return True

    def close(self) -> None:
        if self._renderer_main is not None:
            self._renderer_main.close()
            self._renderer_main = None
        if self._renderer_pip is not None:
            self._renderer_pip.close()
            self._renderer_pip = None
