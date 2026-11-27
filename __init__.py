"""
RL Environments & Training for Waveshare JetRacer.
"""

from rl.figure8_racing_env import Figure8RacingEnv
from rl.figure8_vision_racing_env import Figure8VisionRacingEnv
from rl.jetracer_env import JetRacerEnv

try:
    import gymnasium as gym
    from gymnasium.envs.registration import register

    # Register Vector Figure-8 Racing Env (LiDAR + IMU)
    register(
        id="JetRacerFigure8-v0",
        entry_point="rl.figure8_racing_env:Figure8RacingEnv",
        max_episode_steps=1500,
    )

    # Register Vision Figure-8 Racing Env (CSI Camera + ResNet-18)
    register(
        id="JetRacerFigure8Vision-v0",
        entry_point="rl.figure8_vision_racing_env:Figure8VisionRacingEnv",
        max_episode_steps=1500,
    )
except ImportError:
    pass

__all__ = ["Figure8RacingEnv", "Figure8VisionRacingEnv", "JetRacerEnv"]
