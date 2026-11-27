# Waveshare JetRacer AI Kit - Reinforcement Learning Suite

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://python.org)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-3.1%2B-black.svg)](https://mujoco.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange.svg)](https://pytorch.org)
[![Stable-Baselines3](https://img.shields.io/badge/SB3-2.3%2B-green.svg)](https://stable-baselines3.readthedocs.io/)
[![ROS /cmd_vel](https://img.shields.io/badge/ROS-/cmd__vel-compliant-red.svg)](https://www.waveshare.com/wiki/JetRacer_ROS_AI_Kit)

High-performance Deep Reinforcement Learning suite for the **Waveshare JetRacer AI Kit** on a precision Figure-8 (Lemniscate) racing circuit in MuJoCo.

Features visual end-to-end policy learning via **ResNet-18 + Soft Actor-Critic (SAC)** with front-camera observation, 360° RPLIDAR A1 rangefinding, physical IMU/encoder telemetry, and live multi-window GUI visualization.

---

## 🚗 Physical & ROS `/cmd_vel` Specifications

This training environment is strictly calibrated to match physical Waveshare JetRacer hardware and the official Waveshare ROS node `/cmd_vel` protocol:

| Parameter | Waveshare ROS `/cmd_vel` Spec | MuJoCo Digital Twin |
| :--- | :--- | :--- |
| **Linear Velocity (`linear.x`)** | $-1.2\text{ m/s}$ to $+1.2\text{ m/s}$ | $\pm 350.0\text{ RPM}$ ($\pm 36.9\text{ rad/s}$ wheel speed, $r=32.5\text{ mm}$) |
| **Steering Angle (`angular.x`)** | $-0.60\text{ rad}$ to $+0.60\text{ rad}$ | $\pm 0.60\text{ rad}$ ($\pm 34.38^\circ$) Ackermann position servo |
| **Camera Sensor** | Sony IMX219 CSI ($160^\circ$ FOV) | $84\times 84\times 3$ RGB, $25.0^\circ$ downward pitch, calibrated near-plane |
| **LiDAR Sensor** | RPLIDAR A1 ($360^\circ$, 12m) | 36-beam planar rangefinder scan normalized in $[0, 1]$ |
| **Control Loop Frequency** | 10 Hz ($dt = 0.1\text{ s}$) | 10 Hz control step (50 sub-steps at 500 Hz physics) |
| **Reward Formulation** | Pure time-to-finish | $-1.0$ per timestep penalty, 0 positive rewards (no reward hacking) |
| **Fault Handling** | Sim2Real robustness | Line departure/collision respawns at start line (no early suicide) |
| **Checkpoints** | Sequential validation | 8-gate checkpoint array (prevents track shortcuts/skips) |

---

## 📁 Repository Separation

This repository (`jetracer_rl`) contains the reinforcement learning environments, neural network architectures, and training scripts. The underlying 3D CAD assets and MuJoCo XML digital twin reside in the upstream repository (`jetracer_mujoco`):

```text
jetracer_rl/
├── README.md                      # This documentation
├── requirements.txt               # Python package dependencies
├── figure8_vision_racing_env.py   # Gym environment: Vision + Proprioception + LiDAR
├── figure8_racing_env.py          # Gym environment: Vector state PPO
├── jetracer_env.py                # Base JetRacer kinematics & physics wrapper
├── train_figure8_vision_sac.py    # Multi-modal Vision SAC trainer (ResNet-18)
├── train_figure8_racing.py        # Vector state PPO trainer
├── callbacks.py                   # Periodic broadcast GIF evaluation recorder
├── jetracer_vision_sac.zip        # Pre-trained Vision SAC checkpoint (local)
└── eval_gifs/                     # Recorded evaluation rollout GIFs
```

---

## ⚡ Quickstart & Setup

### 1. Clone this RL Repository
```bash
git clone https://github.com/<your-username>/jetracer_rl.git
cd jetracer_rl
```

### 2. Clone the MuJoCo Model Assets Inside
Clone the upstream `jetracer_mujoco` repository directly inside `jetracer_rl`:
```bash
git clone https://github.com/davesh/jetracer_mujoco.git
```

> **Note**: The environment automatically searches for `scene.xml` in:
> 1. `./jetracer_mujoco/scene.xml` (cloned inside `jetracer_rl`)
> 2. `../jetracer_mujoco/scene.xml` (cloned as a sibling directory)
> 3. `./scene.xml` (symlinked or copied directly into root)
> 4. Explicit `--scene_xml=/path/to/scene.xml` argument

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

Verify the installation:
```bash
python3 -c "from figure8_vision_racing_env import Figure8VisionRacingEnv; env = Figure8VisionRacingEnv(); print('Model loaded:', env.scene_xml)"
```

---

## 🚀 How to Run

### 1. Vision SAC Training (End-to-End ResNet-18)

#### Headless Fast Training
Fastest execution with GPU-accelerated headless offscreen camera rendering:
```bash
python3 train_figure8_vision_sac.py --train --timesteps=50000
```

#### Live GUI Training (3D MuJoCo Window + Front-Camera HUD)
Launches the interactive 3D desktop arena viewer and a real-time OpenCV front-camera eye HUD:
```bash
python3 train_figure8_vision_sac.py --train --gui --timesteps=50000
```

#### GUI Display Modes
- `--gui_mode=both` *(default)*: Opens both the interactive 3D world viewer and the $84\times 84$ robot-eye camera HUD.
- `--gui_mode=viewer`: Opens only the 3D world viewer.
- `--gui_mode=camera`: Opens only the OpenCV camera HUD.

#### Pure Vision (Disable LiDAR)
To train strictly from camera pixels and IMU proprioception without LiDAR:
```bash
python3 train_figure8_vision_sac.py --train --no_lidar --timesteps=50000
```

#### Dual-Motor Torque Vectoring (3-DOF Action Space)
Enables independent rear left and rear right wheel control for electronic differential / active yaw vectoring:
```bash
python3 train_figure8_vision_sac.py --train --action_mode=dual_motor --timesteps=50000
```

---

### 2. Evaluating a Trained Policy

Evaluate a trained policy checkpoint with live 3D visualization:
```bash
python3 train_figure8_vision_sac.py --eval --gui --model_path=jetracer_vision_sac.zip
```

Run headless evaluation over 10 episodes and print lap times:
```bash
python3 train_figure8_vision_sac.py --eval --eval_episodes=10 --model_path=jetracer_vision_sac.zip
```

---

### 3. Vector PPO Baseline (LiDAR + IMU)

Train a lightweight vector-state PPO policy (36-beam LiDAR + IMU telemetry without camera):
```bash
python3 train_figure8_racing.py --train --timesteps=50000
```

Evaluate vector PPO with GUI:
```bash
python3 train_figure8_racing.py --eval --gui --model_path=jetracer_figure8_ppo.zip
```

---

## 🧠 Neural Architecture & MDP Formulation

### Observation Space (`Dict`)
- **`image`**: `(3, 84, 84)` `uint8` front CSI camera RGB array. Processed through a torchvision **ResNet-18** convolutional backbone and projected into a 128-D latent vector with LayerNorm.
- **`proprio`**: `11-D` `float32` physical sensor feedback:
  - Rear left & right wheel encoder RPMs (normalized by 350 RPM)
  - Commanded steering angle $[-1, 1]$
  - 3-axis linear acceleration (MPU9250 IMU, normalized by $9.81\text{ m/s}^2$)
  - 3-axis angular velocity (MPU9250 gyro, normalized by $5.0\text{ rad/s}$)
  - Vehicle roll and pitch angles
- **`lidar`**: `36-D` `float32` planar rangefinder scan normalized in $[0, 1]$ across a 6.0m max radius.

### Action Space (`Box`)
- **`unified` (2-DOF)**:
  - `action[0]`: Steering angle $[-1.0, 1.0] \to [-0.60, +0.60]\text{ rad}$
  - `action[1]`: Throttle $[-1.0, 1.0] \to [-100.0, +350.0]\text{ RPM}$ ($\approx 1.2\text{ m/s}$)
- **`dual_motor` (3-DOF)**:
  - `action[0]`: Steering angle $[-0.60, +0.60]\text{ rad}$
  - `action[1]`: Rear-left wheel RPM $[-100.0, +350.0]\text{ RPM}$
  - `action[2]`: Rear-right wheel RPM $[-100.0, +350.0]\text{ RPM}$

### Reward Function
$$\mathcal{R}_t = -1.0$$
- **Step Penalty**: Every second the car is not at the finish line costs $-1.0$ penalty (encourages driving as fast as physically possible).
- **Zero Positive Rewards**: Prevents reward hacking and policy loitering.
- **Continuous Respawn**: Leaving the track boundary or crashing resets the car to the start line without terminating the episode, penalizing time while preserving policy exploration.
- **8-Gate Sequence**: Requires traversing all 8 sequential gates in order before the finish line triggers lap completion.

---

## 📊 Evaluation GIFs

During training, `Figure8GifRecorderCallback` records high-resolution composite broadcast GIFs (with 3D chase camera view, front camera picture-in-picture, and real-time telemetry HUD) into `eval_gifs/`:

- Steps 1,000 to 5,000: Evaluated every 1,000 steps
- Steps 5,000+: Evaluated every 25,000 steps

---

## 📜 License
Apache 2.0. Digital twin model and physical calibration data developed for Waveshare JetRacer AI Kit.
# jetracer-reinforcement-learning-in-mujoco
