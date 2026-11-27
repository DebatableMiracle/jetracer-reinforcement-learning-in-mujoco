"""
Figure-8 Vision Racing Lines RL Environment for Waveshare JetRacer.

Designed for Visual End-to-End Deep RL with ResNet-18 + Soft Actor-Critic (SAC).
- Observation space:
    * "image": (3, H, W) uint8 front CSI camera feed (Sony IMX219)
    * "proprio": 11-D float32 hardware telemetry vector (motor encoder RPMs, commanded steering, IMU accel/gyro/attitude)
- Action space:
    * "unified" (2-DOF): [steering_servo, motor_target_rpm]
    * "dual_motor" (3-DOF): [steering_servo, left_motor_rpm, right_motor_rpm] (torque vectoring)
- Rewards (Strictly Minimum-Time Penalty Formulation):
    * Pure time penalty: -1.0 per second (-self.time_penalty_per_step)
    * Zero positive rewards (no reward hacking / standing still)
    * Out-of-bounds line departure penalty (-50.0) with immediate reset to start line
    * Full clean lap completion: terminates episode with success (return = -lap_time seconds)
    * Timeout penalty (-50.0) if vehicle sits still or fails to finish before max steps
- Configurable Robot Control Frequency:
    * control_freq in Hz (e.g. 20 Hz, 50 Hz). Physics frame_skip is auto-computed from MuJoCo timestep.
- Visualization:
    * Headless mode (fast offscreen rendering)
    * GUI mode (live hardware-accelerated 3D passive viewer window via mujoco.viewer)
"""

from __future__ import annotations
import os
import math
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import mujoco
try:
    import mujoco.viewer
except ImportError:
    pass

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    try:
        import gym
        from gym import spaces
    except ImportError:
        gym = None
        spaces = None


class Figure8VisionRacingEnv(gym.Env if gym is not None else object):
    """
    Vision-based Figure-8 Racing Environment for Waveshare JetRacer.
    Uses front CSI camera RGB imagery + physical proprioceptive telemetry.
    """

    metadata = {
        "render_modes": ["rgb_array", "human"],
        "render_fps": 10,
    }

    def __init__(
        self,
        scene_xml: Optional[str] = None,
        action_mode: str = "unified",
        control_freq: float = 10.0,  # Robot control frequency in Hz (default: 10.0 Hz = 10 steps/sec, dt=0.1s)
        frame_skip: Optional[int] = None,
        penalty_per_step: float = 1.0,  # -1.0 penalty for each timestep
        reset_on_fault: bool = True,  # Going out of bounds or crashing resets position to start without terminating
        out_of_bounds_dist: float = 0.55,
        use_shaping: bool = False,
        action_smoothness_scale: float = 0.005,
        max_episode_steps: int = 1500,
        camera_name: str = "front_camera",
        camera_width: int = 84,
        camera_height: int = 84,
        max_motor_rpm: float = 350.0,
        use_lidar: bool = True,
        max_lidar_dist: float = 6.0,
        num_lidar_beams: int = 36,
        gui: bool = False,
        gui_mode: str = "both",  # "both", "camera", or "viewer"
        render_mode: Optional[str] = None,
    ):
        if spaces is None:
            raise ImportError(
                "Neither 'gymnasium' nor 'gym' is installed. "
                "Please run: pip install gymnasium"
            )

        self.action_mode = action_mode.lower()
        if self.action_mode not in ("unified", "dual_motor"):
            raise ValueError(f"Unsupported action_mode='{action_mode}'. Choose 'unified' or 'dual_motor'.")

        self.penalty_per_step = penalty_per_step
        self.reset_on_fault = reset_on_fault
        self.out_of_bounds_dist = out_of_bounds_dist
        self.use_shaping = use_shaping
        self.action_smoothness_scale = action_smoothness_scale
        self.max_episode_steps = max_episode_steps
        self.camera_name = camera_name
        self.camera_width = camera_width
        self.camera_height = camera_height
        self.max_motor_rpm = max_motor_rpm
        self.max_wheel_rad_s = max_motor_rpm * (2.0 * math.pi / 60.0)
        self.use_lidar = use_lidar
        self.max_lidar_dist = max_lidar_dist
        self.num_lidar_beams = num_lidar_beams
        self.gui = gui
        self.gui_mode = gui_mode.lower()
        self.render_mode = render_mode

        self._step_count = 0
        self._fault_count = 0
        self._prev_closest_idx = 0
        self._next_gate = 0
        self._cumulative_distance = 0.0
        self._laps_completed = 0
        self._last_steer_cmd = 0.0
        self._prev_action = np.zeros(2 if self.action_mode == "unified" else 3, dtype=np.float32)

        # Load MuJoCo Model & Data
        if scene_xml is None:
            module_dir = os.path.dirname(os.path.abspath(__file__))
            candidates = [
                os.path.join(module_dir, "jetracer_mujoco", "scene.xml"),               # Cloned inside repo
                os.path.join(os.path.dirname(module_dir), "jetracer_mujoco", "scene.xml"), # Cloned as sibling repo
                os.path.join(module_dir, "scene.xml"),                                  # Direct in repo / symlinked
                os.path.join(os.path.dirname(module_dir), "scene.xml"),                 # In parent directory
            ]
            for cand in candidates:
                if os.path.isfile(cand):
                    scene_xml = cand
                    break
            if scene_xml is None:
                scene_xml = candidates[0]

        self.scene_xml = scene_xml
        if not os.path.isfile(self.scene_xml):
            raise FileNotFoundError(
                f"MuJoCo scene XML not found at '{self.scene_xml}'.\n"
                f"Please clone jetracer_mujoco into the repo:\n"
                f"  git clone https://github.com/davesh/jetracer_mujoco.git\n"
                f"or pass scene_xml='/path/to/scene.xml'."
            )

        self.model = mujoco.MjModel.from_xml_path(self.scene_xml)
        self.data = mujoco.MjData(self.model)

        # Compute Sub-stepping & Control Interval
        self.sim_timestep = float(self.model.opt.timestep)  # 0.002s (500Hz)
        if control_freq is not None and control_freq > 0:
            self.control_freq = float(control_freq)
            self.frame_skip = max(1, int(round((1.0 / self.control_freq) / self.sim_timestep)))
        elif frame_skip is not None:
            self.frame_skip = frame_skip
            self.control_freq = 1.0 / (self.sim_timestep * self.frame_skip)
        else:
            self.control_freq = 10.0
            self.frame_skip = 50

        self.dt = self.sim_timestep * self.frame_skip
        self.metadata["render_fps"] = int(round(self.control_freq))

        # Cache Actuators
        self.act_steer_id = self.model.actuator("steering").id
        self.act_rl_drive_id = self.model.actuator("rear_left_drive").id
        self.act_rr_drive_id = self.model.actuator("rear_right_drive").id
        self.steer_ctrlrange = self.model.actuator_ctrlrange[self.act_steer_id]

        # Cache Joints & Sites
        self.jetracer_body_id = self.model.body("jetracer").id
        self.wheel_rl_id = self.model.joint("rear_left_wheel_joint").id
        self.wheel_rr_id = self.model.joint("rear_right_wheel_joint").id
        self.lidar_site_id = self.model.site("lidar_site").id if self.use_lidar else None

        # Vehicle geoms for contact filtering
        self.vehicle_body_ids = set()
        for b_id in range(self.model.nbody):
            curr = b_id
            while curr > 0:
                if curr == self.jetracer_body_id:
                    self.vehicle_body_ids.add(b_id)
                    break
                curr = self.model.body_parentid[curr]

        # Barrier geoms for physical impact detection
        self.barrier_geom_ids = set()
        for g_id in range(self.model.ngeom):
            g_name = self.model.geom(g_id).name
            if g_name and ("wall" in g_name or "barrier" in g_name or "hub" in g_name or "cone" in g_name):
                self.barrier_geom_ids.add(g_id)

        # Precompute Dense Figure-8 Waypoints & Checkpoint Gates (Lemniscate of Gerono)
        self._init_racing_line()

        # Action Space definition
        if self.action_mode == "unified":
            self.action_space = spaces.Box(
                low=np.array([-1.0, -1.0], dtype=np.float32),
                high=np.array([1.0, 1.0], dtype=np.float32),
                dtype=np.float32,
            )
        else:
            self.action_space = spaces.Box(
                low=np.array([-1.0, -1.0, -1.0], dtype=np.float32),
                high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
                dtype=np.float32,
            )

        # Observation Space (Dict for ResNet-18 + MultiInputPolicy):
        # - "image": (3, H, W) uint8 front camera RGB array in PyTorch CHW order
        # - "proprio": 11-D float32 normalized physical feedback available on hardware
        # - "lidar": 36-D float32 planar RPLIDAR A1 rangefinder scan normalized [0, 1] (if enabled)
        obs_dict = {
            "image": spaces.Box(
                low=0,
                high=255,
                shape=(3, self.camera_height, self.camera_width),
                dtype=np.uint8,
            ),
            "proprio": spaces.Box(
                low=-2.0,
                high=2.0,
                shape=(11,),
                dtype=np.float32,
            ),
        }
        if self.use_lidar:
            obs_dict["lidar"] = spaces.Box(
                low=0.0,
                high=1.0,
                shape=(self.num_lidar_beams,),
                dtype=np.float32,
            )
        self.observation_space = spaces.Dict(obs_dict)

        # Offscreen renderer for front CSI camera
        self._renderer: Optional[mujoco.Renderer] = mujoco.Renderer(
            self.model,
            height=self.camera_height,
            width=self.camera_width,
        )

        # GUI Viewer (passive 3D desktop window)
        self._viewer = None
        if self.gui and self.gui_mode in ("viewer", "both"):
            try:
                self._viewer = mujoco.viewer.launch_passive(self.model, self.data)
                print(f"[GUI Mode] Launched passive 3D MuJoCo window at {self.control_freq:.1f} Hz.")
            except Exception as e:
                print(f"[GUI Mode] Passive viewer unavailable: {e}. Running in headless mode.")

    def _init_racing_line(self, num_points: int = 600) -> None:
        """Parametric Figure-8 centerline & racing line definition with 8 sequential checkpoint gates."""
        self.num_points = num_points
        self.t_arr = np.linspace(0, 2.0 * np.pi, num_points, endpoint=False)
        self.wp_x = 3.6 * np.sin(self.t_arr)
        self.wp_y = 1.7 * np.sin(2.0 * self.t_arr)
        self.waypoints = np.column_stack([self.wp_x, self.wp_y])

        dx = 3.6 * np.cos(self.t_arr)
        dy = 3.4 * np.cos(2.0 * self.t_arr)
        lengths = np.hypot(dx, dy)
        self.tangents = np.column_stack([dx / lengths, dy / lengths])

        diffs = np.roll(self.waypoints, -1, axis=0) - self.waypoints
        self.segment_lengths = np.hypot(diffs[:, 0], diffs[:, 1])
        self.total_lap_length = float(np.sum(self.segment_lengths))

        # 8 Sequential Checkpoint Gates around Figure-8 (Lemniscate of Gerono):
        # Gate 0: Right loop outbound (wp 75, ~2.55, 1.70)
        # Gate 1: Right apex (wp 150, ~3.60, 0.00)
        # Gate 2: Right loop inbound (wp 225, ~2.55, -1.70)
        # Gate 3: Center crossover into left loop (wp 300, ~0.00, 0.00)
        # Gate 4: Left loop outbound (wp 375, ~-2.55, 1.70)
        # Gate 5: Left apex (wp 450, ~-3.60, 0.00)
        # Gate 6: Left loop inbound (wp 525, ~-2.55, -1.70)
        # Gate 7: Final straight before finish line (wp 570, ~-1.11, -1.00)
        self.gate_indices = [75, 150, 225, 300, 375, 450, 525, 570]
        self.gate_positions = self.waypoints[self.gate_indices]
        self.gate_radius = 1.5  # Gate clearance radius in meters

    def _find_closest_waypoint(self, car_pos: np.ndarray) -> int:
        """
        Local forward-biased waypoint search around previous waypoint index.
        Prevents indices from teleporting across the track or between branches at (0, 0).
        """
        if self._prev_closest_idx == 0 and self._cumulative_distance < 0.4:
            candidate_indices = np.arange(0, 35)
        else:
            candidate_indices = (self._prev_closest_idx + np.arange(-5, 26)) % self.num_points

        candidate_wps = self.waypoints[candidate_indices]
        dists_sq = np.sum((candidate_wps - car_pos) ** 2, axis=1)
        best_cand_idx = int(np.argmin(dists_sq))
        return int(candidate_indices[best_cand_idx])

    def _get_lidar_scan(self, num_beams: int = 36) -> np.ndarray:
        """Fast 2D planar LiDAR raycasting using native mujoco.mj_ray normalized in [0, 1]."""
        if self.lidar_site_id is None:
            return np.ones(num_beams, dtype=np.float32)

        lidar_pos = self.data.site_xpos[self.lidar_site_id]
        quat = self.data.qpos[3:7]
        w, x, y, z = quat[0], quat[1], quat[2], quat[3]
        car_yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

        angles = car_yaw + np.linspace(0, 2.0 * np.pi, num_beams, endpoint=False)
        ray_dirs = np.column_stack([np.cos(angles), np.sin(angles), np.zeros(num_beams)])

        ranges = np.zeros(num_beams, dtype=np.float32)
        geomid = np.zeros(1, dtype=np.int32)
        col_grp = np.array([1, 0, 0, 1, 0, 0], dtype=np.uint8)

        for i in range(num_beams):
            dist = mujoco.mj_ray(
                self.model,
                self.data,
                lidar_pos,
                ray_dirs[i],
                col_grp,
                1,
                self.jetracer_body_id,
                geomid,
            )
            if dist < 0 or dist > self.max_lidar_dist:
                ranges[i] = 1.0
            else:
                ranges[i] = dist / self.max_lidar_dist

        return ranges

    def _respawn_car(self, randomize: bool = False) -> None:
        """Reset car pose to start line without terminating the episode."""
        yaw_0 = math.atan2(3.4, 3.6)
        if randomize:
            x_pos = float(np.random.uniform(-0.04, 0.04))
            y_pos = float(np.random.uniform(-0.04, 0.04))
            yaw = yaw_0 + float(np.random.uniform(-0.02, 0.02))
        else:
            x_pos = 0.0
            y_pos = 0.0
            yaw = yaw_0

        self.data.qpos[0] = x_pos
        self.data.qpos[1] = y_pos
        self.data.qpos[2] = 0.0325  # Ground-contact axle rest height
        self.data.qpos[3] = math.cos(yaw / 2.0)
        self.data.qpos[4] = 0.0
        self.data.qpos[5] = 0.0
        self.data.qpos[6] = math.sin(yaw / 2.0)

        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0

        mujoco.mj_forward(self.model, self.data)

        # Reset lap progression state & checkpoint gates
        self._prev_closest_idx = 0
        self._next_gate = 0
        self._cumulative_distance = 0.0
        self._last_steer_cmd = 0.0
        self._prev_action.fill(0.0)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        """Reset environment to initial state on start line."""
        if seed is not None:
            np.random.seed(seed)

        self._step_count = 0
        self._fault_count = 0
        self._laps_completed = 0

        mujoco.mj_resetData(self.model, self.data)

        randomize = True if (options is None or options.get("randomize", False)) else False
        self._respawn_car(randomize=randomize)

        if self._viewer is not None and self._viewer.is_running():
            self._viewer.sync()

        obs = self._get_obs()
        info = self._get_info()
        return obs, info

    def _get_info(self) -> Dict[str, Any]:
        """Construct diagnostic info dict at reset."""
        car_pos = self.data.qpos[0:2]
        closest_idx = self._find_closest_waypoint(car_pos)
        wp = self.waypoints[closest_idx]
        tangent = self.tangents[closest_idx]
        normal = np.array([-tangent[1], tangent[0]])
        cross_track_error = float(np.dot(car_pos - wp, normal))
        v_world = self.data.qvel[0:2]
        v_tangent = float(np.dot(v_world, tangent))
        speed_m_s = float(np.linalg.norm(v_world))

        enc_l_rpm = float(self.data.jnt(self.wheel_rl_id).qvel[0] * 60.0 / (2.0 * math.pi))
        enc_r_rpm = float(self.data.jnt(self.wheel_rr_id).qvel[0] * 60.0 / (2.0 * math.pi))

        return {
            "speed_m_s": speed_m_s,
            "v_tangent": v_tangent,
            "cross_track_error": cross_track_error,
            "heading_error_rad": 0.0,
            "encoder_l_rpm": enc_l_rpm,
            "encoder_r_rpm": enc_r_rpm,
            "steer_cmd_rad": self._last_steer_cmd,
            "is_out_of_bounds": False,
            "is_collision": False,
            "is_rollover": False,
            "is_wrong_way": False,
            "is_fault": False,
            "respawned": False,
            "fault_count": self._fault_count,
            "next_gate": self._next_gate,
            "total_gates": len(self.gate_indices),
            "lap_completed": False,
            "laps_completed": self._laps_completed,
            "cumulative_distance": self._cumulative_distance,
            "total_lap_length": self.total_lap_length,
            "lap_progress_pct": float(min(100.0, (self._cumulative_distance / self.total_lap_length) * 100.0)),
            "step_count": self._step_count,
            "control_freq_hz": self.control_freq,
            "elapsed_time_sec": float(self._step_count * self.dt),
            "reward_breakdown": {
                "step_penalty": 0.0,
            },
        }

    def step(self, action: np.ndarray) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        """Execute one control step with visual rendering and telemetry."""
        self._step_count += 1
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)

        # 1. Steering servo PWM position command
        steer_cmd = float(action[0] * self.steer_ctrlrange[1])
        self._last_steer_cmd = steer_cmd
        self.data.ctrl[self.act_steer_id] = steer_cmd

        # 2. Target RPM -> Motor angular velocity conversion
        if self.action_mode == "unified":
            if action[1] >= 0.0:
                target_rpm = float(action[1] * self.max_motor_rpm)
            else:
                target_rpm = float(action[1] * 100.0)
            target_rad_s = float(target_rpm * 2.0 * math.pi / 60.0)
            self.data.ctrl[self.act_rl_drive_id] = target_rad_s
            self.data.ctrl[self.act_rr_drive_id] = target_rad_s
        else:
            target_l_rpm = float(action[1] * self.max_motor_rpm) if action[1] >= 0 else float(action[1] * 100.0)
            target_r_rpm = float(action[2] * self.max_motor_rpm) if action[2] >= 0 else float(action[2] * 100.0)
            self.data.ctrl[self.act_rl_drive_id] = float(target_l_rpm * 2.0 * math.pi / 60.0)
            self.data.ctrl[self.act_rr_drive_id] = float(target_r_rpm * 2.0 * math.pi / 60.0)

        # Advance physics sub-steps
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        # GUI sync if live viewer active
        if self._viewer is not None:
            try:
                if self._viewer.is_running():
                    self._viewer.sync()
                else:
                    self._viewer = None
            except Exception:
                self._viewer = None

        # Kinematic state & track metrics
        car_pos = self.data.qpos[0:2]
        car_z = self.data.qpos[2]
        quat = self.data.qpos[3:7]
        w, x, y, z = quat[0], quat[1], quat[2], quat[3]

        roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
        pitch = math.asin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
        yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

        # Closest waypoint on racing line using forward local window (no branch-hopping)
        closest_idx = self._find_closest_waypoint(car_pos)
        wp = self.waypoints[closest_idx]
        tangent = self.tangents[closest_idx]

        normal = np.array([-tangent[1], tangent[0]])
        cross_track_error = float(np.dot(car_pos - wp, normal))

        tangent_yaw = math.atan2(tangent[1], tangent[0])
        yaw_diff = (yaw - tangent_yaw + math.pi) % (2.0 * math.pi) - math.pi

        v_world = self.data.qvel[0:2]
        v_tangent = float(np.dot(v_world, tangent))
        speed_m_s = float(np.linalg.norm(v_world))

        enc_l_rpm = float(self.data.jnt(self.wheel_rl_id).qvel[0] * 60.0 / (2.0 * math.pi))
        enc_r_rpm = float(self.data.jnt(self.wheel_rr_id).qvel[0] * 60.0 / (2.0 * math.pi))

        # Racing line forward progress calculation
        idx_diff = (closest_idx - self._prev_closest_idx) % self.num_points
        if 0 < idx_diff < (self.num_points // 4):
            step_progress = sum(
                self.segment_lengths[(self._prev_closest_idx + k) % self.num_points]
                for k in range(idx_diff)
            )
            self._cumulative_distance += step_progress
        else:
            step_progress = 0.0

        # Advance sequential checkpoint gates around Figure-8
        if self._next_gate < len(self.gate_indices):
            gate_wp = self.gate_positions[self._next_gate]
            if float(np.linalg.norm(car_pos - gate_wp)) < self.gate_radius:
                self._next_gate += 1

        # Genuine lap completion:
        # 1. Must have cleared ALL 8 gates in sequence around both loops.
        # 2. Must have accumulated >= 85% of total lap length (>= 18.15m).
        # 3. Must be crossing finish line back at index < 30.
        lap_completed = False
        if (
            self._next_gate >= len(self.gate_indices)
            and self._cumulative_distance >= (0.85 * self.total_lap_length)
            and closest_idx < 30
        ):
            self._laps_completed += 1
            lap_completed = True

        self._prev_closest_idx = closest_idx

        # Collision detection with physical barriers
        is_collision = False
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            if c.geom1 in self.barrier_geom_ids or c.geom2 in self.barrier_geom_ids:
                is_collision = True
                break

        # Fault detection: line crossing, barrier collision, rollover, or wrong-way driving
        is_out_of_bounds = abs(cross_track_error) > self.out_of_bounds_dist
        is_rollover = (
            abs(roll) > math.radians(35.0)
            or abs(pitch) > math.radians(35.0)
            or car_z > 0.08
        )
        # Wrong-way driving: reversing along track (v_tangent < -0.30 m/s)
        # or pointed 110+ deg backwards along track while moving
        is_wrong_way = (v_tangent < -0.30) or (math.cos(yaw_diff) < -0.35 and speed_m_s > 0.15)
        is_fault = is_out_of_bounds or is_collision or is_rollover or is_wrong_way

        # ============================================================
        # REWARD FORMULATION (Pure -1.0 Per Timestep Penalty)
        # ============================================================
        # -1.0 penalty for each timestep, and NO other penalties.
        # Maximize return = minimize total timesteps to complete lap.
        r_step = -self.penalty_per_step
        reward = r_step

        if self.use_shaping:
            r_progress = 1.0 * max(0.0, v_tangent) * self.dt
            r_center = 0.2 * math.exp(-4.0 * (cross_track_error ** 2))
            action_diff = float(np.sum((action - self._prev_action) ** 2))
            r_smooth = -self.action_smoothness_scale * action_diff
            reward += (r_progress + r_center + r_smooth)

        self._prev_action = action.copy()

        # ============================================================
        # FAULT HANDLING & RESPAWN (NO EARLY TERMINATION)
        # ============================================================
        # Crashing or going out of bounds resets car position to the start line
        # instead of terminating the episode. This prevents early termination hacking
        # where the agent learns to suicide early to avoid longer penalties.
        respawned = False
        if is_fault:
            self._fault_count += 1
            if self.reset_on_fault:
                self._respawn_car(randomize=False)
                respawned = True
                if self._viewer is not None and self._viewer.is_running():
                    self._viewer.sync()

        # ============================================================
        # EPISODE TERMINATION & TRUNCATION
        # ============================================================
        # Episode terminates ONLY when clean lap is successfully completed!
        terminated = False
        if lap_completed:
            terminated = True

        # Episode truncates when maximum timesteps are reached
        truncated = (self._step_count >= self.max_episode_steps)

        # Construct observation (reads from newly respawned state if fault occurred)
        obs = self._get_obs()
        info = {
            "speed_m_s": speed_m_s,
            "v_tangent": v_tangent,
            "cross_track_error": cross_track_error,
            "heading_error_rad": yaw_diff,
            "encoder_l_rpm": enc_l_rpm,
            "encoder_r_rpm": enc_r_rpm,
            "steer_cmd_rad": self._last_steer_cmd,
            "is_out_of_bounds": is_out_of_bounds,
            "is_collision": is_collision,
            "is_rollover": is_rollover,
            "is_wrong_way": is_wrong_way,
            "is_fault": is_fault,
            "respawned": respawned,
            "fault_count": self._fault_count,
            "next_gate": self._next_gate,
            "total_gates": len(self.gate_indices),
            "lap_completed": lap_completed,
            "laps_completed": self._laps_completed,
            "cumulative_distance": self._cumulative_distance,
            "total_lap_length": self.total_lap_length,
            "lap_progress_pct": float(min(100.0, (self._cumulative_distance / self.total_lap_length) * 100.0)),
            "step_count": self._step_count,
            "control_freq_hz": self.control_freq,
            "elapsed_time_sec": float(self._step_count * self.dt),
            "reward_breakdown": {
                "step_penalty": r_step,
            },
        }

        # Live robot eye camera window in GUI mode
        if self.gui and self.gui_mode in ("camera", "both") and hasattr(self, "_last_rendered_rgb") and self._last_rendered_rgb is not None:
            self._show_camera_window(self._last_rendered_rgb, info)

        return obs, reward, terminated, truncated, info

    def _get_obs(self, roll: Optional[float] = None, pitch: Optional[float] = None) -> Dict[str, np.ndarray]:
        """
        Construct dictionary observation:
        - "image": (3, H, W) uint8 front camera RGB frame (Sony IMX219)
        - "proprio": 11-D float32 physical feedback available on hardware
        """
        self._renderer.update_scene(self.data, camera=self.camera_name)
        rgb_hwc = self._renderer.render()  # (H, W, 3) uint8
        self._last_rendered_rgb = rgb_hwc
        chw_image = np.transpose(rgb_hwc, (2, 0, 1)).copy()  # (3, H, W) uint8

        v_rl_rad = self.data.jnt(self.wheel_rl_id).qvel[0]
        v_rr_rad = self.data.jnt(self.wheel_rr_id).qvel[0]
        enc_l_norm = np.float32(np.clip((v_rl_rad * 60.0 / (2.0 * math.pi)) / self.max_motor_rpm, -1.0, 1.0))
        enc_r_norm = np.float32(np.clip((v_rr_rad * 60.0 / (2.0 * math.pi)) / self.max_motor_rpm, -1.0, 1.0))
        steer_cmd_norm = np.float32(self._last_steer_cmd / self.steer_ctrlrange[1])

        accel_raw = self.data.sensor("imu_accel").data.astype(np.float32)
        gyro_raw = self.data.sensor("imu_gyro").data.astype(np.float32)

        # Normalize IMU accelerometer to standard G units (1.0 = 1G = 9.81 m/s^2)
        accel_norm = np.clip(accel_raw / 9.81, -2.0, 2.0).astype(np.float32)

        # Normalize IMU gyro angular rate by 5.0 rad/s (~286 deg/s max dynamic turning)
        gyro_norm = np.clip(gyro_raw / 5.0, -1.0, 1.0).astype(np.float32)

        if roll is None or pitch is None:
            quat = self.data.qpos[3:7]
            w, x, y, z = quat[0], quat[1], quat[2], quat[3]
            roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
            pitch = math.asin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))

        # Normalize roll and pitch by the 35 deg rollover threshold (~0.6109 rad)
        rollover_rad = math.radians(35.0)
        roll_norm = np.float32(np.clip(roll / rollover_rad, -1.0, 1.0))
        pitch_norm = np.float32(np.clip(pitch / rollover_rad, -1.0, 1.0))

        # 11-D Proprioceptive vector, all strictly scaled & bounded in [-2.0, 2.0]:
        # - enc_l_norm, enc_r_norm: [-1.0, 1.0]
        # - steer_cmd_norm: [-1.0, 1.0]
        # - accel_norm (ax, ay, az in Gs): [-2.0, 2.0], rest at [0, 0, 1.0]
        # - gyro_norm (wx, wy, wz): [-1.0, 1.0]
        # - roll_norm, pitch_norm: [-1.0, 1.0] (1.0 = rollover limit)
        proprio = np.concatenate(
            [
                [enc_l_norm, enc_r_norm],  # 2
                [steer_cmd_norm],          # 1
                accel_norm,                # 3
                gyro_norm,                 # 3
                [roll_norm, pitch_norm],   # 2
            ]
        ).astype(np.float32)

        obs = {"image": chw_image, "proprio": proprio}
        if self.use_lidar:
            obs["lidar"] = self._get_lidar_scan(num_beams=self.num_lidar_beams)

        return obs

    def _show_camera_window(self, rgb_hwc: np.ndarray, info: Optional[Dict[str, Any]] = None) -> None:
        """Render live robot eye camera frame with real-time telemetry HUD overlay."""
        try:
            import cv2
        except ImportError:
            return

        # 1. Upscale from 84x84 (or native size) to 360x360 for crisp visibility
        target_size = (360, 360)
        upscaled = cv2.resize(rgb_hwc, target_size, interpolation=cv2.INTER_NEAREST)
        bgr = cv2.cvtColor(upscaled, cv2.COLOR_RGB2BGR)

        # 2. Draw HUD header banner
        cv2.rectangle(bgr, (0, 0), (360, 48), (20, 20, 20), -1)
        cv2.putText(bgr, "JETRACER EYE (Sony IMX219)", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 255), 1, cv2.LINE_AA)

        # 3. Telemetry text
        if info:
            speed_val = info.get("speed_m_s", 0.0)
            dev_val = info.get("cross_track_error", 0.0)
            steer_val = np.degrees(info.get("steer_cmd_rad", self._last_steer_cmd))
            faults_val = info.get("fault_count", self._fault_count)
            laps_val = info.get("laps_completed", self._laps_completed)
            next_gate = info.get("next_gate", self._next_gate)
            total_gates = info.get("total_gates", len(self.gate_indices))
            cum_dist = info.get("cumulative_distance", self._cumulative_distance)
            respawned = info.get("respawned", False)
            is_wrong_way = info.get("is_wrong_way", False)

            cv2.putText(bgr, f"Spd: {speed_val:4.2f}m/s | Steer: {steer_val:+5.1f}deg", (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 255, 255), 1, cv2.LINE_AA)

            # Footer status banner
            cv2.rectangle(bgr, (0, 316), (360, 360), (20, 20, 20), -1)
            cv2.putText(bgr, f"Gate: {next_gate}/{total_gates} | Dist: {cum_dist:4.1f}m | Lap: {laps_val}", (10, 334), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 240, 200), 1, cv2.LINE_AA)

            # Prominent visual status alert (explaining misses & wrong way!)
            if is_wrong_way or respawned:
                # Red banner: Crash / boundary miss / wrong way!
                cv2.rectangle(bgr, (0, 140), (360, 180), (0, 0, 180), -1)
                if is_wrong_way:
                    cv2.putText(bgr, ">> WRONG WAY! RESPAWN <<", (25, 166), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
                else:
                    cv2.putText(bgr, ">> MISS! RESPAWN AT START <<", (25, 166), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
            elif abs(dev_val) > 0.40:
                # Yellow warning: drifting near track boundary!
                cv2.rectangle(bgr, (0, 140), (360, 180), (0, 140, 220), -1)
                cv2.putText(bgr, "!! WARNING: TRACK EDGE !!", (45, 166), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
            else:
                cv2.putText(bgr, f"Dev: {dev_val:+4.2f}m | Faults: {faults_val}", (10, 352), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 0), 1, cv2.LINE_AA)

            # Steering trajectory needle at bottom-center
            center_x = 180
            needle_len = 25
            angle_rad = -math.radians(steer_val) - math.pi / 2.0
            end_x = int(center_x + needle_len * math.cos(angle_rad))
            end_y = int(305 + needle_len * math.sin(angle_rad))
            cv2.circle(bgr, (center_x, 305), 3, (0, 255, 255), -1)
            cv2.line(bgr, (center_x, 305), (end_x, end_y), (0, 255, 255), 2, cv2.LINE_AA)

        try:
            cv2.imshow("JetRacer Eye — Front Camera (Sony IMX219)", bgr)
            cv2.waitKey(1)
        except Exception:
            pass

    def render(self) -> Optional[np.ndarray]:
        """Render front camera frame as (H, W, 3) uint8 array."""
        self._renderer.update_scene(self.data, camera=self.camera_name)
        return self._renderer.render()

    def close(self) -> None:
        """Clean up renderer and viewer resources."""
        if self._viewer is not None:
            try:
                self._viewer.close()
            except Exception:
                pass
            self._viewer = None
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        try:
            import cv2
            cv2.destroyWindow("JetRacer Eye — Front Camera (Sony IMX219)")
        except Exception:
            pass
