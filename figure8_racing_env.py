"""
Figure-8 Racing Lines RL Environment for Waveshare JetRacer.

Physically grounded to real Waveshare JetRacer hardware:
| Component         | Control Input               | Feedback Available               |
|-------------------|-----------------------------|----------------------------------|
| Left rear motor   | Target RPM / Velocity       | Left Encoder RPM                 |
| Right rear motor  | Target RPM / Velocity       | Right Encoder RPM                |
| Front steering    | Servo PWM / Position target | Commanded Servo Angle (No encoder)|
| IMU (MPU9250)     | None (passive sensor)       | Angular vel, Accel, Orientation  |
| RPLIDAR A1        | None (passive sensor)       | 360-degree planar range scan     |

Reward Formulation:
- Constant time penalty (-1.0 / sec) to drive minimum lap times
- Out-of-bounds line departure penalty (-15.0) with immediate reset to start line
- Forward progress reward along optimal figure-8 racing line tangent
- Full clean lap completion bonus (+100.0)
- Racing line centering bonus (Gaussian on cross-track error)
- Smooth action regularization (penalizing high-frequency steering chatter)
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


class Figure8RacingEnv(gym.Env if gym is not None else object):
    """
    Figure-8 Racing Line Environment for Waveshare JetRacer.
    Adheres strictly to the Farama Gymnasium API.
    """

    metadata = {
        "render_modes": ["rgb_array", "human"],
        "render_fps": 10,
    }

    def __init__(
        self,
        scene_xml: Optional[str] = None,
        action_mode: str = "unified",  # 'unified' (2-DOF: [steer, throttle]) or 'dual_motor' (3-DOF: [steer, left_rpm, right_rpm])
        control_freq: Optional[float] = 10.0,
        frame_skip: Optional[int] = None,
        penalty_per_step: float = 1.0,  # -1.0 penalty for each timestep
        reset_on_fault: bool = True,  # Going out of bounds or crashing resets position to start without terminating
        out_of_bounds_dist: float = 0.55,
        use_shaping: bool = False,
        progress_scale: float = 1.5,
        centering_scale: float = 0.3,
        action_smoothness_scale: float = 0.005,
        max_episode_steps: int = 1500,
        num_lidar_beams: int = 36,
        max_lidar_dist: float = 12.0,
        max_motor_rpm: float = 350.0,
        gui: bool = False,
        render_mode: Optional[str] = None,
        camera_name: str = "front_camera",
        camera_width: int = 84,
        camera_height: int = 84,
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
        self.progress_scale = progress_scale
        self.centering_scale = centering_scale
        self.action_smoothness_scale = action_smoothness_scale
        self.max_episode_steps = max_episode_steps
        self.num_lidar_beams = num_lidar_beams
        self.max_lidar_dist = max_lidar_dist
        self.max_motor_rpm = max_motor_rpm
        # Convert max RPM to wheel rad/s: rad/s = RPM * 2*pi / 60
        self.max_wheel_rad_s = max_motor_rpm * (2.0 * math.pi / 60.0)  # ~36.65 rad/s

        self.gui = gui
        self.render_mode = render_mode
        self.camera_name = camera_name
        self.camera_width = camera_width
        self.camera_height = camera_height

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
        self.lidar_site_id = self.model.site("lidar_site").id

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

        # Precompute Dense Figure-8 Waypoints (Lemniscate of Gerono)
        self._init_racing_line()

        # Action Space definition
        if self.action_mode == "unified":
            # 2-DOF: [steering_pwm, target_rpm]
            # a[0] -> Steering angle [-0.42, 0.42] rad (+Left, -Right)
            # a[1] -> Throttle Target RPM [-0.3, 1.0] -> [-100, 350] RPM
            self.action_space = spaces.Box(
                low=np.array([-1.0, -1.0], dtype=np.float32),
                high=np.array([1.0, 1.0], dtype=np.float32),
                dtype=np.float32,
            )
        else:
            # 3-DOF: [steering_pwm, left_target_rpm, right_target_rpm]
            # Allows policy to discover electronic differential & torque vectoring
            self.action_space = spaces.Box(
                low=np.array([-1.0, -1.0, -1.0], dtype=np.float32),
                high=np.array([1.0, 1.0, 1.0], dtype=np.float32),
                dtype=np.float32,
            )

        # Observation Space (51-D continuous, normalized & bounded):
        # - 36: RPLIDAR A1 range readings normalized [0, 1]
        # - 2: Rear motor encoder RPMs (Left, Right) normalized [-1, 1]
        # - 1: Commanded steering servo angle normalized [-1, 1]
        # - 3: IMU linear acceleration in standard Gs [-2, 2] (resting at [0, 0, 1])
        # - 3: IMU angular velocity / gyro normalized by 5.0 rad/s [-1, 1]
        # - 2: IMU attitude (roll, pitch) normalized by 35 deg rollover limit [-1, 1]
        # - 1: Vehicle forward speed normalized by 2.0 m/s [-1, 1]
        # - 1: Signed cross-track error normalized by track half-width 0.55m [-1.5, 1.5]
        # - 2: Heading alignment [cos(dtheta), sin(dtheta)] on unit circle [-1, 1]
        self.observation_space = spaces.Box(
            low=-2.0,
            high=2.0,
            shape=(51,),
            dtype=np.float32,
        )

        # Offscreen renderer
        self._renderer: Optional[mujoco.Renderer] = None
        if self.render_mode == "rgb_array":
            self._renderer = mujoco.Renderer(
                self.model,
                height=self.camera_height,
                width=self.camera_width,
            )

        # GUI Viewer (passive 3D desktop window)
        self._viewer = None
        if self.gui:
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

        # Tangents
        dx = 3.6 * np.cos(self.t_arr)
        dy = 3.4 * np.cos(2.0 * self.t_arr)
        lengths = np.hypot(dx, dy)
        self.tangents = np.column_stack([dx / lengths, dy / lengths])

        # Segment arc lengths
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

    def _respawn_car(self, randomize: bool = False) -> None:
        """Reset car pose to start line without terminating the episode."""
        yaw_0 = math.atan2(3.4, 3.6)
        if randomize:
            x_pos = float(np.random.uniform(-0.06, 0.06))
            y_pos = float(np.random.uniform(-0.06, 0.06))
            yaw = yaw_0 + float(np.random.uniform(-0.03, 0.03))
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
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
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

        # Motor encoder RPMs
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

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute one control step on the Figure-8 racing circuit."""
        self._step_count += 1
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)

        # Scale action to physical actuator inputs
        # 1. Steering servo PWM position command [-1, 1] -> [-0.42, 0.42] rad
        steer_cmd = float(action[0] * self.steer_ctrlrange[1])
        self._last_steer_cmd = steer_cmd
        self.data.ctrl[self.act_steer_id] = steer_cmd

        # 2. Motor Target RPM -> Wheel rad/s conversion
        if self.action_mode == "unified":
            # action[1]: [-1, 1] mapped to [-100, 350] Target RPM
            if action[1] >= 0.0:
                target_rpm = float(action[1] * self.max_motor_rpm)
            else:
                target_rpm = float(action[1] * 100.0)
            target_rad_s = float(target_rpm * 2.0 * math.pi / 60.0)
            self.data.ctrl[self.act_rl_drive_id] = target_rad_s
            self.data.ctrl[self.act_rr_drive_id] = target_rad_s
        else:
            # Independent Left & Right Motor Target RPMs (torque vectoring)
            target_l_rpm = float(action[1] * self.max_motor_rpm) if action[1] >= 0 else float(action[1] * 100.0)
            target_r_rpm = float(action[2] * self.max_motor_rpm) if action[2] >= 0 else float(action[2] * 100.0)
            self.data.ctrl[self.act_rl_drive_id] = float(target_l_rpm * 2.0 * math.pi / 60.0)
            self.data.ctrl[self.act_rr_drive_id] = float(target_r_rpm * 2.0 * math.pi / 60.0)

        # Advance physics sub-steps
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        # GUI sync if live viewer active
        if self._viewer is not None and self._viewer.is_running():
            self._viewer.sync()

        # Vehicle pose & orientation
        car_pos = self.data.qpos[0:2]
        car_z = self.data.qpos[2]
        quat = self.data.qpos[3:7]
        w, x, y, z = quat[0], quat[1], quat[2], quat[3]

        roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
        pitch = math.asin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
        yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

        # Closest waypoint on racing line using forward local window (no branch hopping)
        closest_idx = self._find_closest_waypoint(car_pos)
        wp = self.waypoints[closest_idx]
        tangent = self.tangents[closest_idx]

        # Signed cross-track error (positive = left of line)
        normal = np.array([-tangent[1], tangent[0]])
        cross_track_error = float(np.dot(car_pos - wp, normal))

        # Heading error relative to track tangent
        tangent_yaw = math.atan2(tangent[1], tangent[0])
        yaw_diff = (yaw - tangent_yaw + math.pi) % (2.0 * math.pi) - math.pi

        # Forward velocity along track direction
        v_world = self.data.qvel[0:2]
        v_tangent = float(np.dot(v_world, tangent))
        speed_m_s = float(np.linalg.norm(v_world))

        # Real motor feedback: Encoder RPM
        enc_l_rpm = float(self.data.jnt(self.wheel_rl_id).qvel[0] * 60.0 / (2.0 * math.pi))
        enc_r_rpm = float(self.data.jnt(self.wheel_rr_id).qvel[0] * 60.0 / (2.0 * math.pi))

        # Racing line progress calculation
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

        # Check for genuine lap completion:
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
        # Wrong-way driving: reversing along track or pointed 110+ deg backwards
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
            r_progress = self.progress_scale * max(0.0, v_tangent) * self.dt
            r_center = self.centering_scale * math.exp(-4.0 * (cross_track_error ** 2))
            r_heading = 0.15 * math.cos(yaw_diff)
            r_lap = self.lap_bonus if lap_completed else 0.0
            action_diff = float(np.sum((action - self._prev_action) ** 2))
            r_smooth = -self.action_smoothness_scale * action_diff
            reward += (r_progress + r_center + r_heading + r_lap + r_smooth)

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
        obs = self._get_obs(cross_track_error, yaw_diff, roll, pitch)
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
            "is_fault": is_fault,
            "respawned": respawned,
            "fault_count": self._fault_count,
            "lap_completed": lap_completed,
            "laps_completed": self._laps_completed,
            "lap_progress_pct": float(closest_idx / self.num_points * 100.0),
            "step_count": self._step_count,
            "control_freq_hz": self.control_freq,
            "elapsed_time_sec": float(self._step_count * self.dt),
            "reward_breakdown": {
                "step_penalty": r_step,
            },
        }

        return obs, reward, terminated, truncated, info

    def _get_obs(
        self,
        cross_track_error: Optional[float] = None,
        yaw_diff: Optional[float] = None,
        roll: Optional[float] = None,
        pitch: Optional[float] = None,
    ) -> np.ndarray:
        """
        Construct 51-D vector observation strictly matching physical JetRacer telemetry:
        - 36 RPLIDAR A1 range beams normalized [0, 1]
        - 2 Rear encoder RPMs (Left, Right) normalized [0, 1]
        - 1 Commanded steering servo angle (no physical knuckle encoder on real car)
        - 3 IMU linear acceleration (ax, ay, az in m/s^2)
        - 3 IMU angular velocity / gyro (wx, wy, wz in rad/s)
        - 2 IMU attitude (roll, pitch in radians)
        - 1 Vehicle forward speed (m/s)
        - 1 Signed cross-track error to racing line (meters)
        - 2 Heading alignment [cos(dtheta), sin(dtheta)]
        """
        # 1. 36-beam planar RPLIDAR A1 range readings normalized [0, 1]
        lidar_ranges = self._get_lidar_scan(num_beams=self.num_lidar_beams)

        # 2. Rear motor encoder RPMs normalized by max_motor_rpm
        v_rl_rad = self.data.jnt(self.wheel_rl_id).qvel[0]
        v_rr_rad = self.data.jnt(self.wheel_rr_id).qvel[0]
        enc_l_norm = np.float32(np.clip((v_rl_rad * 60.0 / (2.0 * math.pi)) / self.max_motor_rpm, -1.0, 1.0))
        enc_r_norm = np.float32(np.clip((v_rr_rad * 60.0 / (2.0 * math.pi)) / self.max_motor_rpm, -1.0, 1.0))

        # 3. Commanded steering servo angle (scaled [-1, 1])
        steer_cmd_norm = np.float32(self._last_steer_cmd / self.steer_ctrlrange[1])

        # 4. IMU Accelerometer & Gyro (normalized)
        accel_raw = self.data.sensor("imu_accel").data.astype(np.float32)
        gyro_raw = self.data.sensor("imu_gyro").data.astype(np.float32)
        accel_norm = np.clip(accel_raw / 9.81, -2.0, 2.0).astype(np.float32)
        gyro_norm = np.clip(gyro_raw / 5.0, -1.0, 1.0).astype(np.float32)

        # 5. IMU roll and pitch orientation (normalized by 35 deg rollover threshold)
        quat = self.data.qpos[3:7]
        if roll is None or pitch is None:
            w, x, y, z = quat[0], quat[1], quat[2], quat[3]
            roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
            pitch = math.asin(np.clip(2.0 * (w * y - z * x), -1.0, 1.0))
        rollover_rad = math.radians(35.0)
        roll_norm = np.float32(np.clip(roll / rollover_rad, -1.0, 1.0))
        pitch_norm = np.float32(np.clip(pitch / rollover_rad, -1.0, 1.0))
        imu_orientation = np.array([roll_norm, pitch_norm], dtype=np.float32)

        # 6. Local vehicle forward speed (normalized by top speed ~2.0 m/s)
        linvel_world = self.data.qvel[0:3]
        rot_mat = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(rot_mat, quat)
        r = rot_mat.reshape(3, 3)
        local_vel = (r.T @ linvel_world).astype(np.float32)
        v_forward = local_vel[0]
        v_forward_norm = np.float32(np.clip(v_forward / 2.0, -1.0, 1.0))

        # 7. Racing line errors (cross_track_error normalized by track half-width)
        if cross_track_error is None or yaw_diff is None:
            car_pos = self.data.qpos[0:2]
            w, x, y, z = quat[0], quat[1], quat[2], quat[3]
            yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
            dists_sq = np.sum((self.waypoints - car_pos) ** 2, axis=1)
            closest_idx = int(np.argmin(dists_sq))
            wp = self.waypoints[closest_idx]
            tangent = self.tangents[closest_idx]
            normal = np.array([-tangent[1], tangent[0]])
            cross_track_error = float(np.dot(car_pos - wp, normal))
            tangent_yaw = math.atan2(tangent[1], tangent[0])
            yaw_diff = (yaw - tangent_yaw + math.pi) % (2.0 * math.pi) - math.pi

        cte_norm = np.float32(np.clip(cross_track_error / self.out_of_bounds_dist, -1.5, 1.5))
        racing_line_feats = np.array(
            [
                cte_norm,
                math.cos(yaw_diff),
                math.sin(yaw_diff),
            ],
            dtype=np.float32,
        )

        obs = np.concatenate(
            [
                lidar_ranges,               # 36 in [0, 1]
                [enc_l_norm, enc_r_norm],   # 2  in [-1, 1]
                [steer_cmd_norm],           # 1  in [-1, 1]
                accel_norm,                 # 3  in [-2, 2] (rest at [0, 0, 1])
                gyro_norm,                  # 3  in [-1, 1]
                imu_orientation,            # 2  in [-1, 1]
                [v_forward_norm],           # 1  in [-1, 1]
                racing_line_feats,          # 3  in [-1.5, 1.5] and [-1, 1]
            ]
        ).astype(np.float32)

        return obs

    def _get_lidar_scan(self, num_beams: int = 36) -> np.ndarray:
        """Fast 2D planar LiDAR raycasting using native mujoco.mj_ray."""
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

    def render(self) -> Optional[np.ndarray]:
        """Render front camera frame as (H, W, 3) uint8 array."""
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(
                    self.model,
                    height=self.camera_height,
                    width=self.camera_width,
                )
            self._renderer.update_scene(self.data, camera=self.camera_name)
            return self._renderer.render()
        return None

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
