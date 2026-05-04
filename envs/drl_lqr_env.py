import os
import sys
import gymnasium as gym
import numpy as np
import scipy.linalg as la
from gymnasium import spaces

# Cấu hình đường dẫn thư viện PythonRobotics
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
python_robotics_path = os.path.join(
    project_root,
    "external_libs",
    "PythonRobotics",
    "AerialNavigation",
    "drone_3d_trajectory_following",
)
sys.path.append(python_robotics_path)

from Quadrotor import Quadrotor


class DroneLQREnv(gym.Env):
    def __init__(self, render_mode=None, stress_test=False):
        super(DroneLQREnv, self).__init__()
        self.render_mode = render_mode
        self.stress_test = stress_test

        # Action: alpha [Q1, Q2, Q3, R] trong dải [-1, 1]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)

        # State: [e_z, de_z, integral_e, z_current]
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(4,), dtype=np.float32
        )

        # Hằng số vật lý
        self.m, self.g, self.dt = 0.2, 9.81, 0.1
        self.target_z = 10.0

        # Ma trận động học A (3x3) và B (3x1) cho trục Z (X = [e_z, dot_e_z, int_e]^T)
        self.A = np.array(
            [[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32
        )

        self.B = np.array([[0.0], [-1.0 / self.m], [0.0]], dtype=np.float32)

        # Ma trận trọng số cơ sở (Bryson's Rule)
        self.Q_base = np.diag([0.0044, 0.04, 0.0025])
        self.R_base = np.array([[0.0044]])

        # Trọng số Quality Cost (QC)
        self.k_e, self.w_2, self.w_du, self.w_3, self.w_4 = 0.5, 0.05, 0.01, 5.0, 0.01

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.drone = Quadrotor(
            x=0,
            y=0,
            z=5.0,
            roll=0,
            pitch=0,
            yaw=0,
            size=1,
            show_animation=(self.render_mode == "human"),
        )
        self.current_z = 5.0
        self.v_z = 0.0
        self.error_z = self.target_z - self.current_z
        self.dot_error_z = 0.0
        self.integral_error = 0.0
        self.prev_u = 0.0
        self.steps = 0
        self.max_overshoot = 0.0
        return self._get_obs(), {}

    def _get_obs(self):
        return np.array(
            [self.error_z, self.dot_error_z, self.integral_error, self.current_z],
            dtype=np.float32,
        )

    def step(self, action):
        self.steps += 1

        # 1. Giải mã Action thành Scaling Factors [0.1, 10.0]
        alpha_q1 = np.interp(action[0], [-1, 1], [0.1, 10.0])
        alpha_q2 = np.interp(action[1], [-1, 1], [0.1, 10.0])
        alpha_q3 = np.interp(action[2], [-1, 1], [0.1, 10.0])
        alpha_r = np.interp(action[3], [-1, 1], [0.1, 10.0])

        # 2. Xây dựng ma trận Q_t, R_t
        Q_t = np.diag(
            [
                alpha_q1 * self.Q_base[0, 0],
                alpha_q2 * self.Q_base[1, 1],
                alpha_q3 * self.Q_base[2, 2],
            ]
        )
        R_t = np.array([[alpha_r * self.R_base[0, 0]]])

        # 3. Base-Agent: Giải phương trình Riccati (CARE)
        X_state = np.array([[self.error_z], [self.dot_error_z], [self.integral_error]])
        try:
            S = la.solve_continuous_are(self.A, self.B, Q_t, R_t)
            K = np.linalg.inv(R_t) @ self.B.T @ S
            delta_u = -(K @ X_state)[0, 0]
        except la.LinAlgError:
            # Fallback khi lỗi Singular matrix
            delta_u = 0.0

        # 4. Ánh xạ lực (N) thành gia tốc chỉ huy (u_t)
        u_t = delta_u / self.m
        u_t = np.clip(u_t, -15.0, 15.0)

        # Tính lực đẩy (bù trọng lực)
        thrust = self.m * (self.g + u_t)

        # Thêm nhiễu môi trường
        if self.stress_test:
            time_t = self.steps * self.dt
            wind_noise = 2.0 * np.sin(time_t) + np.random.normal(0, 0.5)
        else:
            wind_noise = np.random.normal(0, 0.1)

        thrust += wind_noise
        acc_z = (thrust / self.m) - self.g
        self.v_z += acc_z * self.dt
        self.current_z += self.v_z * self.dt

        if self.render_mode == "human":
            self.drone.update_pose(0, 0, self.current_z, 0, 0, 0)

        # Cập nhật sai số
        prev_error = self.error_z
        self.error_z = self.target_z - self.current_z
        self.dot_error_z = (self.error_z - prev_error) / self.dt
        self.integral_error += self.error_z * self.dt

        # Anti-Windup: Giới hạn tích phân
        self.integral_error = np.clip(self.integral_error, -20.0, 20.0)

        # 5. Tính Reward (Quality Cost)
        diff_u = u_t - self.prev_u
        self.prev_u = u_t

        step_reward = (
            np.exp(-self.k_e * abs(self.error_z))
            - (self.w_2 * (u_t**2))
            - (self.w_du * (diff_u**2))
        )

        # Thưởng khi bám sát mục tiêu
        if abs(self.error_z) < 2.0:
            step_reward += 2.0

        self.max_overshoot = max(
            self.max_overshoot, max(0, self.current_z - self.target_z)
        )
        terminated = bool(self.steps >= 200 or abs(self.error_z) > 15.0)

        if terminated:
            if abs(self.error_z) > 15.0:
                step_reward -= 1000.0  # Phạt Out-of-bounds
            elif self.steps >= 200:
                step_reward += 300.0  # Thưởng sinh tồn

            # Phạt Overshoot và Thời gian
            step_reward -= self.w_3 * self.max_overshoot + self.w_4 * self.steps

        return self._get_obs(), float(step_reward), terminated, False, {}
