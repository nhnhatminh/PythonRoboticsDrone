import os
import sys
import gymnasium as gym
import numpy as np
from gymnasium import spaces

# Thiết lập đường dẫn để import Quadrotor từ PythonRobotics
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


class DronePIDEnv(gym.Env):
    def __init__(self):
        super(DronePIDEnv, self).__init__()

        # Action: [Kp, Ki, Kd] cho trục Altitude (Z)
        # PPO output [-1, 1] sẽ được map sang dải PID thực tế
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

        # Observation: [error_z, velocity_z, integral_error_z]
        # Chúng ta cung cấp thêm thông tin tích phân để AI hiểu về sai số tích lũy
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(3,), dtype=np.float32
        )

        # Physical constants (Khớp với PythonRobotics)
        self.m = 0.2
        self.g = 9.81
        self.dt = 0.1
        self.target_z = 10.0  # Độ cao mục tiêu

        # QC weights
        self.w_e, self.w_u, self.w_os, self.w_ts = 1.0, 0.1, 5.0, 0.01

        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Khởi tạo lại drone tại vị trí z=5m (như trong demo gốc)
        self.drone = Quadrotor(
            x=0, y=0, z=5.0, roll=0, pitch=0, yaw=0, size=1, show_animation=False
        )

        self.current_z = 5.0
        self.v_z = 0.0
        self.error_z = self.target_z - self.current_z
        self.integral_error = 0.0
        self.prev_error = self.error_z

        self.steps = 0
        self.max_overshoot = 0.0

        return self._get_obs(), {}

    def _get_obs(self):
        return np.array([self.error_z, self.v_z, self.integral_error], dtype=np.float32)

    def step(self, action):
        self.steps += 1

        # 1. Denormalize Action (Mapping Kp, Ki, Kd)
        kp = (action[0] + 1.0) * 5.0  # [0, 10]
        ki = (action[1] + 1.0) * 0.05  # [0, 0.1]
        kd = (action[2] + 1.0) * 2.5  # [0, 5]

        # 2. PID Calculation
        self.error_z = self.target_z - self.current_z
        self.integral_error += self.error_z * self.dt
        derivative = (self.error_z - self.prev_error) / self.dt

        # Công thức Thrust kết hợp Feedforward (mg) và PID
        # u = m * (g + Kp*e + Ki*integral + Kd*dot_e)
        thrust = self.m * (
            self.g + kp * self.error_z + ki * self.integral_error + kd * derivative
        )

        # 3. Environmental Disturbance (Gió tạt ngang/đứng ngẫu nhiên)
        # Mô phỏng nhiễu động khí động học theo phạm vi đề tài
        wind_noise = np.random.normal(0, 0.1)
        thrust += wind_noise

        # 4. Physics Update (Sử dụng hàm update_pose từ Quadrotor.py)
        # Lưu ý: Ở Task 1, chúng ta tạm giữ các trục khác (Roll, Pitch, Yaw) bằng 0
        # để tập trung vào bài toán Altitude Hold.
        acc_z = (thrust / self.m) - self.g
        self.v_z += acc_z * self.dt
        self.current_z += self.v_z * self.dt

        self.drone.update_pose(0, 0, self.current_z, 0, 0, 0)

        # 5. Quality Cost (QC) Reward Calculation
        # Phạt sai số và năng lượng tiêu thụ
        reward = -(self.w_e * abs(self.error_z) + self.w_u * np.sum(action**2))

        # Tính toán vọt lố (Overshoot)
        overshoot = self.current_z - self.target_z
        self.max_overshoot = max(self.max_overshoot, overshoot)

        # 6. Termination Logic
        self.prev_error = self.error_z
        terminated = bool(self.steps >= 200 or abs(self.error_z) > 15.0)

        if terminated:
            # Terminal penalty cho OS và Ts
            reward -= self.w_os * max(0, self.max_overshoot) + self.w_ts * self.steps

        return self._get_obs(), float(reward), terminated, False, {}

    def render(self):
        # Gọi hàm hiển thị của object Quadrotor
        # Trong Quadrotor.py thường có hàm vẽ bằng matplotlib
        pass
