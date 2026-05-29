import os
import sys
import gymnasium as gym
import numpy as np
from gymnasium import spaces

# Cấu hình đường dẫn import Quadrotor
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
    def __init__(self, render_mode=None, stress_test=False):
        super(DronePIDEnv, self).__init__()
        self.render_mode = render_mode
        self.stress_test = stress_test

        # Action: a_t = [Kp, Ki, Kd]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

        # State s_t = [e(t), dot_e(t), int_e(t), z(t), actual_thrust]
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(5,), dtype=np.float32
        )

        # Hằng số vật lý
        self.m = 0.2
        self.g = 9.81
        self.dt = 0.1
        self.target_z = 10.0

        # Hệ số phi tuyến
        self.c_d = 0.05
        self.tau = 0.05
        self.max_thrust = 15.0
        self.min_thrust = 0.0  # Lực đẩy không âm theo thực tế vật lý

        # Trọng số Quality Cost (Đã hiệu chỉnh thang đo tránh che lấp gradient)
        self.k_e = 0.5
        self.w_2 = 0.002  # Giảm phạt để tránh triệt tiêu hành động Kp, Kd
        self.w_du = 0.01  # Giảm phạt để mượt hóa biến thiên thay vì tắt khâu vi phân
        self.w_3 = 5.0
        self.w_4 = 0.01

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        show_anim = self.render_mode == "human"
        self.drone = Quadrotor(
            x=0, y=0, z=5.0, roll=0, pitch=0, yaw=0, size=1, show_animation=show_anim
        )

        self.current_z = 5.0
        self.v_z = 0.0

        # Khởi tạo trạng thái
        self.error_z = self.target_z - self.current_z
        self.dot_error_z = 0.0
        self.integral_error = 0.0

        # Khởi tạo tham số QC
        self.prev_u = 0.0
        self.steps = 0
        self.max_overshoot = 0.0
        self.actual_thrust = self.m * self.g

        return self._get_obs(), {}

    def _get_obs(self):
        return np.array(
            [
                self.error_z,
                self.dot_error_z,
                self.integral_error,
                self.current_z,
                getattr(self, "actual_thrust", 0.0),
            ],
            dtype=np.float32,
        )

    def step(self, action):
        self.steps += 1

        # 1. Giải mã hệ số PID
        kp = (action[0] + 1.0) * 5.0
        ki = (action[1] + 1.0) * 0.05
        kd = (action[2] + 1.0) * 2.5

        # 2. Cập nhật sai số
        prev_error = self.error_z
        self.error_z = self.target_z - self.current_z
        self.integral_error += self.error_z * self.dt
        self.integral_error = np.clip(self.integral_error, -20.0, 20.0)  # Anti-windup

        self.dot_error_z = (self.error_z - prev_error) / self.dt

        # Tín hiệu điều khiển PID (Đã xóa dòng trùng lặp)
        u_t = kp * self.error_z + ki * self.integral_error + kd * self.dot_error_z
        target_thrust = self.m * (self.g + u_t)

        # 3. Thêm nhiễu bão môi trường
        if self.stress_test:
            time_t = self.steps * self.dt
            wind_noise = 2.0 * np.sin(time_t) + np.random.normal(0, 0.5)
        else:
            wind_noise = np.random.normal(0, 0.1)
        target_thrust += wind_noise

        # Trễ cơ cấu chấp hành bậc 1
        self.actual_thrust += (target_thrust - self.actual_thrust) * (
            self.dt / self.tau
        )

        # Bão hòa lực đẩy động cơ
        self.actual_thrust = np.clip(
            self.actual_thrust, self.min_thrust, self.max_thrust
        )

        # Lực cản khí động học phi tuyến
        drag_force = -self.c_d * np.abs(self.v_z) * self.v_z
        net_force = self.actual_thrust + drag_force - (self.m * self.g)
        acc_z = net_force / self.m

        # 4. Cập nhật trạng thái vật lý
        self.v_z += acc_z * self.dt
        self.current_z += self.v_z * self.dt

        if self.render_mode == "human":
            self.drone.update_pose(0, 0, self.current_z, 0, 0, 0)

        # 5. Tính toán hàm phần thưởng QC thích nghi
        delta_u = u_t - self.prev_u
        self.prev_u = u_t

        # Tuyến tính hóa dốc gradient dải xa để kích hoạt Kp, Kd sớm
        if abs(self.error_z) > 2.0:
            r_precision = 1.0 - (abs(self.error_z) / 15.0)
        else:
            r_precision = np.exp(-self.k_e * abs(self.error_z)) + 2.0

        step_reward = r_precision - (self.w_2 * (u_t**2)) - (self.w_du * (delta_u**2))

        # Theo dõi độ vọt lố cực đại
        overshoot = max(0, self.current_z - self.target_z)
        self.max_overshoot = max(self.max_overshoot, overshoot)

        # 6. Kiểm tra trạng thái dừng chu kỳ & Phạt biên cuối
        terminated = bool(self.steps >= 200 or abs(self.error_z) > 15.0)

        if terminated:
            terminal_penalty = (self.w_3 * self.max_overshoot) + (self.w_4 * self.steps)
            step_reward -= terminal_penalty

        return self._get_obs(), float(step_reward), terminated, False, {}

    def render(self):
        pass
