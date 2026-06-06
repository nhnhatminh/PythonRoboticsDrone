import os
import sys
import gymnasium as gym
import numpy as np
from gymnasium import spaces

# Định cấu hình định tuyến hệ thống để kết nối thư viện ngoài Quadrotor
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
python_robotics_path = os.path.join(
    project_root,
    "external_libs",
    "PythonRobotics",
    "AerialNavigation",
    "drone_3d_trajectory_following",
)
if python_robotics_path not in sys.path:
    sys.path.append(python_robotics_path)

from Quadrotor import Quadrotor


class FuzzyEngine:
    """Khối suy diễn mờ toán học Mamdani cấu hình tĩnh 25 luật mờ cơ sở"""

    def __init__(self):
        self.mfs = {
            "NB": [-1.0, -1.0, -0.7, -0.4],
            "NS": [-0.6, -0.3, 0.0],
            "ZE": [-0.2, 0.0, 0.2],
            "PS": [0.0, 0.3, 0.6],
            "PB": [0.4, 0.7, 1.0, 1.0],
        }
        self.labels = ["NB", "NS", "ZE", "PS", "PB"]
        self.rules = np.array(
            [
                ["NB", "NB", "NB", "NS", "ZE"],
                ["NB", "NB", "NS", "ZE", "PS"],
                ["NB", "NS", "ZE", "PS", "PB"],
                ["NS", "ZE", "PS", "PB", "PB"],
                ["ZE", "PS", "PB", "PB", "PB"],
            ]
        )

    def evaluate_mf(self, x, label):
        p = self.mfs[label]
        if len(p) == 3:
            return max(
                0.0,
                min(
                    (x - p[0]) / (p[1] - p[0]) if p[1] > p[0] else 1.0,
                    (p[2] - x) / (p[2] - p[1]) if p[2] > p[1] else 1.0,
                ),
            )
        return max(
            0.0,
            min(
                (x - p[0]) / (p[1] - p[0]) if p[1] > p[0] else 1.0,
                1.0,
                (p[3] - x) / (p[3] - p[2]) if p[3] > p[2] else 1.0,
            ),
        )

    def inference(self, e_norm, de_norm):
        fuzz_e = [self.evaluate_mf(e_norm, label) for label in self.labels]
        fuzz_de = [self.evaluate_mf(de_norm, label) for label in self.labels]
        output_activation = {label: 0.0 for label in self.labels}
        for i in range(5):
            for j in range(5):
                output_activation[self.rules[i, j]] = max(
                    output_activation[self.rules[i, j]], min(fuzz_e[i], fuzz_de[j])
                )
        samples = np.linspace(-1.0, 1.0, 21)
        num, den = 0.0, 1e-6
        for x in samples:
            combined = max(
                [min(self.evaluate_mf(x, l), output_activation[l]) for l in self.labels]
            )
            num += x * combined
            den += combined
        return num / den


class DroneFLCEnv(gym.Env):
    """Môi trường thích nghi đồng chỉnh hệ số tỷ lệ bộ điều khiển mờ qua SAC"""

    def __init__(self, render_mode=None, stress_test=False):
        super(DroneFLCEnv, self).__init__()
        self.render_mode = render_mode
        self.stress_test = stress_test
        self.fuzzy_engine = FuzzyEngine()

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(5,), dtype=np.float32
        )

        self.m, self.g, self.dt = 0.2, 9.81, 0.1
        self.target_z = 10.0
        self.c_d, self.tau = 0.05, 0.05
        self.max_thrust, self.min_thrust = 15.0, 0.0

        self.k_e = 0.5
        self.w_2 = 0.002
        self.w_du = 0.01
        self.w_3, self.w_4 = 5.0, 0.01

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
        self.current_z, self.v_z = 5.0, 0.0
        self.error_z, self.dot_error_z, self.integral_error = 5.0, 0.0, 0.0
        self.prev_u, self.steps, self.max_overshoot = 0.0, 0, 0.0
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

        # Khối giải mã hành động liên tục SAC về miền tham số mờ vật lý
        self.ke = np.interp(action[0], [-1, 1], [0.01, 1.0])
        self.kde = np.interp(action[1], [-1, 1], [0.01, 1.0])
        self.ku = np.interp(action[2], [-1, 1], [0.1, 10.0])

        e_norm = np.clip(self.error_z * self.ke, -1.0, 1.0)
        de_norm = np.clip(self.dot_error_z * self.kde, -1.0, 1.0)

        u_t = np.clip(
            self.prev_u + self.fuzzy_engine.inference(e_norm, de_norm) * self.ku,
            -15.0,
            15.0,
        )

        # Khối mô phỏng động lực học phi tuyến kết hợp nhiễu Dryden bão/lặng
        if self.stress_test:
            wind_noise = 2.0 * np.sin(self.steps * self.dt) + np.random.normal(0, 0.5)
        else:
            wind_noise = np.random.normal(0, 0.1)
            
        self.wind_noise = wind_noise
        
        target_thrust = self.m * (self.g + u_t) + wind_noise

        self.actual_thrust += (target_thrust - self.actual_thrust) * (
            self.dt / self.tau
        )
        self.actual_thrust = np.clip(
            self.actual_thrust, self.min_thrust, self.max_thrust
        )

        acc_z = (
            self.actual_thrust
            - self.c_d * np.abs(self.v_z) * self.v_z
            - self.m * self.g
        ) / self.m
        self.v_z += acc_z * self.dt
        self.current_z += self.v_z * self.dt

        if self.render_mode == "human":
            self.drone.update_pose(0.0, 0.0, self.current_z, 0.0, 0.0, 0.0)

        prev_error = self.error_z
        self.error_z = self.target_z - self.current_z
        self.dot_error_z = (self.error_z - prev_error) / self.dt
        self.integral_error = np.clip(
            self.integral_error + self.error_z * self.dt, -20.0, 20.0
        )

        diff_u = u_t - self.prev_u
        self.prev_u = u_t

        # Khối tính toán hàm thưởng cải tiến của Minh (Đã vá lỗi nhảy vọt liên tục C^0)
        if abs(self.error_z) > 2.0:
            r_precision = 1.0 - (abs(self.error_z) / 15.0)
        else:
            r_precision = np.exp(-self.k_e * abs(self.error_z)) + (
                13.0 / 15.0 - np.exp(-2.0 * self.k_e)
            )

        step_reward = r_precision - (self.w_2 * (u_t**2)) - (self.w_du * (diff_u**2))

        self.max_overshoot = max(
            self.max_overshoot, max(0.0, self.current_z - self.target_z)
        )

        # Khối kiểm định trạng thái dừng và áp bộ trừng phạt / phần thưởng biên cuối toàn vẹn
        terminated = bool(self.steps >= 200 or abs(self.error_z) > 15.0)

        if terminated:
            if abs(self.error_z) > 15.0:
                step_reward -= 1000.0
            elif self.steps >= 200:
                step_reward += 300.0
            step_reward -= self.w_3 * self.max_overshoot + self.w_4 * self.steps

        return self._get_obs(), float(step_reward), terminated, False, {}

    def render(self):
        pass
