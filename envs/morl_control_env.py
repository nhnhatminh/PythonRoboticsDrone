import os
import sys
import gymnasium as gym
import numpy as np
import scipy.linalg as la
from gymnasium import spaces

# Cấu hình đường dẫn module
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


class FuzzyEngine:
    """Logic mờ cho FLC"""

    def __init__(self):
        # Khởi tạo Membership Functions
        self.mfs = {
            "NB": [-1.0, -1.0, -0.7, -0.4],
            "NS": [-0.6, -0.3, 0.0],
            "ZE": [-0.2, 0.0, 0.2],
            "PS": [0.0, 0.3, 0.6],
            "PB": [0.4, 0.7, 1.0, 1.0],
        }
        self.labels = ["NB", "NS", "ZE", "PS", "PB"]
        # Ma trận luật mờ
        self.rules = np.array(
            [
                ["NB", "NB", "NB", "NS", "ZE"],
                ["NB", "NB", "NS", "ZE", "PS"],
                ["NB", "NS", "ZE", "PS", "PB"],
                ["NS", "ZE", "PS", "PB", "PB"],
                ["ZE", "PS", "PB", "PB", "PB"],
            ]
        )

    def _evaluate_mf(self, x, label):
        p = self.mfs[label]
        # Tránh chia cho 0
        eps = 1e-9

        if len(p) == 3:  # Tam giác
            den1 = (p[1] - p[0]) if (p[1] - p[0]) != 0 else eps
            den2 = (p[2] - p[1]) if (p[2] - p[1]) != 0 else eps
            return max(0, min((x - p[0]) / den1, (p[2] - x) / den2))
        else:  # Hình thang
            den1 = (p[1] - p[0]) if (p[1] - p[0]) != 0 else eps
            den2 = (p[3] - p[2]) if (p[3] - p[2]) != 0 else eps
            return max(0, min((x - p[0]) / den1, 1, (p[3] - x) / den2))

    def inference(self, e, de):
        # Tính độ khớp
        f_e = [self._evaluate_mf(e, l) for l in self.labels]
        f_de = [self._evaluate_mf(de, l) for l in self.labels]

        out_act = {l: 0.0 for l in self.labels}
        for i in range(5):
            for j in range(5):
                rule_output = self.rules[i, j]
                weight = min(f_e[i], f_de[j])
                out_act[rule_output] = max(out_act[rule_output], weight)

        # Giải mờ (Centroid)
        samples = np.linspace(-1, 1, 21)
        num, den = 0.0, 1e-9
        for x in samples:
            mu = max([min(self._evaluate_mf(x, l), out_act[l]) for l in self.labels])
            num += x * mu
            den += mu
        return num / den


class MORLControlEnv(gym.Env):
    """Môi trường MORL cho Quadrotor"""

    def __init__(self, render_mode=None, stress_test=False):
        super(MORLControlEnv, self).__init__()
        self.render_mode = render_mode
        self.stress_test = stress_test

        self.fuzzy_engine = FuzzyEngine()

        # Hành động từ SAC
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

        # Trạng thái (13D)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(13,), dtype=np.float32
        )

        # Hằng số
        self.m, self.g, self.dt, self.target_z = 0.2, 9.81, 0.1, 10.0
        self.k_e, self.lambda_w = 0.5, 0.5

        # LQR
        self.A = np.array([[0, 1, 0], [0, 0, 0], [1, 0, 0]], dtype=np.float32)
        self.B = np.array([[0], [-1.0 / self.m], [0]], dtype=np.float32)
        self.Q_base = np.diag([0.0044, 0.04, 0.0025])
        self.R_base = np.array([[0.0044]])

        # Vector ưu tiên
        self.current_omega = np.array([0.33, 0.33, 0.34], dtype=np.float32)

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
        self.prev_weights = np.array([0.333, 0.333, 0.334], dtype=np.float32)

        # Lấy mẫu phân phối Dirichlet
        if options and "omega" in options:
            self.current_omega = np.array(options["omega"], dtype=np.float32)
        else:
            self.current_omega = np.random.dirichlet([1.0, 1.0, 1.0]).astype(np.float32)

        self.u_proposals = self._get_expert_proposals()
        return self._get_obs(), {}

    def _get_obs(self):
        physical_state = np.concatenate(
            [
                [self.error_z, self.dot_error_z, self.integral_error, self.current_z],
                self.u_proposals,
                self.prev_weights,
            ]
        )
        return np.concatenate([physical_state, self.current_omega]).astype(np.float32)

    def _get_expert_proposals(self):
        """Tính lực đẩy từ chuyên gia"""
        # PID
        u_pid = (
            5.65 * self.error_z + 0.074 * self.integral_error + 2.95 * self.dot_error_z
        )

        # FLC
        e_norm = np.clip(self.error_z * 0.1, -1, 1)
        de_norm = np.clip(self.dot_error_z * 0.2, -1, 1)
        u_flc = self.prev_u + (self.fuzzy_engine.inference(e_norm, de_norm) * 5.0)

        # LQR
        X = np.array([[self.error_z], [self.dot_error_z], [self.integral_error]])
        try:
            P = la.solve_continuous_are(self.A, self.B, self.Q_base, self.R_base)
            K = np.linalg.inv(self.R_base) @ self.B.T @ P
            u_lqr = (-(K @ X)[0, 0]) / self.m
        except:
            u_lqr = 0.0

        return np.array([u_pid, u_flc, u_lqr], dtype=np.float32)

    def step(self, action):
        self.steps += 1

        # Softmax Blending
        exp_a = np.exp(action)
        weights = exp_a / np.sum(exp_a)

        self.u_proposals = self._get_expert_proposals()
        u_total = np.dot(weights, self.u_proposals)
        u_total = np.clip(u_total, -15.0, 15.0)

        thrust = self.m * (self.g + u_total)

        # Nhiễu động
        if self.stress_test:
            thrust += 2.0 * np.sin(self.steps * self.dt) + np.random.normal(0, 0.5)
        else:
            thrust += np.random.normal(0, 0.1)

        acc_z = (thrust / self.m) - self.g
        self.v_z += acc_z * self.dt
        self.current_z += self.v_z * self.dt

        if self.render_mode == "human":
            self.drone.update_pose(0, 0, self.current_z, 0, 0, 0)

        # Cập nhật sai số
        prev_error = self.error_z
        self.error_z = self.target_z - self.current_z
        self.dot_error_z = (self.error_z - prev_error) / self.dt
        self.integral_error = np.clip(
            self.integral_error + self.error_z * self.dt, -20.0, 20.0
        )

        # Vectorized Reward
        # Độ chính xác
        r_precision = np.exp(-self.k_e * abs(self.error_z))
        if abs(self.error_z) < 2.0:
            r_precision += 2.0

        # Năng lượng
        r_energy = -(u_total**2) / 225.0

        # Độ mượt
        diff_u = (u_total - self.prev_u) ** 2
        weight_jump = np.sum((weights - self.prev_weights) ** 2)
        r_smoothness = -(diff_u + self.lambda_w * weight_jump)

        vector_reward = np.array(
            [r_precision, r_energy, r_smoothness], dtype=np.float32
        )

        # Vô hướng hóa reward
        scalar_reward = float(np.dot(self.current_omega, vector_reward))

        self.prev_u = u_total
        self.prev_weights = weights
        self.max_overshoot = max(
            self.max_overshoot, max(0, self.current_z - self.target_z)
        )

        # Điều kiện dừng
        terminated = bool(self.steps >= 200 or abs(self.error_z) > 15.0)
        if terminated and abs(self.error_z) > 15.0:
            scalar_reward -= 500.0  # Phạt lỗi

        return (
            self._get_obs(),
            scalar_reward,
            terminated,
            False,
            {
                "vector_reward": vector_reward,
                "weights": weights,
                "omega": self.current_omega,
            },
        )
