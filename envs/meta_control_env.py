import os
import sys
import gymnasium as gym
import numpy as np
import scipy.linalg as la
from gymnasium import spaces

# Cấu hình đường dẫn import Quadrotor từ PythonRobotics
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
    """Fuzzy Logic Engine kế thừa từ Task 2 để phục vụ chuyên gia FLC"""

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
        params = self.mfs[label]
        if len(params) == 3:
            a, b, c = params
            return max(
                0,
                min(
                    (x - a) / (b - a) if b > a else 1, (c - x) / (c - b) if c > b else 1
                ),
            )
        else:
            a, b, c, d = params
            return max(
                0,
                min(
                    (x - a) / (b - a) if b > a else 1,
                    1,
                    (d - x) / (d - c) if d > c else 1,
                ),
            )

    def inference(self, e_norm, de_norm):
        fuzz_e = [self.evaluate_mf(e_norm, label) for label in self.labels]
        fuzz_de = [self.evaluate_mf(de_norm, label) for label in self.labels]
        output_activation = {label: 0.0 for label in self.labels}
        for i in range(5):
            for j in range(5):
                rule_output = self.rules[i, j]
                activation = min(fuzz_e[i], fuzz_de[j])
                output_activation[rule_output] = max(
                    output_activation[rule_output], activation
                )
        samples = np.linspace(-1, 1, 21)
        num, den = 0.0, 1e-6
        for x in samples:
            combined_membership = 0.0
            for label in self.labels:
                mu = self.evaluate_mf(x, label)
                combined_membership = max(
                    combined_membership, min(mu, output_activation[label])
                )
            num += x * combined_membership
            den += combined_membership
        return num / den


class MetaControlEnv(gym.Env):
    def __init__(self, render_mode=None, stress_test=False):
        super(MetaControlEnv, self).__init__()
        self.render_mode = render_mode
        self.stress_test = stress_test
        self.fuzzy_engine = FuzzyEngine()

        # Action: a_t = [raw_w_pid, raw_w_flc, raw_w_lqr] -> Sẽ qua Softmax
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

        # Observation: [e, de, int_e, z, u_pid, u_flc, u_lqr, w_p_prev, w_f_prev, w_l_prev]
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(10,), dtype=np.float32
        )

        # Hằng số vật lý Quadrotor
        self.m, self.g, self.dt, self.target_z = 0.2, 9.81, 0.1, 10.0

        # Lớp 2: Thông số các Chuyên gia Tĩnh (Static Experts)
        # Experts PID
        self.kp_static, self.ki_static, self.kd_static = 5.65, 0.074, 2.95
        # Experts FLC
        self.ke_static, self.kde_static, self.ku_static = 0.1, 0.2, 5.0
        # Experts LQR (Ma trận động học cho trục Z)
        self.A = np.array([[0, 1, 0], [0, 0, 0], [1, 0, 0]], dtype=np.float32)
        self.B = np.array([[0], [-1.0 / self.m], [0]], dtype=np.float32)
        self.Q_lqr = np.diag([0.0044, 0.04, 0.0025])
        self.R_lqr = np.array([[0.0044]])

        # Lớp 4: Trọng số Quality Cost (QC) và Phạt chuyển giao (lambda_w)
        self.k_e, self.w_2, self.w_du, self.w_3, self.w_4 = 0.5, 0.05, 0.01, 5.0, 0.01
        self.lambda_w = 0.5  # Smoothness Penalty weight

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

        # Khởi tạo trọng số cũ (Bắt đầu chia đều 33%)
        self.prev_weights = np.array([1 / 3, 1 / 3, 1 / 3], dtype=np.float32)
        # Khởi tạo đề xuất cũ của chuyên gia
        self.u_proposals = np.zeros(3, dtype=np.float32)

        return self._get_obs(), {}

    def _get_obs(self):
        # Đặc tả Lớp 1: Không gian trạng thái mở rộng 10 chiều
        return np.concatenate(
            [
                [self.error_z, self.dot_error_z, self.integral_error, self.current_z],
                self.u_proposals,
                self.prev_weights,
            ]
        ).astype(np.float32)

    def step(self, action):
        self.steps += 1

        # --- Lớp 2: Tính toán đề xuất từ 3 Chuyên gia Tĩnh ---
        # 1. PID Expert
        u_pid = (
            self.kp_static * self.error_z
            + self.ki_static * self.integral_error
            + self.kd_static * self.dot_error_z
        )

        # 2. FLC Expert
        e_norm = np.clip(self.error_z * self.ke_static, -1, 1)
        de_norm = np.clip(self.dot_error_z * self.kde_static, -1, 1)
        u_flc = self.prev_u + (
            self.fuzzy_engine.inference(e_norm, de_norm) * self.ku_static
        )

        # 3. LQR Expert (Giải Riccati mỗi bước để đảm bảo tính thích nghi động học)
        X_lqr = np.array([[self.error_z], [self.dot_error_z], [self.integral_error]])
        try:
            P = la.solve_continuous_are(self.A, self.B, self.Q_lqr, self.R_lqr)
            K = np.linalg.inv(self.R_lqr) @ self.B.T @ P
            u_lqr = (-(K @ X_lqr)[0, 0]) / self.m
        except:
            u_lqr = 0.0

        self.u_proposals = np.array([u_pid, u_flc, u_lqr], dtype=np.float32)

        # --- Lớp 3: Meta-Agent Hòa trộn mềm (Soft-Blending via Softmax) ---
        exp_a = np.exp(action)
        weights = exp_a / np.sum(exp_a)
        w_pid, w_flc, w_lqr = weights

        u_total = w_pid * u_pid + w_flc * u_flc + w_lqr * u_lqr
        u_total = np.clip(u_total, -15.0, 15.0)

        # --- Cập nhật Động lực học vật lý ---
        thrust = self.m * (self.g + u_total)
        if self.stress_test:
            thrust += 2.0 * np.sin(self.steps * self.dt) + np.random.normal(0, 0.5)
        else:
            thrust += np.random.normal(0, 0.1)

        acc_z = (thrust / self.m) - self.g
        self.v_z += acc_z * self.dt
        self.current_z += self.v_z * self.dt

        if self.render_mode == "human":
            self.drone.update_pose(0, 0, self.current_z, 0, 0, 0)

        # Cập nhật sai số cho bước sau
        prev_error = self.error_z
        self.error_z = self.target_z - self.current_z
        self.dot_error_z = (self.error_z - prev_error) / self.dt
        self.integral_error = np.clip(
            self.integral_error + self.error_z * self.dt, -20.0, 20.0
        )

        # --- Lớp 4: Tính toán Reward (QC nâng cao + Smoothness Penalty) ---
        diff_u = u_total - self.prev_u
        self.prev_u = u_total

        # Smoothness Penalty: Phạt sự thay đổi đột ngột của trọng số w
        weight_jump_penalty = self.lambda_w * np.sum((weights - self.prev_weights) ** 2)
        self.prev_weights = weights

        step_reward = (
            np.exp(-self.k_e * abs(self.error_z))
            - (self.w_2 * (u_total**2))
            - (self.w_du * (diff_u**2))
            - weight_jump_penalty
        )
        if abs(self.error_z) < 2.0:
            step_reward += 2.0

        # Kiểm tra điều kiện kết thúc
        self.max_overshoot = max(
            self.max_overshoot, max(0, self.current_z - self.target_z)
        )
        terminated = bool(self.steps >= 200 or abs(self.error_z) > 15.0)
        if terminated:
            if abs(self.error_z) > 15.0:
                step_reward -= 1000.0
            elif self.steps >= 200:
                step_reward += 300.0
            step_reward -= self.w_3 * self.max_overshoot + self.w_4 * self.steps

        return (
            self._get_obs(),
            float(step_reward),
            terminated,
            False,
            {"weights": weights},
        )

    def render(self):
        pass
