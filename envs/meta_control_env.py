import os
import sys
import gymnasium as gym
import numpy as np
import scipy.linalg as la
from gymnasium import spaces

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
    # Dong co Fuzzy Logic phuc vu chuyen gia FLC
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
                0.0,
                min(
                    (x - a) / (b - a) if b > a else 1.0,
                    (c - x) / (c - b) if c > b else 1.0,
                ),
            )
        else:
            a, b, c, d = params
            return max(
                0.0,
                min(
                    (x - a) / (b - a) if b > a else 1.0,
                    1.0,
                    (d - x) / (d - c) if d > c else 1.0,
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

        samples = np.linspace(-1.0, 1.0, 21)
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

        # Action: a_t = [raw_w_pid, raw_w_flc, raw_w_lqr] -> Se duoc xu ly qua Softmax
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

        # Observation 11D: [e, de, int_e, z, actual_thrust, u_pid, u_flc, u_lqr, w_p_prev, w_f_prev, w_l_prev]
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(11,), dtype=np.float32
        )

        # Hang so vat ly va khi dong hoc (Dong bo toan he thong)
        self.m, self.g, self.dt = 0.2, 9.81, 0.1
        self.target_z = 10.0
        self.c_d = 0.05
        self.tau = 0.05
        self.max_thrust = 15.0
        self.min_thrust = 0.0  # Chan luc day am bao ve co cau chap hanh

        # LOP 2: THONG SO CAC CHUYEN GIA (STATIC EXPERTS)
        # 1. Expert PID
        self.kp_static, self.ki_static, self.kd_static = 5.65, 0.074, 2.95
        # 2. Expert FLC
        self.ke_static, self.kde_static, self.ku_static = 0.1, 0.2, 5.0
        # 3. Expert LQR
        self.A = np.array(
            [[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32
        )
        self.B = np.array([[0.0], [-1.0 / self.m], [0.0]], dtype=np.float32)
        self.Q_lqr = np.diag([0.0044, 0.04, 0.0025])
        self.R_lqr = np.array([[0.0044]])

        # LOP 4: TRONG SO QUALITY COST & META PENALTY
        self.k_e, self.w_2, self.w_du, self.w_3, self.w_4 = 0.5, 0.05, 0.15, 5.0, 0.01
        self.lambda_w = 0.5  # Phat su thay doi dot ngot cua Meta-Weights

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.drone = Quadrotor(
            x=0.0,
            y=0.0,
            z=5.0,
            roll=0.0,
            pitch=0.0,
            yaw=0.0,
            size=1.0,
            show_animation=(self.render_mode == "human"),
        )
        self.current_z, self.v_z = 5.0, 0.0
        self.error_z, self.dot_error_z, self.integral_error = 5.0, 0.0, 0.0
        self.prev_u, self.steps, self.max_overshoot = 0.0, 0, 0.0
        self.actual_thrust = self.m * self.g

        # Khoi tao trong so (Chia deu 33.3% cho 3 chuyen gia)
        self.prev_weights = np.array(
            [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float32
        )
        self.u_proposals = np.zeros(3, dtype=np.float32)
        self.w_pid, self.w_flc, self.w_lqr = 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0

        return self._get_obs(), {}

    def _get_obs(self):
        return np.concatenate(
            [
                [
                    self.error_z,
                    self.dot_error_z,
                    self.integral_error,
                    self.current_z,
                    getattr(self, "actual_thrust", 0.0),
                ],
                self.u_proposals,
                self.prev_weights,
            ]
        ).astype(np.float32)

    def step(self, action):
        self.steps += 1

        # LOP 2: TINH TOAN DE XUAT TU 3 CHUYEN GIA (EXPERT PROPOSALS)
        # 1. PID Expert
        u_pid = (
            (self.kp_static * self.error_z)
            + (self.ki_static * self.integral_error)
            + (self.kd_static * self.dot_error_z)
        )

        # 2. FLC Expert
        e_norm = np.clip(self.error_z * self.ke_static, -1.0, 1.0)
        de_norm = np.clip(self.dot_error_z * self.kde_static, -1.0, 1.0)
        u_flc = self.prev_u + (
            self.fuzzy_engine.inference(e_norm, de_norm) * self.ku_static
        )

        # 3. LQR Expert (CARE)
        X_lqr = np.array([[self.error_z], [self.dot_error_z], [self.integral_error]])
        try:
            P_mat = la.solve_continuous_are(self.A, self.B, self.Q_lqr, self.R_lqr)
            K_mat = np.linalg.inv(self.R_lqr) @ self.B.T @ P_mat
            delta_u_lqr = -(K_mat @ X_lqr)[0, 0]
            u_lqr = delta_u_lqr / self.m
        except la.LinAlgError:
            u_lqr = 0.0

        self.u_proposals = np.array([u_pid, u_flc, u_lqr], dtype=np.float32)

        # LOP 3: META-AGENT HOA TRON MEM (SOFT-BLENDING VIA SOFTMAX)
        exp_a = np.exp(action)
        weights = exp_a / np.sum(exp_a)

        # Luu tru de trich xuat vien trac
        self.w_pid, self.w_flc, self.w_lqr = weights[0], weights[1], weights[2]

        u_total = self.w_pid * u_pid + self.w_flc * u_flc + self.w_lqr * u_lqr
        u_total = np.clip(u_total, -15.0, 15.0)

        # CAP NHAT DONG LUC HOC VAT LY (PHI TUYEN)
        target_thrust = self.m * (self.g + u_total)

        if self.stress_test:
            time_t = self.steps * self.dt
            wind_noise = 2.0 * np.sin(time_t) + np.random.normal(0.0, 0.5)
        else:
            wind_noise = np.random.normal(0.0, 0.1)

        target_thrust += wind_noise

        self.actual_thrust += (target_thrust - self.actual_thrust) * (
            self.dt / self.tau
        )
        self.actual_thrust = np.clip(
            self.actual_thrust, self.min_thrust, self.max_thrust
        )

        drag_force = -self.c_d * np.abs(self.v_z) * self.v_z
        net_force = self.actual_thrust + drag_force - (self.m * self.g)
        acc_z = net_force / self.m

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

        # LOP 4: TINH TOAN REWARD (QUALITY COST NANG CAO)
        diff_u = u_total - self.prev_u
        self.prev_u = u_total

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

        self.max_overshoot = max(
            self.max_overshoot, max(0.0, self.current_z - self.target_z)
        )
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
