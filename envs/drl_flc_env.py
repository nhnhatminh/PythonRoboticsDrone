import os
import sys
import gymnasium as gym
import numpy as np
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
    # Dong co logic mo Mamdani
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

    def _trimf(self, x, params):
        a, b, c = params
        return max(
            0.0,
            min(
                (x - a) / (b - a) if b > a else 1.0, (c - x) / (c - b) if c > b else 1.0
            ),
        )

    def _trapmf(self, x, params):
        a, b, c, d = params
        return max(
            0.0,
            min(
                (x - a) / (b - a) if b > a else 1.0,
                1.0,
                (d - x) / (d - c) if d > c else 1.0,
            ),
        )

    def evaluate_mf(self, x, label):
        params = self.mfs[label]
        if len(params) == 3:
            return self._trimf(x, params)
        return self._trapmf(x, params)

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
        numerator = 0.0
        denominator = 1e-6

        for x in samples:
            combined_membership = 0.0
            for label in self.labels:
                mu = self.evaluate_mf(x, label)
                combined_membership = max(
                    combined_membership, min(mu, output_activation[label])
                )
            numerator += x * combined_membership
            denominator += combined_membership

        return numerator / denominator


class DroneFLCEnv(gym.Env):
    def __init__(self, render_mode=None, stress_test=False):
        super(DroneFLCEnv, self).__init__()
        self.render_mode = render_mode
        self.stress_test = stress_test
        self.fuzzy_engine = FuzzyEngine()

        # Khong gian hanh dong va quan sat 5D
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(5,), dtype=np.float32
        )

        # Tham so vat ly
        self.m, self.g, self.dt = 0.2, 9.81, 0.1
        self.target_z = 10.0
        self.c_d = 0.05
        self.tau = 0.05
        self.max_thrust = 15.0
        self.min_thrust = 0.0  # Chan luc day am

        # Trong so ham thuong
        self.k_e, self.w_2, self.w_du, self.w_3, self.w_4 = 0.5, 0.05, 0.15, 5.0, 0.01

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

        # Giai ma tin hieu SAC
        target_ke = np.interp(action[0], [-1, 1], [0.01, 1.0])
        target_kde = np.interp(action[1], [-1, 1], [0.01, 1.0])
        target_ku = np.interp(action[2], [-1, 1], [0.1, 10.0])

        # Loc thong thap lam muot tin hieu
        if self.steps == 1:
            self.current_ke = target_ke
            self.current_kde = target_kde
            self.current_ku = target_ku
        else:
            alpha = 0.7
            self.current_ke += (target_ke - self.current_ke) * alpha
            self.current_kde += (target_kde - self.current_kde) * alpha
            self.current_ku += (target_ku - self.current_ku) * alpha

        # Luu gia tri da loc
        self.ke, self.kde, self.ku = self.current_ke, self.current_kde, self.current_ku
        ke, kde, ku = self.ke, self.kde, self.ku

        e_norm = np.clip(self.error_z * ke, -1.0, 1.0)
        de_norm = np.clip(self.dot_error_z * kde, -1.0, 1.0)

        delta_u_fuzz = self.fuzzy_engine.inference(e_norm, de_norm)
        delta_u_phys = delta_u_fuzz * ku

        u_t = self.prev_u + delta_u_phys
        u_t = np.clip(u_t, -15.0, 15.0)

        target_thrust = self.m * (self.g + u_t)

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
        self.integral_error += self.error_z * self.dt
        self.integral_error = np.clip(self.integral_error, -20.0, 20.0)

        diff_u = u_t - self.prev_u
        self.prev_u = u_t

        step_reward = (
            np.exp(-self.k_e * abs(self.error_z))
            - (self.w_2 * (u_t**2))
            - (self.w_du * (diff_u**2))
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
