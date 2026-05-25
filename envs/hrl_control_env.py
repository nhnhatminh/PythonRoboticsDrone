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
import matplotlib.pyplot as plt  # Import de handle rendering muot ma


class HRLControlEnv(gym.Env):
    """
    True Multi-rate Hierarchical Reinforcement Learning Environment
    - Meta-Agent (Macro-action): 2 Hz (0.5s per step)
    - Base-Agent (Micro-action): 10 Hz (0.1s per step)
    """

    def __init__(self, render_mode=None, stress_test=False):
        super(HRLControlEnv, self).__init__()
        self.render_mode = render_mode
        self.stress_test = stress_test

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        # 8D State-Forwarding Observation
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(8,), dtype=np.float32
        )

        self.m, self.g = 0.2, 9.81
        self.dt_base = 0.1
        self.inner_steps = 5
        self.target_z = 10.0
        self.c_d = 0.05
        self.tau = 0.05
        self.max_thrust = 15.0
        self.min_thrust = 0.0

        # He so QC
        self.k_e = 0.5
        self.w_2 = 0.05
        self.w_du = 0.15

        # Giam thieu phat thao tac Meta de khuyen khich tim kiem diem ngot Q, R
        self.lambda_meta = 0.05

        self.A = np.array(
            [[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32
        )
        self.B = np.array([[0.0], [-1.0 / self.m], [0.0]], dtype=np.float32)
        self.Q_base = np.diag([0.04, 0.04, 0.01])
        self.R_base = np.array([[0.01]])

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

        self.prev_u = 0.0
        self.actual_thrust = self.m * self.g
        self.total_base_steps = 0
        self.meta_steps = 0
        self.max_overshoot = 0.0

        self.prev_action = np.array([0.0, 0.0], dtype=np.float32)
        self.prev_q_scale = 1.0
        self.prev_r_scale = 1.0
        self.wind_estimate = 0.0

        self.inner_errors = []
        self.inner_thrusts = []

        return self._get_meta_obs(), {}

    def _get_meta_obs(self):
        mean_e = np.mean(self.inner_errors) if self.inner_errors else self.error_z
        thrust_var = np.var(self.inner_thrusts) if self.inner_thrusts else 0.0

        return np.array(
            [
                self.error_z,
                self.dot_error_z,
                self.integral_error,
                self.prev_action[0],
                self.prev_action[1],
                self.wind_estimate,
                mean_e,
                thrust_var,
            ],
            dtype=np.float32,
        )

    def step(self, action):
        self.meta_steps += 1

        # LOGARITHMIC MAPPING TOI UU CHO PHUONG TRINH RICCATI LQR
        # Giup mang SAC dieu chinh Q tu 0.03 -> 31.6 va R tu 0.03 -> 31.6 muot ma
        q_scale = 10 ** (action[0] * 1.5)
        r_scale = 10 ** (action[1] * 1.5)

        Q_current = self.Q_base * q_scale
        R_current = self.R_base * r_scale

        meta_penalty = self.lambda_meta * (
            abs(action[0] - self.prev_action[0]) + abs(action[1] - self.prev_action[1])
        )

        self.prev_action = np.copy(action)
        self.prev_q_scale = q_scale
        self.prev_r_scale = r_scale

        qc_history = []
        self.inner_errors = []
        self.inner_thrusts = []
        inner_wind_history = []

        # INNER LOOP (Base-Agent 10Hz)
        for _ in range(self.inner_steps):
            self.total_base_steps += 1

            X_state = np.array(
                [[self.error_z], [self.dot_error_z], [self.integral_error]]
            )
            try:
                P_mat = la.solve_continuous_are(self.A, self.B, Q_current, R_current)
                K_mat = np.linalg.inv(R_current) @ self.B.T @ P_mat
                u_lqr = (-(K_mat @ X_state)[0, 0]) / self.m
            except la.LinAlgError:
                u_lqr = 0.0

            u_total = np.clip(u_lqr, -15.0, 15.0)
            target_thrust = self.m * (self.g + u_total)

            time_t = self.total_base_steps * self.dt_base
            if self.stress_test:
                wind_noise = 1.0 * np.sin(time_t) + np.random.normal(0.0, 0.05)
                # Dinh gio giat max ~ 1.6N, nam trong khoang khang cu cua dong co
                if (5.0 < time_t < 6.0) or (13.0 < time_t < 14.0):
                    wind_noise += 1.0 * np.sign(np.sin(time_t))
            else:
                wind_noise = np.random.normal(0.0, 0.02)

            inner_wind_history.append(wind_noise)
            target_thrust += wind_noise

            self.actual_thrust += (target_thrust - self.actual_thrust) * (
                self.dt_base / self.tau
            )
            self.actual_thrust = np.clip(
                self.actual_thrust, self.min_thrust, self.max_thrust
            )

            drag_force = -self.c_d * np.abs(self.v_z) * self.v_z
            net_force = self.actual_thrust + drag_force - (self.m * self.g)
            acc_z = net_force / self.m

            self.v_z += acc_z * self.dt_base
            self.current_z += self.v_z * self.dt_base

            # RENDER TRUC TIEP TRONG INNER LOOP DE DAM BAO MUOT MA THEO THOI GIAN THUC
            if self.render_mode == "human":
                self.drone.update_pose(0.0, 0.0, self.current_z, 0.0, 0.0, 0.0)
                plt.pause(self.dt_base)  # Giai phong do hoa moi 0.1s vat ly

            prev_error = self.error_z
            self.error_z = self.target_z - self.current_z
            self.dot_error_z = (self.error_z - prev_error) / self.dt_base
            self.integral_error = np.clip(
                self.integral_error + self.error_z * self.dt_base, -10.0, 10.0
            )

            diff_u = u_total - self.prev_u
            self.prev_u = u_total

            # TINH TOAN QC THEO CHUAN LUAN AN
            r_precision = np.exp(-self.k_e * abs(self.error_z))
            if abs(self.error_z) < 2.0:
                r_precision += 2.0

            r_energy = -(u_total**2) / 225.0
            r_smoothness = -(diff_u**2) / 25.0

            step_qc = r_precision + r_energy + r_smoothness
            qc_history.append(step_qc)

            self.max_overshoot = max(
                self.max_overshoot, max(0.0, self.current_z - self.target_z)
            )
            self.inner_errors.append(self.error_z)
            self.inner_thrusts.append(self.actual_thrust)

            if abs(self.error_z) > 15.0:
                break

        self.wind_estimate = np.mean(inner_wind_history)

        # Meta Reward la Trung binh QC (Tranh Exploding Gradient)
        meta_reward = float(np.mean(qc_history) - meta_penalty)

        terminated = bool(self.total_base_steps >= 200 or abs(self.error_z) > 15.0)

        if terminated:
            if abs(self.error_z) > 15.0:
                meta_reward -= 500.0
            elif self.total_base_steps >= 200:
                meta_reward += 100.0

        return (
            self._get_meta_obs(),
            meta_reward,
            terminated,
            False,
            {
                "q_scale": q_scale,
                "r_scale": r_scale,
                "inner_wind": inner_wind_history,
                "inner_thrust": self.inner_thrusts,
                "inner_error": self.inner_errors,
            },
        )
