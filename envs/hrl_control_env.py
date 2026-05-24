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


class HRLControlEnv(gym.Env):
    """
    Multi-rate Hierarchical Reinforcement Learning Environment
    - Meta-Agent (High-level): 2 Hz (Thuc thi moi 0.5s)
    - Base-Agent (Low-level) : 10 Hz (Thuc thi moi 0.1s)
    """

    def __init__(self, render_mode=None, stress_test=False):
        super(HRLControlEnv, self).__init__()
        self.render_mode = render_mode
        self.stress_test = stress_test

        # Action (Meta-Agent): [q_scale, r_scale]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        # Observation (Meta-Agent): [mean_e, mean_de, q_scale, r_scale, wind_est, thrust_var]
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(6,), dtype=np.float32
        )

        # Thong so vat ly dong bo he thong
        self.m, self.g = 0.2, 9.81
        self.dt_base = 0.1  # Buoc thoi gian Base-Agent (10Hz)
        self.inner_steps = (
            5  # So buoc Base-Agent trong 1 buoc Meta-Agent (10Hz / 5 = 2Hz)
        )
        self.target_z = 10.0
        self.c_d = 0.05
        self.tau = 0.05
        self.max_thrust = 15.0
        self.min_thrust = 0.0

        # He so QC
        self.k_e = 0.5
        self.w_2 = 0.05
        self.w_du = 0.15
        self.lambda_meta = 0.5  # Phat Meta-Agent neu thay doi Q, R qua gat

        # Ma tran dong hoc LQR (Truc Z)
        self.A = np.array(
            [[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32
        )
        self.B = np.array([[0.0], [-1.0 / self.m], [0.0]], dtype=np.float32)

        # Ma tran co so (Se duoc Meta-Agent scale tuy y)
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

        self.prev_q_scale = 1.0
        self.prev_r_scale = 1.0
        self.wind_estimate = 0.0

        # Khoi tao lich su vien trac cho inner loop
        self.inner_errors = []
        self.inner_thrusts = []

        return self._get_meta_obs(), {}

    def _get_meta_obs(self):
        # Tinh toan dac trung thong ke cua chu ky 0.5s vua qua de lam trang thai cho Meta-Agent
        mean_e = np.mean(self.inner_errors) if self.inner_errors else self.error_z
        thrust_var = np.var(self.inner_thrusts) if self.inner_thrusts else 0.0

        return np.array(
            [
                mean_e,
                self.dot_error_z,
                self.prev_q_scale,
                self.prev_r_scale,
                self.wind_estimate,
                thrust_var,
            ],
            dtype=np.float32,
        )

    def step(self, action):
        self.meta_steps += 1

        # 1. META-AGENT ACTION DECODING
        # Giai ma tin hieu [-1, 1] thanh he so scale ma tran Q va R
        q_scale = np.interp(action[0], [-1.0, 1.0], [0.1, 10.0])
        r_scale = np.interp(action[1], [-1.0, 1.0], [0.1, 100.0])

        Q_current = self.Q_base * q_scale
        R_current = self.R_base * r_scale

        # Phat Meta-Agent neu thay doi chien thuat qua dot ngot
        meta_penalty = self.lambda_meta * (
            (q_scale - self.prev_q_scale) ** 2 + (r_scale - self.prev_r_scale) ** 2
        )

        self.prev_q_scale = q_scale
        self.prev_r_scale = r_scale

        accumulated_qc = 0.0
        self.inner_errors = []
        self.inner_thrusts = []
        inner_wind_history = []

        # 2. BASE-AGENT INNER LOOP (Thuc thi 5 buoc vat ly cho moi quyet dinh cua Meta)
        for _ in range(self.inner_steps):
            self.total_base_steps += 1

            # Giai CARE voi Q, R hien tai tu Meta-Agent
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

            # Mo phong nhieu gio (Co cac dot gio giat manh de kiem chung do thich nghi cua Meta)
            time_t = self.total_base_steps * self.dt_base
            if self.stress_test:
                wind_noise = 3.0 * np.sin(time_t) + np.random.normal(0.0, 0.5)
                # Gia lap gio giat dot ngot (Wind Gusts)
                if (5.0 < time_t < 6.0) or (13.0 < time_t < 14.0):
                    wind_noise += 6.0 * np.sign(np.sin(time_t))
            else:
                wind_noise = np.random.normal(0.0, 0.1)

            inner_wind_history.append(wind_noise)
            target_thrust += wind_noise

            # Dong luc hoc phan cung phi tuyen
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

            if self.render_mode == "human":
                self.drone.update_pose(0.0, 0.0, self.current_z, 0.0, 0.0, 0.0)

            # Cap nhat sai so
            prev_error = self.error_z
            self.error_z = self.target_z - self.current_z
            self.dot_error_z = (self.error_z - prev_error) / self.dt_base
            self.integral_error = np.clip(
                self.integral_error + self.error_z * self.dt_base, -20.0, 20.0
            )

            # Tinh toan Quality Cost cho Base-Agent
            diff_u = u_total - self.prev_u
            self.prev_u = u_total

            step_qc = (
                np.exp(-self.k_e * abs(self.error_z))
                - (self.w_2 * (u_total**2))
                - (self.w_du * (diff_u**2))
            )
            if abs(self.error_z) < 2.0:
                step_qc += 2.0

            accumulated_qc += step_qc
            self.max_overshoot = max(
                self.max_overshoot, max(0.0, self.current_z - self.target_z)
            )

            self.inner_errors.append(self.error_z)
            self.inner_thrusts.append(self.actual_thrust)

            if abs(self.error_z) > 15.0:
                break

        # 3. KET THUC VONG LAP INNER & DONG BO TRANG THAI CHO META
        self.wind_estimate = np.mean(
            inner_wind_history
        )  # Uoc luong trung binh gio de bao cao cho Meta-Agent

        # Tong Reward Meta nhan duoc la tich luy QC cua Base tru di hinh phat Meta
        meta_reward = float(accumulated_qc - meta_penalty)

        terminated = bool(self.total_base_steps >= 200 or abs(self.error_z) > 15.0)

        if terminated:
            if abs(self.error_z) > 15.0:
                meta_reward -= 1000.0
            elif self.total_base_steps >= 200:
                meta_reward += 300.0

        return (
            self._get_meta_obs(),
            meta_reward,
            terminated,
            False,
            {
                "q_scale": q_scale,
                "r_scale": r_scale,
                "inner_wind": inner_wind_history,  # Truy xuat mang du lieu cho Event-Synchronized Plot
                "inner_thrust": self.inner_thrusts,
                "inner_error": self.inner_errors,
            },
        )

    def render(self):
        pass
