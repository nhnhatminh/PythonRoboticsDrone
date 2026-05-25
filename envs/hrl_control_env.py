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
    - Meta-Agent (High-level): 2 Hz (Temporal Abstraction)
    - Base-Agent (Low-level) : 10 Hz (Real-time LQR Tracking)
    """

    def __init__(self, render_mode=None, stress_test=False):
        super(HRLControlEnv, self).__init__()
        self.render_mode = render_mode
        self.stress_test = stress_test

        # Khong gian hanh dong 2D: [q_scale, r_scale] (-1.0 to 1.0)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        # Khong gian quan sat 8D Toan dien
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

        # He so Phat nang luong va Rung giat (Dong bo hoan toan voi Task 6)
        self.k_e = 0.5
        self.lambda_meta = 0.5  # Phat su thay doi chien thuat qua dot ngot

        # Ma tran dong hoc LQR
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

        # Trang thai 8D mang tinh chat "State-Forwarding"
        return np.array(
            [
                self.error_z,  # Sai so vi tri tuc thoi tai bien 0.5s
                self.dot_error_z,  # Dao ham sai so
                self.integral_error,  # Sai so tich luy chong Steady-state error
                self.prev_action[0],  # Hanh dong Q da cap phat chu ky truoc
                self.prev_action[1],  # Hanh dong R da cap phat chu ky truoc
                self.wind_estimate,  # Uoc luong trung binh gio
                mean_e,  # Sai so trung binh trong chu ky 0.5s
                thrust_var,  # Do rung giat co hoc trong chu ky 0.5s
            ],
            dtype=np.float32,
        )

    def step(self, action):
        self.meta_steps += 1

        # Chuyen doi Logarit de tranh lam no tung nghiem LQR:
        # q_scale tu 1.0 den 100.0, r_scale tu 0.1 den 10.0
        q_scale = 10 ** np.interp(action[0], [-1.0, 1.0], [0.0, 2.0])
        r_scale = 10 ** np.interp(action[1], [-1.0, 1.0], [-1.0, 1.0])

        Q_current = self.Q_base * q_scale
        R_current = self.R_base * r_scale

        # Phat truc tiep tren khong gian hanh dong goc (-1, 1) de on dinh Gradient
        meta_penalty = self.lambda_meta * (
            abs(action[0] - self.prev_action[0]) + abs(action[1] - self.prev_action[1])
        )

        self.prev_action = np.copy(action)
        self.prev_q_scale = q_scale
        self.prev_r_scale = r_scale

        accumulated_qc = 0.0
        self.inner_errors = []
        self.inner_thrusts = []
        inner_wind_history = []

        # LOOP 10Hz: Thuc thi 5 buoc vat ly cho moi quyet dinh Meta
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

            # Mo phong kich ban gio giat (Gusts) logic vat ly chat che
            time_t = self.total_base_steps * self.dt_base
            if self.stress_test:
                wind_noise = 1.0 * np.sin(time_t) + np.random.normal(0.0, 0.1)
                # Dinh gio giat max ~ 1.5N (nam duong an toan duoi trong luc 1.96N)
                if (5.0 < time_t < 6.0) or (13.0 < time_t < 14.0):
                    wind_noise += 1.5 * np.sign(np.sin(time_t))
            else:
                wind_noise = np.random.normal(0.0, 0.05)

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

            if self.render_mode == "human":
                self.drone.update_pose(0.0, 0.0, self.current_z, 0.0, 0.0, 0.0)

            prev_error = self.error_z
            self.error_z = self.target_z - self.current_z
            self.dot_error_z = (self.error_z - prev_error) / self.dt_base
            self.integral_error = np.clip(
                self.integral_error + self.error_z * self.dt_base, -10.0, 10.0
            )

            # TINH TOAN QUALITY COST (DONG BO 100% VOI TASK 6 MORL)
            r_precision = np.exp(-self.k_e * abs(self.error_z))
            if abs(self.error_z) < 2.0:
                r_precision += 2.0

            r_energy = -(u_total**2) / 225.0

            diff_u = u_total - self.prev_u
            r_smoothness = -(diff_u**2) / 25.0

            step_qc = r_precision + r_energy + r_smoothness
            accumulated_qc += step_qc

            self.prev_u = u_total
            self.max_overshoot = max(
                self.max_overshoot, max(0.0, self.current_z - self.target_z)
            )

            self.inner_errors.append(self.error_z)
            self.inner_thrusts.append(self.actual_thrust)

            if abs(self.error_z) > 15.0:
                break

        self.wind_estimate = np.mean(inner_wind_history)

        # Meta Reward: Tong Quality Cost cua 5 buoc - Phat hanh vi thay doi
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
                "inner_wind": inner_wind_history,
                "inner_thrust": self.inner_thrusts,
                "inner_error": self.inner_errors,
            },
        )
