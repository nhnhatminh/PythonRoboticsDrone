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


class DroneLQREnv(gym.Env):
    def __init__(self, render_mode=None, stress_test=False):
        super(DroneLQREnv, self).__init__()
        self.render_mode = render_mode
        self.stress_test = stress_test

        # Khong gian hanh dong 4D (Q1, Q2, Q3, R)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
        # Khong gian quan sat 5D (e_z, de_z, int_e, z_current, actual_thrust)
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

        # Ma tran dong hoc tuyen tinh hoa cho CARE (A: 3x3, B: 3x1)
        self.A = np.array(
            [[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32
        )
        self.B = np.array([[0.0], [-1.0 / self.m], [0.0]], dtype=np.float32)

        # Ma tran trong so co so (Bryson's Rule)
        self.Q_base = np.diag([0.0044, 0.04, 0.0025])
        self.R_base = np.array([[0.0044]])

        # Trong so ham thuong
        self.k_e, self.w_2, self.w_du, self.w_3, self.w_4 = 0.5, 0.002, 0.01, 5.0, 0.01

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
        target_q1 = np.interp(action[0], [-1.0, 1.0], [0.1, 10.0])
        target_q2 = np.interp(action[1], [-1.0, 1.0], [0.1, 10.0])
        target_q3 = np.interp(action[2], [-1.0, 1.0], [0.1, 10.0])
        target_r = np.interp(action[3], [-1.0, 1.0], [0.1, 10.0])

        # Loc thong thap lam muot ma tran Q, R
        if self.steps == 1:
            self.current_q1 = target_q1
            self.current_q2 = target_q2
            self.current_q3 = target_q3
            self.current_r = target_r
        else:
            alpha = 0.12
            self.current_q1 += (target_q1 - self.current_q1) * alpha
            self.current_q2 += (target_q2 - self.current_q2) * alpha
            self.current_q3 += (target_q3 - self.current_q3) * alpha
            self.current_r += (target_r - self.current_r) * alpha

        # Luu gia tri da loc de trich xuat vien trac
        self.q1_scale, self.q2_scale, self.q3_scale, self.r_scale = (
            self.current_q1,
            self.current_q2,
            self.current_q3,
            self.current_r,
        )

        Q_t = np.diag(
            [
                self.q1_scale * self.Q_base[0, 0],
                self.q2_scale * self.Q_base[1, 1],
                self.q3_scale * self.Q_base[2, 2],
            ]
        )
        R_t = np.array([[self.r_scale * self.R_base[0, 0]]])

        # Giai phuong trinh Riccati (CARE)
        X_state = np.array([[self.error_z], [self.dot_error_z], [self.integral_error]])
        try:
            S = la.solve_continuous_are(self.A, self.B, Q_t, R_t)
            K = np.linalg.inv(R_t) @ self.B.T @ S
            delta_u = -(K @ X_state)[0, 0]
        except la.LinAlgError:
            delta_u = 0.0

        u_t = delta_u / self.m
        u_t = np.clip(u_t, -15.0, 15.0)

        target_thrust = self.m * (self.g + u_t)

        if self.stress_test:
            time_t = self.steps * self.dt
            wind_noise = 2.0 * np.sin(time_t) + np.random.normal(0.0, 0.5)
        else:
            wind_noise = np.random.normal(0.0, 0.1)

        self.wind_noise = wind_noise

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

        terminated = bool(self.steps >= 200 or abs(self.error_z) > 15.0)

        if terminated:
            if abs(self.error_z) > 15.0:
                step_reward -= 1000.0
            elif self.steps >= 200:
                step_reward += 300.0

            step_reward -= self.w_3 * self.max_overshoot + self.w_4 * self.steps

        return self._get_obs(), float(step_reward), terminated, False, {}

        return self._get_obs(), float(step_reward), terminated, False, {}
