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


class DroneEKFEnv(gym.Env):
    def __init__(self, render_mode=None, stress_test=False):
        super(DroneEKFEnv, self).__init__()
        self.render_mode = render_mode
        self.stress_test = stress_test

        # Khong gian hanh dong 4D (Q1, Q2, R1, R2)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)

        # Khong gian quan sat 7D: [e_z_est, de_z_est, int_e, tr_P, z_meas, acc_meas, actual_thrust]
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(7,), dtype=np.float32
        )

        # Tham so vat ly va khi dong hoc
        self.m, self.g, self.dt = 0.2, 9.81, 0.1
        self.c_d = 0.05
        self.tau = 0.05
        self.target_z = 10.0
        self.max_thrust = 15.0
        self.min_thrust = 0.0  # Chan luc day am

        # Nhieu cam bien (Sensor Noise)
        self.sigma_z = 0.2
        self.sigma_acc = 0.5

        # Trong so dieu khien LQR co so
        self.K_lqr = np.array([-2.404, -3.171, -0.754])

        # Ma tran hiep phuong sai nhieu co so
        self.Q_base = np.diag([1e-4, 1e-2])
        self.R_base = np.diag([self.sigma_z**2, self.sigma_acc**2])

        # Trong so Quality Cost (QC) - Dong bo voi toan he thong
        self.k_e, self.w_2, self.w_du, self.w_3, self.w_4 = 0.5, 0.05, 0.15, 5.0, 0.01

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

        # Ground Truth
        self.true_z = 5.0
        self.true_vz = 0.0

        # EKF States
        self.est_X = np.array([[5.0], [0.0]], dtype=np.float32)
        self.est_P = np.diag([0.1, 0.1])

        self.integral_error_est = 0.0
        self.prev_u = 0.0
        self.steps = 0
        self.max_overshoot = 0.0
        self.actual_thrust = self.m * self.g

        return self._get_obs(np.trace(self.est_P), self.true_z, 0.0), {}

    def _get_obs(self, trace_P, z_meas, acc_meas):
        error_z_est = self.target_z - self.est_X[0, 0]
        dot_error_z_est = 0.0 - self.est_X[1, 0]
        return np.array(
            [
                error_z_est,
                dot_error_z_est,
                self.integral_error_est,
                trace_P,
                z_meas,
                acc_meas,
                getattr(self, "actual_thrust", 0.0),
            ],
            dtype=np.float32,
        )

    def step(self, action):
        self.steps += 1

        # Giai ma tin hieu hanh dong DRL
        target_q1 = np.interp(action[0], [-1.0, 1.0], [0.1, 10.0])
        target_q2 = np.interp(action[1], [-1.0, 1.0], [0.1, 10.0])
        target_r1 = np.interp(action[2], [-1.0, 1.0], [0.1, 10.0])
        target_r2 = np.interp(action[3], [-1.0, 1.0], [0.1, 10.0])

        # Loc thong thap chong rung ma tran
        if self.steps == 1:
            self.current_q1 = target_q1
            self.current_q2 = target_q2
            self.current_r1 = target_r1
            self.current_r2 = target_r2
        else:
            alpha = 0.7
            self.current_q1 += (target_q1 - self.current_q1) * alpha
            self.current_q2 += (target_q2 - self.current_q2) * alpha
            self.current_r1 += (target_r1 - self.current_r1) * alpha
            self.current_r2 += (target_r2 - self.current_r2) * alpha

        self.q1_scale, self.q2_scale = self.current_q1, self.current_q2
        self.r1_scale, self.r2_scale = self.current_r1, self.current_r2

        Q_k = np.diag(
            [self.q1_scale * self.Q_base[0, 0], self.q2_scale * self.Q_base[1, 1]]
        )
        R_k = np.diag(
            [self.r1_scale * self.R_base[0, 0], self.r2_scale * self.R_base[1, 1]]
        )

        # LQR tinh toan u_t dua tren trang thai EKF uoc luong
        error_z_est = self.target_z - self.est_X[0, 0]
        dot_error_z_est = 0.0 - self.est_X[1, 0]
        self.integral_error_est = np.clip(
            self.integral_error_est + error_z_est * self.dt, -20.0, 20.0
        )

        X_lqr = np.array([error_z_est, dot_error_z_est, self.integral_error_est])
        delta_u = -np.dot(self.K_lqr, X_lqr)

        u_t = delta_u / self.m
        u_t = np.clip(u_t, -15.0, 15.0)
        target_thrust = self.m * (self.g + u_t)

        if self.stress_test:
            time_t = self.steps * self.dt
            wind_noise = 2.0 * np.sin(time_t) + np.random.normal(0.0, 0.5)
        else:
            wind_noise = np.random.normal(0.0, 0.1)

        target_thrust += wind_noise

        # Cap nhat dong luc hoc thuc te
        self.actual_thrust += (target_thrust - self.actual_thrust) * (
            self.dt / self.tau
        )
        self.actual_thrust = np.clip(
            self.actual_thrust, self.min_thrust, self.max_thrust
        )

        drag_force = -self.c_d * np.abs(self.true_vz) * self.true_vz
        net_force = self.actual_thrust + drag_force - (self.m * self.g)
        acc_z = net_force / self.m

        self.true_vz += acc_z * self.dt
        self.true_z += self.true_vz * self.dt

        if self.render_mode == "human":
            self.drone.update_pose(0.0, 0.0, self.true_z, 0.0, 0.0, 0.0)

        # Mo phong do luong tu cam bien
        z_meas = self.true_z + np.random.normal(0.0, self.sigma_z)
        acc_meas = acc_z + np.random.normal(0.0, self.sigma_acc)
        Y_k = np.array([[z_meas], [acc_meas]])

        # EKF Buoc 1: Du bao (Prediction Step)
        est_drag_force = -self.c_d * np.abs(self.est_X[1, 0]) * self.est_X[1, 0]
        est_acc = (self.actual_thrust + est_drag_force) / self.m - self.g

        vz_pred = self.est_X[1, 0] + est_acc * self.dt
        z_pred = self.est_X[0, 0] + self.est_X[1, 0] * self.dt
        X_pred = np.array([[z_pred], [vz_pred]])

        # Tinh toan Jacobian cho phuong trinh trang thai
        df_dvz = 1.0 - 2.0 * (self.c_d / self.m) * np.abs(self.est_X[1, 0]) * self.dt
        F_k = np.array([[1.0, self.dt], [0.0, df_dvz]], dtype=np.float32)
        P_pred = F_k @ self.est_P @ F_k.T + Q_k

        # EKF Buoc 2: Cap nhat do luong (Update Step)
        z_meas_pred = X_pred[0, 0]
        acc_meas_pred = (
            self.actual_thrust - self.c_d * np.abs(X_pred[1, 0]) * X_pred[1, 0]
        ) / self.m - self.g
        H_X_pred = np.array([[z_meas_pred], [acc_meas_pred]])

        # Tinh toan Jacobian cho phuong trinh do luong
        dh_dvz = -2.0 * (self.c_d / self.m) * np.abs(X_pred[1, 0])
        H_k = np.array([[1.0, 0.0], [0.0, dh_dvz]], dtype=np.float32)

        S_k = H_k @ P_pred @ H_k.T + R_k

        try:
            K_gain = P_pred @ H_k.T @ np.linalg.inv(S_k)
        except np.linalg.LinAlgError:
            K_gain = np.zeros((2, 2))

        self.est_X = X_pred + K_gain @ (Y_k - H_X_pred)
        self.est_P = (np.eye(2) - K_gain @ H_k) @ P_pred

        # 6. Tinh thuong phat (QC Reward) dua tren loi the thuc te (Ground Truth)
        true_error_z = self.target_z - self.true_z
        diff_u = u_t - self.prev_u
        self.prev_u = u_t

        step_reward = (
            np.exp(-self.k_e * abs(true_error_z))
            - (self.w_2 * (u_t**2))
            - (self.w_du * (diff_u**2))
        )

        if abs(true_error_z) < 2.0:
            step_reward += 2.0

        self.max_overshoot = max(
            self.max_overshoot, max(0.0, self.true_z - self.target_z)
        )
        terminated = bool(self.steps >= 200 or abs(true_error_z) > 15.0)

        if terminated:
            if abs(true_error_z) > 15.0:
                step_reward -= 1000.0
            elif self.steps >= 200:
                step_reward += 300.0
            step_reward -= self.w_3 * self.max_overshoot + self.w_4 * self.steps

        trace_P = np.trace(self.est_P)
        return (
            self._get_obs(trace_P, z_meas, acc_meas),
            float(step_reward),
            terminated,
            False,
            {},
        )
