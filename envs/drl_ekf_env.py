import os
import sys
import gymnasium as gym
import numpy as np
from gymnasium import spaces

# Cấu hình đường dẫn thư viện PythonRobotics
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


class DroneEKFEnv(gym.Env):
    def __init__(self, render_mode=None, stress_test=False):
        super(DroneEKFEnv, self).__init__()
        self.render_mode = render_mode
        self.stress_test = stress_test

        # Action: alpha [Q1, Q2, R1, R2] để tối ưu EKF
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)

        # State: [e_z, dot_e_z, int_e, tr_P, z_meas, acc_meas] (tr_P: độ bất định EKF)
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(6,), dtype=np.float32
        )

        # Hằng số vật lý & Khí động học
        self.m, self.g, self.dt = 0.2, 9.81, 0.1
        self.c_drag = 0.05  # Hệ số lực cản
        self.target_z = 10.0

        # Nhiễu cảm biến (Sensor Noise)
        self.sigma_z = 0.2
        self.sigma_acc = 0.5

        # Trọng số LQR (Base Controller)
        self.K_lqr = np.array([-2.404, -3.171, -0.754])

        # Nhiễu cơ sở EKF
        self.Q_base = np.diag([1e-4, 1e-2])
        self.R_base = np.diag([self.sigma_z**2, self.sigma_acc**2])

        # Trọng số Quality Cost (QC)
        self.k_e, self.w_2, self.w_du, self.w_3, self.w_4 = 0.5, 0.05, 0.01, 5.0, 0.01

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

        # Ground Truth (Trạng thái thực tế)
        self.true_z = 5.0
        self.true_vz = 0.0

        # Trạng thái ước lượng (EKF)
        self.est_X = np.array([[5.0], [0.0]], dtype=np.float32)  # [z_est, vz_est]^T
        self.est_P = np.diag([0.1, 0.1])

        # Biến điều khiển
        self.integral_error_est = 0.0
        self.prev_u = 0.0
        self.steps = 0
        self.max_overshoot = 0.0

        return self._get_obs(np.trace(self.est_P), self.true_z, 0.0), {}

    def step(self, action):
        self.steps += 1

        # 1. Giải mã Action thành ma trận Q_k, R_k
        alpha_q1 = np.interp(action[0], [-1, 1], [0.1, 10.0])
        alpha_q2 = np.interp(action[1], [-1, 1], [0.1, 10.0])
        alpha_r1 = np.interp(action[2], [-1, 1], [0.1, 10.0])
        alpha_r2 = np.interp(action[3], [-1, 1], [0.1, 10.0])

        Q_k = np.diag([alpha_q1 * self.Q_base[0, 0], alpha_q2 * self.Q_base[1, 1]])
        R_k = np.diag([alpha_r1 * self.R_base[0, 0], alpha_r2 * self.R_base[1, 1]])

        # 2. Base Controller: LQR tính lực đẩy từ trạng thái ước lượng
        error_z_est = self.target_z - self.est_X[0, 0]
        dot_error_z_est = 0.0 - self.est_X[1, 0]
        self.integral_error_est = np.clip(
            self.integral_error_est + error_z_est * self.dt, -20.0, 20.0
        )

        X_lqr = np.array([[error_z_est], [dot_error_z_est], [self.integral_error_est]])
        delta_u = -(self.K_lqr @ X_lqr)[0]
        u_t = np.clip(delta_u / self.m, -15.0, 15.0)

        # 3. Môi trường Thực: Cập nhật động lực học phi tuyến
        drag_force_mass_ratio = (
            (self.c_drag / self.m) * self.true_vz * abs(self.true_vz)
        )

        if self.stress_test:
            time_t = self.steps * self.dt
            wind_noise = 2.0 * np.sin(time_t) + np.random.normal(0, 0.5)
        else:
            wind_noise = np.random.normal(0, 0.1)

        true_acc = u_t - drag_force_mass_ratio + (wind_noise / self.m)
        self.true_vz += true_acc * self.dt
        self.true_z += self.true_vz * self.dt

        if self.render_mode == "human":
            self.drone.update_pose(0, 0, self.true_z, 0, 0, 0)

        # 4. Mô phỏng tín hiệu cảm biến
        z_meas = self.true_z + np.random.normal(0, self.sigma_z)
        acc_meas = u_t - drag_force_mass_ratio + np.random.normal(0, self.sigma_acc)
        Y_k = np.array([[z_meas], [acc_meas]])

        # 5. Khối EKF: Bước Dự báo (Prediction)
        z_pred = self.est_X[0, 0] + self.est_X[1, 0] * self.dt
        est_drag = (self.c_drag / self.m) * self.est_X[1, 0] * abs(self.est_X[1, 0])
        vz_pred = self.est_X[1, 0] + (u_t - est_drag) * self.dt
        X_pred = np.array([[z_pred], [vz_pred]])

        # Jacobian F (Trạng thái)
        df_dvz = 1.0 - 2.0 * (self.c_drag / self.m) * abs(self.est_X[1, 0]) * self.dt
        F_k = np.array([[1.0, self.dt], [0.0, df_dvz]])
        P_pred = F_k @ self.est_P @ F_k.T + Q_k

        # Bước Cập nhật (Update) & Dự báo đo lường
        z_meas_pred = X_pred[0, 0]
        acc_meas_pred = u_t - (self.c_drag / self.m) * X_pred[1, 0] * abs(X_pred[1, 0])
        H_X_pred = np.array([[z_meas_pred], [acc_meas_pred]])

        # Jacobian H (Đo lường)
        dh_dvz = -2.0 * (self.c_drag / self.m) * abs(X_pred[1, 0])
        H_k = np.array([[1.0, 0.0], [0.0, dh_dvz]])

        # Tính Kalman Gain
        S_k = H_k @ P_pred @ H_k.T + R_k
        try:
            K_gain = P_pred @ H_k.T @ np.linalg.inv(S_k)
        except np.linalg.LinAlgError:
            K_gain = np.zeros((2, 2))

        # Cập nhật trạng thái và ma trận hiệp phương sai
        self.est_X = X_pred + K_gain @ (Y_k - H_X_pred)
        self.est_P = (np.eye(2) - K_gain @ H_k) @ P_pred

        # 6. Tính Reward dựa trên Quality Cost (QC) thực tế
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
            self.max_overshoot, max(0, self.true_z - self.target_z)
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
            ],
            dtype=np.float32,
        )
