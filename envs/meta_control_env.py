import os
import sys
import gymnasium as gym
import numpy as np
import scipy.linalg as la
from gymnasium import spaces
from stable_baselines3 import PPO, SAC

# Thiết lập hệ thống kết nối đường dẫn đến các thư viện động lực học ngoài
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
python_robotics_path = os.path.join(project_root, "external_libs", "PythonRobotics", "AerialNavigation", "drone_3d_trajectory_following")
if python_robotics_path not in sys.path:
    sys.path.append(python_robotics_path)

from Quadrotor import Quadrotor
from config import DIR_CONFIG


class FuzzyEngine:
    # Động cơ Logic mờ toán học Mamdani cấu hình tĩnh phục vụ giải mã hành động cho chuyên gia DRL-FLC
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
        p = self.mfs[label]
        if len(p) == 3:
            return max(0.0, min((x - p[0]) / (p[1] - p[0]) if p[1] > p[0] else 1.0, (p[2] - x) / (p[2] - p[1]) if p[2] > p[1] else 1.0))
        return max(0.0, min((x - p[0]) / (p[1] - p[0]) if p[1] > p[0] else 1.0, 1.0, (p[3] - x) / (p[3] - p[2]) if p[3] > p[2] else 1.0))

    def inference(self, e_norm, de_norm):
        fuzz_e = [self.evaluate_mf(e_norm, label) for label in self.labels]
        fuzz_de = [self.evaluate_mf(de_norm, label) for label in self.labels]
        output_activation = {label: 0.0 for label in self.labels}
        for i in range(5):
            for j in range(5):
                output_activation[self.rules[i, j]] = max(output_activation[self.rules[i, j]], min(fuzz_e[i], fuzz_de[j]))
        samples = np.linspace(-1.0, 1.0, 21)
        num, den = 0.0, 1e-6
        for x in samples:
            combined = max([min(self.evaluate_mf(x, l), output_activation[l]) for l in self.labels])
            num += x * combined
            den += combined
        return num / den


class MetaControlEnv(gym.Env):
    # Hệ thống môi trường siêu điều phối thông minh kết hợp mạng nơ-ron đa tác tử phân cấp
    def __init__(self, render_mode=None, stress_test=False):
        super(MetaControlEnv, self).__init__()
        self.render_mode = render_mode
        self.stress_test = stress_test
        self.fuzzy_engine = FuzzyEngine()

        # Không gian hành động 3 chiều tương ứng cấu trúc điều phối DRL Meta-Control
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

        # Không gian quan sát vĩ mô 11 chiều chứa toàn bộ dữ liệu trạng thái và cấu trúc trọng số trực tuyến
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(11,), dtype=np.float32)

        # Định nghĩa hệ thông số động lực học vật lý cơ sở của Quadrotor phương đứng
        self.m, self.g, self.dt = 0.2, 9.81, 0.1
        self.target_z = 10.0
        self.c_d, self.tau = 0.05, 0.05
        self.max_thrust, self.min_thrust = 15.0, 0.0

        # Tham số cấu hình nền tảng cho bộ hồi tiếp ma trận tuyến tính LQR nội bộ
        self.A = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
        self.B = np.array([[0.0], [-1.0 / self.m], [0.0]], dtype=np.float32)
        self.Q_base = np.diag([0.0044, 0.04, 0.0025])
        self.R_base = np.array([[0.0044]])

        # Đồng bộ hệ siêu tham số phạt chất lượng hàm thưởng toán học đạt chuẩn C0 liên tục
        self.k_e, self.w_2, self.w_du, self.w_3, self.w_4 = 0.5, 0.002, 0.01, 5.0, 0.01
        self.lambda_w = 0.5

        # Khối nạp năng lượng phần cứng: Tự động cấu trúc hóa và nạp 100% tệp trọng số đã tối ưu học sâu từ Task 1, 2, 3
        print("\n[*] Nạp hệ thống trọng số tác tử thông minh tầng chấp hành...")
        pid_path = os.path.join(DIR_CONFIG["models"], "drl_pid", "ppo_optimized.zip")
        flc_path = os.path.join(DIR_CONFIG["models"], "drl_flc", "sac_optimized.zip")
        lqr_path = os.path.join(DIR_CONFIG["models"], "drl_lqr", "sac_optimized.zip")

        self.sub_agent_pid = PPO.load(pid_path) if os.path.exists(pid_path) else None
        self.sub_agent_flc = SAC.load(flc_path) if os.path.exists(flc_path) else None
        self.sub_agent_lqr = SAC.load(lqr_path) if os.path.exists(lqr_path) else None

        if not (self.sub_agent_pid and self.sub_agent_flc and self.sub_agent_lqr):
            print("[CẢNH BÁO MÃ NGUỒN]: Không tìm thấy đầy đủ tệp trọng số con tối ưu hóa. Hệ thống tự động kích hoạt chế độ Fallback tĩnh!")

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.drone = Quadrotor(
            x=0.0, y=0.0, z=5.0, roll=0.0, pitch=0.0, yaw=0.0, size=1.0,
            show_animation=(self.render_mode == "human"),
        )
        self.current_z, self.v_z = 5.0, 0.0
        self.error_z, self.dot_error_z, self.integral_error = 5.0, 0.0, 0.0
        self.prev_u, self.steps, self.max_overshoot = 0.0, 0, 0.0
        self.actual_thrust = self.m * self.g

        # Khởi tạo các mỏ neo theo dõi trạng thái vi phân nội bộ của từng mạng chấp hành con
        self.sub_flc_prev_u = 0.0
        self.sub_lqr_initialized = False
        self.sub_lqr_q1, self.sub_lqr_q2, self.sub_lqr_q3, self.sub_lqr_r = 1.0, 1.0, 1.0, 1.0

        self.prev_weights = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float32)
        self.w_pid, self.w_flc, self.w_lqr = 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0
        
        # Đồng bộ hóa dữ liệu đề xuất ngay tại bước khởi tạo để làm mượt vector quan sát dải đầu
        self.u_proposals = self._get_expert_proposals()
        return self._get_obs(), {}

    def _get_obs(self):
        return np.concatenate(
            [
                [self.error_z, self.dot_error_z, self.integral_error, self.current_z, getattr(self, "actual_thrust", 0.0)],
                self.u_proposals,
                self.prev_weights,
            ]
        ).astype(np.float32)

    def _get_expert_proposals(self):
        # Khối xử lý song song đa nhiệm trích xuất dòng lệnh từ cấu trúc mạng nơ-ron Actor trực tuyến độc lập
        sub_obs = np.array([self.error_z, self.dot_error_z, self.integral_error, self.current_z, getattr(self, "actual_thrust", 0.0)], dtype=np.float32)

        # 1. Đoạn xử lý giải mã và thực thi cho chính sách DRL-PID (PPO)
        if self.sub_agent_pid is not None:
            action_pid, _ = self.sub_agent_pid.predict(sub_obs, deterministic=True)
            kp = (action_pid[0] + 1.0) * 5.0
            ki = (action_pid[1] + 1.0) * 0.05
            kd = (action_pid[2] + 1.0) * 2.5
            u_pid = kp * self.error_z + ki * self.integral_error + kd * self.dot_error_z
        else:
            u_pid = (5.65 * self.error_z) + (0.074 * self.integral_error) + (2.95 * self.dot_error_z)

        # 2. Đoạn xử lý giải mã và thực thi cho chính sách DRL-FLC (SAC)
        if self.sub_agent_flc is not None:
            action_flc, _ = self.sub_agent_flc.predict(sub_obs, deterministic=True)
            ke = np.interp(action_flc[0], [-1.0, 1.0], [0.01, 1.0])
            kde = np.interp(action_flc[1], [-1.0, 1.0], [0.01, 1.0])
            ku = np.interp(action_flc[2], [-1.0, 1.0], [0.1, 10.0])
            e_norm = np.clip(self.error_z * ke, -1.0, 1.0)
            de_norm = np.clip(self.dot_error_z * kde, -1.0, 1.0)
            # TỐI ƯU CỐT LÕI: Tính toán bước nhảy lực dựa trên điểm xuất phát thực tế đã đồng bộ vòng kín
            u_flc = np.clip(self.sub_flc_prev_u + self.fuzzy_engine.inference(e_norm, de_norm) * ku, -15.0, 15.0)
        else:
            e_norm = np.clip(self.error_z * 0.1, -1.0, 1.0)
            de_norm = np.clip(self.dot_error_z * 0.2, -1.0, 1.0)
            u_flc = self.prev_u + (self.fuzzy_engine.inference(e_norm, de_norm) * 5.0)

        # 3. Đoạn xử lý giải mã và thực thi cho chính sách DRL-LQR (SAC)
        if self.sub_agent_lqr is not None:
            action_lqr, _ = self.sub_agent_lqr.predict(sub_obs, deterministic=True)
            t_q1 = np.interp(action_lqr[0], [-1.0, 1.0], [0.1, 10.0])
            t_q2 = np.interp(action_lqr[1], [-1.0, 1.0], [0.1, 10.0])
            t_q3 = np.interp(action_lqr[2], [-1.0, 1.0], [0.1, 10.0])
            t_r  = np.interp(action_lqr[3], [-1.0, 1.0], [0.1, 10.0])

            if not self.sub_lqr_initialized:
                self.sub_lqr_q1, self.sub_lqr_q2, self.sub_lqr_q3, self.sub_lqr_r = t_q1, t_q2, t_q3, t_r
                self.sub_lqr_initialized = True
            else:
                alpha = 0.12
                self.sub_lqr_q1 += (t_q1 - self.sub_lqr_q1) * alpha
                self.sub_lqr_q2 += (t_q2 - self.sub_lqr_q2) * alpha
                self.sub_lqr_q3 += (t_q3 - self.sub_lqr_q3) * alpha
                self.sub_lqr_r  += (t_r - self.sub_lqr_r) * alpha

            Q_t = np.diag([self.sub_lqr_q1 * self.Q_base[0, 0], self.sub_lqr_q2 * self.Q_base[1, 1], self.sub_lqr_q3 * self.Q_base[2, 2]])
            R_t = np.array([[self.sub_lqr_r * self.R_base[0, 0]]])

            X_lqr = np.array([[self.error_z], [self.dot_error_z], [self.integral_error]])
            try:
                P_mat = la.solve_continuous_are(self.A, self.B, Q_t, R_t)
                K_mat = np.linalg.inv(R_t) @ self.B.T @ P_mat
                delta_u_lqr = -(K_mat @ X_lqr)[0, 0]
                u_lqr = delta_u_lqr / self.m
            except la.LinAlgError:
                u_lqr = 0.0
        else:
            X_lqr = np.array([[self.error_z], [self.dot_error_z], [self.integral_error]])
            try:
                P_mat = la.solve_continuous_are(self.A, self.B, self.Q_base, self.R_base)
                K_mat = np.linalg.inv(self.R_base) @ self.B.T @ P_mat
                u_lqr = (-(K_mat @ X_lqr)[0, 0]) / self.m
            except la.LinAlgError:
                u_lqr = 0.0

        return np.array([u_pid, u_flc, u_lqr], dtype=np.float32)

    def step(self, action):
        self.steps += 1

        # Trích xuất và cập nhật song song tín hiệu đề xuất từ bộ ba mạng thông minh con trực tuyến
        self.u_proposals = self._get_expert_proposals()

        # Khối chuẩn hóa Softmax kết hợp bộ lọc thông thấp làm mượt dải trọng số điều phối tối cao
        exp_a = np.exp(action)
        target_weights = exp_a / np.sum(exp_a)

        if self.steps == 1:
            self.w_pid, self.w_flc, self.w_lqr = target_weights[0], target_weights[1], target_weights[2]
        else:
            alpha_w = 0.15
            self.w_pid += (target_weights[0] - self.w_pid) * alpha_w
            self.w_flc += (target_weights[1] - self.w_flc) * alpha_w
            self.w_lqr += (target_weights[2] - self.w_lqr) * alpha_w

        current_weights = np.array([self.w_pid, self.w_flc, self.w_lqr], dtype=np.float32)

        u_total = np.dot(current_weights, self.u_proposals)
        u_total = np.clip(u_total, -15.0, 15.0)

        # Khối tính toán và cập nhật động lực học phi tuyến thực tế của Drone dưới tác động bão gió giật Dryden
        target_thrust = self.m * (self.g + u_total)

        if self.stress_test:
            time_t = self.steps * self.dt
            wind_noise = 2.0 * np.sin(time_t) + np.random.normal(0.0, 0.5)
        else:
            wind_noise = np.random.normal(0.0, 0.1)

        target_thrust += wind_noise

        self.actual_thrust += (target_thrust - self.actual_thrust) * (self.dt / self.tau)
        self.actual_thrust = np.clip(self.actual_thrust, self.min_thrust, self.max_thrust)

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
        self.integral_error = np.clip(self.integral_error + self.error_z * self.dt, -20.0, 20.0)

        diff_u = u_total - self.prev_u
        
        weight_jump_penalty = self.lambda_w * np.sum((current_weights - self.prev_weights) ** 2)

        # TỐI ƯU CỐT LÕI: Cưỡng bức đồng bộ hóa khâu hồi tiếp vòng kín dập tắt hoàn toàn linear drift dải cuối
        self.prev_u = u_total
        self.prev_weights = current_weights
        self.sub_flc_prev_u = u_total 

        # Hàm thưởng tối ưu hóa chất lượng toán học đạt cấu trúc liên tục C0 tại biên 2m
        if abs(self.error_z) > 2.0:
            r_precision = 1.0 - (abs(self.error_z) / 15.0)
        else:
            r_precision = np.exp(-self.k_e * abs(self.error_z)) + (13.0 / 15.0 - np.exp(-2.0 * self.k_e))

        step_reward = r_precision - (self.w_2 * (u_total**2)) - (self.w_du * (diff_u**2)) - weight_jump_penalty

        self.max_overshoot = max(self.max_overshoot, max(0.0, self.current_z - self.target_z))

        # Khối kiểm định điều kiện biên kết thúc chu kỳ và trừng phạt cuối hành trình
        terminated = bool(self.steps >= 200 or abs(self.error_z) > 15.0)

        if terminated:
            if abs(self.error_z) > 15.0:
                step_reward -= 1000.0
            elif self.steps >= 200:
                step_reward += 300.0
            step_reward -= self.w_3 * self.max_overshoot + self.w_4 * self.steps

        return self._get_obs(), float(step_reward), terminated, False, {}