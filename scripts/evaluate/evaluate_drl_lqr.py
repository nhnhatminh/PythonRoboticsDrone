import os
import sys
import numpy as np
import pandas as pd
from stable_baselines3 import SAC

# Lùi 2 cấp về project gốc
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(project_root)

from envs.drl_lqr_env import DroneLQREnv


def run_simulation(env, model=None, is_baseline=False):
    """Chạy mô phỏng 1 episode và thu thập dữ liệu quỹ đạo"""
    obs, _ = env.reset()
    done = False
    data = []

    # Action tĩnh cho Baseline LQR (alpha = 1.0 -> Giữ nguyên ma trận Bryson)
    # Ánh xạ: alpha = 1.0 thuộc dải [0.1, 10.0] -> action = -0.818 thuộc dải [-1, 1]
    static_action = np.array([-0.818, -0.818, -0.818, -0.818], dtype=np.float32)

    while not done:
        if is_baseline:
            action = static_action
        else:
            action, _ = model.predict(obs, deterministic=True)

        # Giải mã các hệ số Scaling Factors (alpha)
        alpha_q1 = np.interp(action[0], [-1, 1], [0.1, 10.0])
        alpha_q2 = np.interp(action[1], [-1, 1], [0.1, 10.0])
        alpha_q3 = np.interp(action[2], [-1, 1], [0.1, 10.0])
        alpha_r = np.interp(action[3], [-1, 1], [0.1, 10.0])

        # Lấy trung bình hệ số ma trận Q để đồ thị không bị rối
        q_avg_scale = (alpha_q1 + alpha_q2 + alpha_q3) / 3.0

        obs, step_qc, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        unwrapped_env = env.unwrapped
        data.append(
            {
                "Time(s)": unwrapped_env.steps * unwrapped_env.dt,
                "Target_Z(m)": unwrapped_env.target_z,
                "Z(m)": unwrapped_env.current_z,
                "Q_Scale": q_avg_scale,
                "R_Scale": alpha_r,
                "Error(m)": unwrapped_env.error_z,
                "QC": step_qc,
            }
        )

    return pd.DataFrame(data)


def freeze_data(stress_test=False):
    """Thực thi việc chạy mô phỏng và lưu dữ liệu CSV"""
    scenario = "Extreme Storm" if stress_test else "Calm Weather"
    print(f"[*] Freezing DRL-LQR data | Scenario: {scenario}")

    env = DroneLQREnv(render_mode=None, stress_test=stress_test)
    model_path = os.path.join(project_root, "models", "drl_lqr", "sac_optimized.zip")

    if not os.path.exists(model_path):
        print(f"[ERROR] Model not found: {model_path}")
        return

    model = SAC.load(model_path, env=env)

    # Chạy mô phỏng song song cho cả hai bộ điều khiển
    df_base = run_simulation(env, is_baseline=True)
    df_drl = run_simulation(env, model=model, is_baseline=False)

    # Sửa lỗi Data Truncation: Sử dụng mảng master index có chiều dài lớn nhất
    max_len = max(len(df_base), len(df_drl))
    master_time = np.arange(max_len) * env.dt

    # Gộp dữ liệu, xử lý bất đối xứng thời gian sinh tồn bằng pd.Series
    df_merged = pd.DataFrame(
        {
            "Time(s)": master_time,
            "Target_Z(m)": env.target_z,
            "Base_Z(m)": pd.Series(df_base["Z(m)"]),
            "DRL_Z(m)": pd.Series(df_drl["Z(m)"]),
            "Base_Error(m)": pd.Series(df_base["Error(m)"]),
            "DRL_Error(m)": pd.Series(df_drl["Error(m)"]),
            "DRL_Q_Scale": pd.Series(df_drl["Q_Scale"]),
            "DRL_R_Scale": pd.Series(df_drl["R_Scale"]),
            "Base_QC": pd.Series(df_base["QC"]),
            "DRL_QC": pd.Series(df_drl["QC"]),
        }
    )

    # Lưu file CSV
    save_dir = os.path.join(project_root, "results", "trajectory_data", "drl_lqr")
    os.makedirs(save_dir, exist_ok=True)
    file_name = "stress_true.csv" if stress_test else "stress_false.csv"
    save_path = os.path.join(save_dir, file_name)

    df_merged.to_csv(save_path, index=False)
    print(f"    -> File exported: {save_path}")


def main():
    print("=" * 65)
    print(" GENERATING TRAJECTORY DATA FOR DRL-LQR ")
    print("=" * 65)
    freeze_data(stress_test=False)
    freeze_data(stress_test=True)
    print("=" * 65)


if __name__ == "__main__":
    main()
