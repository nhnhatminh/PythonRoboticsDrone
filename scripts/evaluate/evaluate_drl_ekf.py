import os
import sys
import numpy as np
import pandas as pd
from stable_baselines3 import PPO

# Lùi 2 cấp về project gốc
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(project_root)

from envs.drl_pid_env import DronePIDEnv


def run_simulation(env, model=None, is_baseline=False):
    """Chạy mô phỏng 1 episode và thu thập dữ liệu"""
    obs, _ = env.reset()
    done = False
    data = []

    # Action tĩnh cho Baseline (Kp=5.65, Ki=0.074, Kd=2.95)
    static_action = np.array(
        [(5.65 / 5.0) - 1.0, (0.074 / 0.05) - 1.0, (2.95 / 2.5) - 1.0], dtype=np.float32
    )

    while not done:
        if is_baseline:
            action = static_action
        else:
            action, _ = model.predict(obs, deterministic=True)

        # Giải mã thông số
        kp = (action[0] + 1.0) * 5.0
        ki = (action[1] + 1.0) * 0.05
        kd = (action[2] + 1.0) * 2.5

        obs, step_qc, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        unwrapped_env = env.unwrapped
        data.append(
            {
                "Time(s)": unwrapped_env.steps * unwrapped_env.dt,
                "Target_Z(m)": unwrapped_env.target_z,
                "Z(m)": unwrapped_env.current_z,
                "Kp": kp,
                "Ki": ki,
                "Kd": kd,
                "Error(m)": unwrapped_env.error_z,
                "QC": step_qc,
            }
        )

    return pd.DataFrame(data)


def freeze_data(stress_test=False):
    scenario = "Extreme Storm" if stress_test else "Calm Weather"
    # Sửa log in ra thành tiếng Anh
    print(f"[*] Freezing DRL-PID data | Scenario: {scenario}")

    env = DronePIDEnv(render_mode=None, stress_test=stress_test)
    model_path = os.path.join(project_root, "models", "drl_pid", "ppo_optimized.zip")
    model = PPO.load(model_path, env=env)

    # Chạy mô phỏng song song
    df_base = run_simulation(env, is_baseline=True)
    df_drl = run_simulation(env, model=model, is_baseline=False)

    # Gộp dữ liệu lại
    df_merged = pd.DataFrame(
        {
            "Time(s)": df_base["Time(s)"],
            "Target_Z(m)": df_base["Target_Z(m)"],
            "Base_Z(m)": df_base["Z(m)"],
            "DRL_Z(m)": df_drl["Z(m)"],
            "Base_Error(m)": df_base["Error(m)"],
            "DRL_Error(m)": df_drl["Error(m)"],
            "DRL_Kp": df_drl["Kp"],
            "DRL_Ki": df_drl["Ki"],
            "DRL_Kd": df_drl["Kd"],
            "Base_QC": df_base["QC"],
            "DRL_QC": df_drl["QC"],
        }
    )

    # Lưu CSV
    save_dir = os.path.join(project_root, "results", "trajectory_data", "drl_pid")
    os.makedirs(save_dir, exist_ok=True)
    file_name = "stress_true.csv" if stress_test else "stress_false.csv"
    save_path = os.path.join(save_dir, file_name)

    df_merged.to_csv(save_path, index=False)
    # Sửa log in ra thành tiếng Anh
    print(f"    -> File exported: {save_path}")


def main():
    print("=" * 65)
    print(" GENERATING TRAJECTORY DATA FOR DRL-PID ")
    print("=" * 65)
    freeze_data(stress_test=False)
    freeze_data(stress_test=True)
    print("=" * 65)


if __name__ == "__main__":
    main()
