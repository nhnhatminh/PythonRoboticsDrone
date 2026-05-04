import os
import sys
import numpy as np
import pandas as pd
from stable_baselines3 import SAC

# Cấu hình đường dẫn project
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(project_root)

from envs.drl_ekf_env import DroneEKFEnv


def run_evaluation(stress_test=False):
    scenario_name = "Extreme Storm (Nonlinear)" if stress_test else "Calm Weather"
    file_name = "stress_true.csv" if stress_test else "stress_false.csv"

    print("-" * 65)
    print(f"[*] Evaluating DRL-EKF | Scenario: {scenario_name}")

    # 1. Khởi tạo môi trường
    env = DroneEKFEnv(render_mode=None, stress_test=stress_test)
    obs, info = env.reset()

    # 2. Tải mô hình SAC
    model_path = os.path.join(project_root, "models", "drl_ekf", "sac_optimized.zip")
    if not os.path.exists(model_path):
        print(f"[ERROR] Model not found at {model_path}. Please train first.")
        return

    model = SAC.load(model_path, env=env)

    # 3. Khởi tạo bộ đệm dữ liệu
    trajectory_data = []
    done = False
    cumulative_qc = 0.0

    print("    -> Simulating flight...")

    # 4. Vòng lặp mô phỏng
    while not done:
        # Chọn hành động tối ưu
        action, _states = model.predict(obs, deterministic=True)

        obs, reward, terminated, truncated, info = env.step(action)
        cumulative_qc += reward
        done = terminated or truncated

        # --- TRÍCH XUẤT DỮ LIỆU ---
        unwrapped_env = env.unwrapped
        step = unwrapped_env.steps
        time_sec = step * unwrapped_env.dt

        true_z = unwrapped_env.true_z
        est_z = unwrapped_env.est_X[0, 0]
        target_z = unwrapped_env.target_z

        # Giải mã hệ số Q, R
        alpha_q1 = np.interp(action[0], [-1, 1], [0.1, 10.0])
        alpha_q2 = np.interp(action[1], [-1, 1], [0.1, 10.0])
        alpha_r1 = np.interp(action[2], [-1, 1], [0.1, 10.0])
        alpha_r2 = np.interp(action[3], [-1, 1], [0.1, 10.0])

        # Trace(P): Độ bất định EKF
        trace_p = np.trace(unwrapped_env.est_P)

        trajectory_data.append(
            {
                "Step": step,
                "Time(s)": time_sec,
                "Target_Z(m)": target_z,
                "True_Z(m)": true_z,
                "Est_Z(m)": est_z,
                "Error_True(m)": target_z - true_z,
                "Error_Est(m)": target_z - est_z,
                "Q_Scale_Z": alpha_q1,
                "Q_Scale_Vz": alpha_q2,
                "R_Scale_Z": alpha_r1,
                "R_Scale_Acc": alpha_r2,
                "Trace_P": trace_p,
                "QC_Reward": reward,
            }
        )

    # 5. Lưu dữ liệu CSV
    df = pd.DataFrame(trajectory_data)

    save_dir = os.path.join(project_root, "results", "trajectory_data", "task4_ekf")
    os.makedirs(save_dir, exist_ok=True)

    save_path = os.path.join(save_dir, file_name)
    df.to_csv(save_path, index=False)

    print(
        f"    -> Finished! Steps: {unwrapped_env.steps} | Cumulative QC: {cumulative_qc:.2f}"
    )
    print(f"    -> Max Overshoot: {unwrapped_env.max_overshoot:.3f}m")
    print(f"    -> Data saved to: {save_path}")


def main():
    print("=" * 65)
    print(" GENERATING TRAJECTORY DATA FOR TASK 4: DRL-EKF ")
    print("=" * 65)

    # Kịch bản tĩnh lặng
    run_evaluation(stress_test=False)

    # Kịch bản nhiễu động
    run_evaluation(stress_test=True)

    print("=" * 65)


if __name__ == "__main__":
    main()
