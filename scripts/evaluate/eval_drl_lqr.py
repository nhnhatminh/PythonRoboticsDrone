import os
import sys
import time
import numpy as np
from stable_baselines3 import SAC

# Cấu hình đường dẫn project
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(project_root)

from envs.drl_lqr_env import DroneLQREnv


def main():
    print("=" * 80)
    print(" EVALUATING TRAINED META-AGENT (ADAPTIVE DRL-LQR) ")
    print("=" * 80)

    # 1. Khởi tạo môi trường (Stress Test)
    env = DroneLQREnv(render_mode="human", stress_test=True)
    obs, info = env.reset()

    # 2. Tải mô hình SAC (Meta-Agent)
    model_path = os.path.join(project_root, "models", "drl_lqr", "sac_optimized.zip")
    if not os.path.exists(model_path):
        print(f"[ERROR] Model not found at {model_path}. Please train first.")
        return

    model = SAC.load(model_path, env=env)
    print("[OK] Meta-Agent loaded successfully.")
    print("=> Starting flight simulation (Stress Test: True) (Press Ctrl+C to stop)...")

    done = False
    cumulative_qc = 0.0

    # 3. Vòng lặp mô phỏng
    while not done:
        # Chọn hành động tối ưu (deterministic=True)
        action, _states = model.predict(obs, deterministic=True)

        # Thực thi hành động
        obs, step_qc, terminated, truncated, info = env.step(action)
        cumulative_qc += step_qc
        done = terminated or truncated

        # Giải mã hệ số hiển thị log
        alpha_q1 = np.interp(action[0], [-1, 1], [0.1, 10.0])
        alpha_q2 = np.interp(action[1], [-1, 1], [0.1, 10.0])
        alpha_q3 = np.interp(action[2], [-1, 1], [0.1, 10.0])
        alpha_r = np.interp(action[3], [-1, 1], [0.1, 10.0])

        z_error = obs[0]
        step_count = env.unwrapped.steps

        # Tính trung bình hệ số Q
        q_avg_scale = (alpha_q1 + alpha_q2 + alpha_q3) / 3.0

        print(
            f"Step: {step_count:03d} | Z_Err: {z_error:6.3f}m | "
            f"Q_Scale: {q_avg_scale:4.1f}x, R_Scale: {alpha_r:4.1f}x | "
            f"Step QC: {step_qc:7.2f}"
        )

        time.sleep(0.05)

    print("-" * 80)
    print("ADAPTIVE DRL-LQR SIMULATION FINISHED!")
    print(f"Total Steps        : {env.unwrapped.steps}")
    print(f"Max Overshoot (OS) : {env.unwrapped.max_overshoot:.3f} m")
    print(f"Cumulative QC      : {cumulative_qc:.2f}")
    print("=" * 80)


if __name__ == "__main__":
    main()
