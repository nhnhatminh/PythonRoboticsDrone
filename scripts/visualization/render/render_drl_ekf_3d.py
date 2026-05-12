import os
import sys
import time
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import SAC

# Lùi 3 cấp thư mục về project gốc: render -> visualization -> scripts -> gốc
project_root = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)
sys.path.append(project_root)

from envs.drl_ekf_env import DroneEKFEnv


def main():
    print("=" * 85)
    print(" EVALUATING TRAINED META-ESTIMATOR (DRL-EKF) 3D ")
    print("=" * 85)

    # Chọn kịch bản: True (Nhiễu động), False (Tĩnh lặng)
    STRESS_TEST = True
    env = DroneEKFEnv(render_mode="human", stress_test=STRESS_TEST)

    # Tải mô hình SAC
    model_path = os.path.join(project_root, "models", "drl_ekf", "sac_optimized")
    if not os.path.exists(model_path + ".zip"):
        print(f"[ERROR] Model not found at {model_path}.zip")
        return

    model = SAC.load(model_path, env=env)
    print("[OK] Meta-Estimator loaded successfully.")

    obs, info = env.reset()

    done = False
    step_count = 0
    cumulative_qc = 0.0

    print(
        f"=> Starting 3D flight simulation (Stress Test: {STRESS_TEST}) (Press Ctrl+C to stop)..."
    )

    try:
        # Vòng lặp mô phỏng
        while not done:
            action, _states = model.predict(obs, deterministic=True)

            # Giải mã hệ số ma trận Q và R (Tương tự như trong env)
            alpha_q1 = np.interp(action[0], [-1, 1], [0.1, 10.0])
            alpha_q2 = np.interp(action[1], [-1, 1], [0.1, 10.0])
            alpha_r1 = np.interp(action[2], [-1, 1], [0.1, 10.0])
            alpha_r2 = np.interp(action[3], [-1, 1], [0.1, 10.0])

            # Tính trung bình để log hiển thị gọn gàng hơn
            q_avg_scale = (alpha_q1 + alpha_q2) / 2.0
            r_avg_scale = (alpha_r1 + alpha_r2) / 2.0

            obs, step_qc, terminated, truncated, info = env.step(action)
            cumulative_qc += step_qc
            done = terminated or truncated
            step_count = env.unwrapped.steps

            # Trích xuất dữ liệu nội tại từ môi trường
            true_z = env.unwrapped.true_z
            est_z = env.unwrapped.est_X[0, 0]
            trace_p = np.trace(env.unwrapped.est_P)

            # In log mô phỏng đồng bộ format
            print(
                f"Step: {step_count:03d} | True_Z: {true_z:6.3f}m, Est_Z: {est_z:6.3f}m | "
                f"Q_Scale: {q_avg_scale:4.1f}x, R_Scale: {r_avg_scale:4.1f}x | "
                f"Tr(P): {trace_p:6.4f} | Step QC: {step_qc:7.2f}"
            )

            # Khớp nhịp với tốc độ render của PythonRobotics
            plt.pause(0.01)

    except KeyboardInterrupt:
        print("\n[!] Simulation stopped by user.")

    finally:
        print("-" * 85)
        print("DRL-EKF 3D SIMULATION FINISHED!")
        print(f"Total Steps        : {step_count}")
        print(f"Max Overshoot (OS) : {env.unwrapped.max_overshoot:.3f} m")
        print(f"Cumulative QC      : {cumulative_qc:.2f}")
        print("=" * 85)
        plt.close("all")


if __name__ == "__main__":
    main()
