import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import SAC

# Khối định tuyến tìm thư mục gốc dự án tự động (Dynamic Project Root Resolver)
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = None
while current_dir != os.path.dirname(current_dir):
    if os.path.exists(os.path.join(current_dir, "envs")):
        project_root = current_dir
        break
    current_dir = os.path.dirname(current_dir)

if project_root and project_root not in sys.path:
    sys.path.append(project_root)
else:
    # Cơ chế fallback dự phòng cấu trúc tĩnh 4 tầng
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))

from config import DIR_CONFIG
from envs.drl_ekf_env import DroneEKFEnv


def run_3d_simulation(stress_test=False):
    scenario = "Extreme Storm" if stress_test else "Calm Weather"
    print("=" * 120)
    print(f" EVALUATING TRAINED AGENT (DRL-EKF) 3D | {scenario} ")
    print("=" * 120)

    env = DroneEKFEnv(render_mode="human", stress_test=stress_test)
    model_path = os.path.join(DIR_CONFIG["models"], "drl_ekf", "sac_optimized")

    if not os.path.exists(model_path + ".zip"):
        print(f"[ERROR] Model not found at {model_path}.zip")
        return

    model = SAC.load(model_path, env=env)
    print("[OK] Agent loaded successfully.")

    obs, info = env.reset()
    done = False
    cumulative_qc = 0.0

    print(
        f"=> Starting 3D flight simulation (Stress Test: {stress_test}) (Press Ctrl+C to stop)..."
    )

    try:
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, step_qc, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            # Khối bóc tách viễn trắc đa biến từ môi trường lõi đã chính quy hóa
            unwrapped_env = env.unwrapped
            step_count = unwrapped_env.steps
            true_z = unwrapped_env.true_z
            z_est = unwrapped_env.est_X[0, 0]
            v_z = unwrapped_env.true_vz
            true_error = unwrapped_env.target_z - true_z
            trace_P = np.trace(unwrapped_env.est_P)
            
            # Trích xuất dữ liệu ma trận thích nghi trực tuyến từ mạng SAC
            q_avg = (unwrapped_env.q1_scale + unwrapped_env.q2_scale) / 2.0
            r_avg = (unwrapped_env.r1_scale + unwrapped_env.r2_scale) / 2.0
            wind = getattr(unwrapped_env, "wind_noise", 0.0)
            cumulative_qc += step_qc

            # Xuất log telemetry đa biến đồng bộ cấu trúc hình học thực tế và độ bất định tr(P) thích nghi
            print(
                f"Step: {step_count:03d} | "
                f"Z_True: {true_z:5.2f}m | "
                f"Z_Est: {z_est:5.2f}m | "
                f"Vz: {v_z:6.2f}m/s | "
                f"Err: {true_error:6.3f}m | "
                f"tr(P): {trace_P:6.4f} | "
                f"Q_Avg: {q_avg:5.2f}, R_Avg: {r_avg:5.2f} | "
                f"Wind: {wind:6.2f}N | "
                f"QC: {step_qc:7.2f}"
            )

            plt.pause(0.01)

    except KeyboardInterrupt:
        print("\n[!] Simulation stopped by user.")
    finally:
        print("-" * 120)
        print("DRL-EKF 3D SIMULATION FINISHED!")
        print(f"Total Steps        : {env.unwrapped.steps}")
        print(f"Max Overshoot (OS) : {env.unwrapped.max_overshoot:.3f} m")
        print(f"Cumulative QC      : {cumulative_qc:.2f}")
        print("=" * 120)
        plt.close("all")


def main():
    run_3d_simulation(stress_test=False)
    run_3d_simulation(stress_test=True)


if __name__ == "__main__":
    main()