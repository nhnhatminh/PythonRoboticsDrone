import os
import sys
import numpy as np
import matplotlib.pyplot as plt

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

from envs.drl_ekf_env import DroneEKFEnv


def get_static_baseline_action():
    # Ánh xạ tĩnh cấu hình ma trận hiệp phương sai Q và R mặc định (Hệ số tỷ lệ 1.0)
    return np.array([-0.81818, -0.81818, -0.81818, -0.81818], dtype=np.float32)


def run_baseline_ekf_3d(stress_test=False):
    scenario = "Extreme Storm" if stress_test else "Calm Weather"
    print("=" * 120)
    print(f" EVALUATING BASELINE STATIC EKF 3D (FIXED COVARIANCE) | {scenario} ")
    print("=" * 120)

    # Khởi tạo môi trường đồ họa lọc Kalman mở rộng 1D phương đứng dựa trên Ground Truth
    env = DroneEKFEnv(render_mode="human", stress_test=stress_test)
    obs, info = env.reset()
    done = False
    cumulative_qc = 0.0

    print(
        f"=> Starting Baseline EKF 3D flight simulation (Stress Test: {stress_test}) (Press Ctrl+C to stop)..."
    )

    try:
        while not done:
            action = get_static_baseline_action()

            obs, step_qc, terminated, truncated, info = env.step(action)
            cumulative_qc += step_qc
            done = terminated or truncated

            # Khối bóc tách viễn trắc đa biến từ môi trường lõi đã chính quy hóa
            unwrapped_env = env.unwrapped
            step_count = unwrapped_env.steps
            true_z = unwrapped_env.true_z
            z_est = unwrapped_env.est_X[0, 0]
            v_z = unwrapped_env.true_vz
            true_error = unwrapped_env.target_z - true_z
            trace_P = np.trace(unwrapped_env.est_P)
            
            # Khôi phục hệ số ma trận tại runtime
            q_avg = (unwrapped_env.q1_scale + unwrapped_env.q2_scale) / 2.0
            r_avg = (unwrapped_env.r1_scale + unwrapped_env.r2_scale) / 2.0
            wind = getattr(unwrapped_env, "wind_noise", 0.0)

            # Xuất log telemetry đa biến đồng bộ cấu trúc hình học thực tế và độ bất định tr(P)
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
        print("BASELINE STATIC EKF 3D SIMULATION FINISHED!")
        print(f"Total Steps        : {env.unwrapped.steps}")
        print(f"Max Overshoot (OS) : {env.unwrapped.max_overshoot:.3f} m")
        print(f"Cumulative QC      : {cumulative_qc:.2f}")
        print("=" * 120)
        plt.close("all")


def main():
    run_baseline_ekf_3d(stress_test=False)
    run_baseline_ekf_3d(stress_test=True)


if __name__ == "__main__":
    main()