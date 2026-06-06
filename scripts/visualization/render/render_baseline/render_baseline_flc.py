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

from envs.drl_flc_env import DroneFLCEnv


def physical_to_action(ke_phys, kde_phys, ku_phys):
    # Ánh xạ ngược tham số mờ chuyên gia về không gian hành động chuẩn hóa [-1, 1]
    a_0 = 2.0 * (ke_phys - 0.01) / (1.0 - 0.01) - 1.0
    a_1 = 2.0 * (kde_phys - 0.01) / (1.0 - 0.01) - 1.0
    a_2 = 2.0 * (ku_phys - 0.1) / (10.0 - 0.1) - 1.0
    return np.array([a_0, a_1, a_2], dtype=np.float32)


def run_baseline_flc_3d(stress_test=False):
    scenario = "Extreme Storm" if stress_test else "Calm Weather"
    print("=" * 105)
    print(f" EVALUATING BASELINE STATIC FLC 3D | {scenario} ")
    print("=" * 105)

    # Khởi tạo môi trường đồ họa mờ 1D phương đứng
    env = DroneFLCEnv(render_mode="human", stress_test=stress_test)
    obs, info = env.reset()
    done = False
    cumulative_qc = 0.0

    # Cấu hình bộ tham số FLC tĩnh từ chuyên gia cơ sở (Trùng khớp 100% với evaluate)
    static_ke, static_kde, static_ku = 0.1, 0.2, 5.0
    baseline_action = physical_to_action(static_ke, static_kde, static_ku)

    print(
        f"=> Starting Baseline FLC 3D flight simulation (Stress Test: {stress_test}) (Press Ctrl+C to stop)..."
    )

    try:
        while not done:
            action = baseline_action

            obs, step_qc, terminated, truncated, info = env.step(action)
            cumulative_qc += step_qc
            done = terminated or truncated

            # Khối bóc tách viễn trắc đa biến từ môi trường lõi đã chính quy hóa
            unwrapped_env = env.unwrapped
            step_count = unwrapped_env.steps
            current_z = unwrapped_env.current_z
            z_error = unwrapped_env.error_z
            v_z = unwrapped_env.v_z
            int_err = unwrapped_env.integral_error
            ke = unwrapped_env.ke
            kde = unwrapped_env.kde
            ku = unwrapped_env.ku
            wind = getattr(unwrapped_env, "wind_noise", 0.0)

            # Xuất log telemetry đa biến đồng bộ cấu trúc hình học và vật lý mờ
            print(
                f"Step: {step_count:03d} | "
                f"Z: {current_z:5.2f}m | "
                f"Vz: {v_z:6.2f}m/s | "
                f"Err: {z_error:6.3f}m | "
                f"Int_Err: {int_err:7.3f}m.s | "
                f"Ke: {ke:5.3f}, Kde: {kde:5.3f}, Ku: {ku:5.2f} | "
                f"Wind: {wind:6.2f}N | "
                f"QC: {step_qc:7.2f}"
            )

            plt.pause(0.01)

    except KeyboardInterrupt:
        print("\n[!] Simulation stopped by user.")
    finally:
        print("-" * 105)
        print("BASELINE STATIC FLC 3D SIMULATION FINISHED!")
        print(f"Total Steps        : {env.unwrapped.steps}")
        print(f"Max Overshoot (OS) : {env.unwrapped.max_overshoot:.3f} m")
        print(f"Cumulative QC      : {cumulative_qc:.2f}")
        print("=" * 105)
        plt.close("all")


def main():
    run_baseline_flc_3d(stress_test=False)
    run_baseline_flc_3d(stress_test=True)


if __name__ == "__main__":
    main()