import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# Kết nối đường dẫn gốc dự án (vị trí sâu 4 tầng thư mục)
project_root = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")
)
if project_root not in sys.path:
    sys.path.append(project_root)

from config import DIR_CONFIG
from envs.drl_flc_env import DroneFLCEnv


def physical_to_action(ke_phys, kde_phys, ku_phys):
    # Ánh xạ ngược tham số mờ chuyên gia về không gian hành động [-1, 1]
    a_0 = 2.0 * (ke_phys - 0.01) / (1.0 - 0.01) - 1.0
    a_1 = 2.0 * (kde_phys - 0.01) / (1.0 - 0.01) - 1.0
    a_2 = 2.0 * (ku_phys - 0.1) / (10.0 - 0.1) - 1.0
    return np.array([a_0, a_1, a_2], dtype=np.float32)


def run_baseline_flc_3d(stress_test=False):
    scenario = "Extreme Storm" if stress_test else "Calm Weather"
    print("=" * 85)
    print(f" EVALUATING BASELINE STATIC FLC 3D | {scenario} ")
    print("=" * 85)

    # Khởi tạo môi trường đồ họa mờ 1D phương đứng
    env = DroneFLCEnv(render_mode="human", stress_test=stress_test)
    obs, info = env.reset()
    done = False
    cumulative_qc = 0.0

    # Cấu hình bộ tham số FLC tĩnh từ chuyên gia cơ sở
    static_ke, static_kde, static_ku = 0.1, 0.2, 5.0
    baseline_action = physical_to_action(static_ke, static_kde, static_ku)

    print(
        f"=> Starting Baseline FLC 3D flight simulation (Stress Test: {stress_test}) (Press Ctrl+C to stop)..."
    )

    try:
        while not done:
            # Áp đặt hành động tĩnh cố định suốt chu kỳ bám quỹ đạo
            action = baseline_action

            obs, step_qc, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            unwrapped_env = env.unwrapped
            ke, kde, ku = unwrapped_env.ke, unwrapped_env.kde, unwrapped_env.ku
            cumulative_qc += step_qc
            step_count = unwrapped_env.steps
            time_s = step_count * unwrapped_env.dt
            z_error = unwrapped_env.error_z
            actual_thrust = unwrapped_env.actual_thrust

            # In log đồng bộ với đầy đủ thông số viễn trắc mờ vật lý
            print(
                f"Step: {step_count:03d} | Time: {time_s:4.1f}s | Z: {unwrapped_env.current_z:5.2f}m | "
                f"Z_Error: {z_error:6.3f}m | Ke: {ke:5.3f}, Kde: {kde:5.3f}, Ku: {ku:5.2f} | "
                f"Thrust: {actual_thrust:6.2f}N | QC: {step_qc:7.2f}"
            )

            plt.pause(0.01)

    except KeyboardInterrupt:
        print("\n[!] Simulation stopped by user.")
    finally:
        print("-" * 85)
        print("BASELINE STATIC FLC 3D SIMULATION FINISHED!")
        print(f"Total Steps        : {env.unwrapped.steps}")
        print(f"Max Overshoot (OS) : {env.unwrapped.max_overshoot:.3f} m")
        print(f"Cumulative QC      : {cumulative_qc:.2f}")
        print("=" * 85)
        plt.close("all")


def main():
    run_baseline_flc_3d(stress_test=False)
    run_baseline_flc_3d(stress_test=True)


if __name__ == "__main__":
    main()
