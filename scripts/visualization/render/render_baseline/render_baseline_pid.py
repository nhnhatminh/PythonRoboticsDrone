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

from envs.drl_pid_env import DronePIDEnv


def get_baseline_action():
    # Ánh xạ bộ ba số tĩnh Kp=5.65, Ki=0.074, Kd=2.95 về miền [-1, 1]
    return np.array(
        [(5.65 / 5.0) - 1.0, (0.074 / 0.05) - 1.0, (2.95 / 2.5) - 1.0],
        dtype=np.float32,
    )


def run_baseline_3d_simulation(stress_test=False):
    scenario = "Extreme Storm" if stress_test else "Calm Weather"
    print("=" * 95)
    print(f" EVALUATING BASELINE STATIC PID 3D | {scenario} ")
    print("=" * 95)

    # Khởi tạo môi trường đồ họa 1D phương đứng
    env = DronePIDEnv(render_mode="human", stress_test=stress_test)
    obs, info = env.reset()
    done = False
    cumulative_qc = 0.0

    print(
        f"=> Starting Baseline 3D flight simulation (Stress Test: {stress_test}) (Press Ctrl+C to stop)..."
    )

    try:
        while not done:
            # Áp đặt hành động tĩnh từ hằng số chuyên gia
            action = get_baseline_action()

            # Giải mã hệ số để hiển thị log đồng bộ
            kp = (action[0] + 1.0) * 5.0
            ki = (action[1] + 1.0) * 0.05
            kd = (action[2] + 1.0) * 2.5

            obs, step_qc, terminated, truncated, info = env.step(action)
            cumulative_qc += step_qc
            done = terminated or truncated

            # Khối bóc tách viễn trắc từ môi trường lõi đã chính quy hóa
            unwrapped_env = env.unwrapped
            step_count = unwrapped_env.steps
            current_z = unwrapped_env.current_z
            z_error = unwrapped_env.error_z
            v_z = unwrapped_env.v_z
            int_err = unwrapped_env.integral_error
            wind = getattr(unwrapped_env, "wind_noise", 0.0)

            # Xuất log telemetry đa biến thời gian thực lên màn hình terminal
            print(
                f"Step: {step_count:03d} | "
                f"Z: {current_z:5.2f}m | "
                f"Vz: {v_z:6.2f}m/s | "
                f"Err: {z_error:6.3f}m | "
                f"Int_Err: {int_err:7.3f}m.s | "
                f"Kp: {kp:5.2f}, Ki: {ki:6.4f}, Kd: {kd:5.2f} | "
                f"Wind: {wind:6.2f}N | "
                f"QC: {step_qc:7.2f}"
            )

            plt.pause(0.01)

    except KeyboardInterrupt:
        print("\n[!] Simulation stopped by user.")
    finally:
        print("-" * 95)
        print("BASELINE PID 3D SIMULATION FINISHED!")
        print(f"Total Steps        : {env.unwrapped.steps}")
        print(f"Max Overshoot (OS) : {env.unwrapped.max_overshoot:.3f} m")
        print(f"Cumulative QC      : {cumulative_qc:.2f}")
        print("=" * 95)
        plt.close("all")


def main():
    run_baseline_3d_simulation(stress_test=False)
    run_baseline_3d_simulation(stress_test=True)


if __name__ == "__main__":
    main()