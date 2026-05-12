import os
import sys
import time
import numpy as np

# Lùi 2 cấp thư mục về project gốc
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(project_root)

from envs.drl_flc_env import DroneFLCEnv


def physical_to_action(ke_phys, kde_phys, ku_phys):
    """
    Hàm toán học ánh xạ ngược các giá trị vật lý do con người chọn
    về không gian hành động [-1, 1] để môi trường Gymnasium hiểu được.
    """
    # Inverse của hàm np.interp đã dùng trong envs/drl_flc_env.py
    a_0 = 2.0 * (ke_phys - 0.01) / (1.0 - 0.01) - 1.0
    a_1 = 2.0 * (kde_phys - 0.01) / (1.0 - 0.01) - 1.0
    a_2 = 2.0 * (ku_phys - 0.1) / (10.0 - 0.1) - 1.0
    return np.array([a_0, a_1, a_2], dtype=np.float32)


def main():
    print("=" * 65)
    print(" EVALUATING BASELINE FLC (MANUAL TUNING) ")
    print("=" * 65)

    # Khởi tạo môi trường FLC với gió thường (stress_test=False)
    env = DroneFLCEnv(render_mode="human", stress_test=False)
    obs, info = env.reset()

    # Thiết lập bộ FLC tĩnh (Kinh nghiệm chuyên gia thiết kế bằng tay)
    static_ke = 0.1
    static_kde = 0.2
    static_ku = 5.0

    print(f"=> Using Static FLC: Ke={static_ke}, Kde={static_kde}, Ku={static_ku}")
    print("=> Starting flight simulation (Press Ctrl+C to stop)...")

    # Quy đổi về mảng Action
    static_action = physical_to_action(static_ke, static_kde, static_ku)

    done = False
    step_count = 0
    cumulative_qc = 0.0

    while not done:
        obs, step_qc, terminated, truncated, info = env.step(static_action)
        cumulative_qc += step_qc
        step_count += 1
        done = terminated or truncated

        z_error = obs[0]
        # In log đồng nhất format với PID để dễ đối chứng
        print(
            f"Step: {step_count:03d} | Z_Error: {z_error:6.3f}m | "
            f"Ke: {static_ke:5.3f}, Kde: {static_kde:5.3f}, Ku: {static_ku:5.2f} | "
            f"Step QC: {step_qc:7.2f}"
        )

        time.sleep(0.05)

    print("-" * 65)
    print("BASELINE FLC SIMULATION FINISHED!")
    print(f"Total Steps        : {step_count}")
    print(f"Max Overshoot (OS) : {env.unwrapped.max_overshoot:.3f} m")
    print(f"Cumulative QC      : {cumulative_qc:.2f}")
    print("=" * 65)


if __name__ == "__main__":
    main()
