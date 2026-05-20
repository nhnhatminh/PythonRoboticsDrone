import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import SAC

# Lùi 3 cấp: render -> visualization -> scripts -> gốc
project_root = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)
sys.path.append(project_root)

from envs.morl_control_env import MORLControlEnv


def get_user_omega():
    # Yêu cầu người dùng nhập vector ưu tiên omega từ bàn phím
    print("\n" + "=" * 80)
    print(" CHOOSE PREFERENCE VECTOR OMEGA (Precision, Energy, Smoothness) ")
    print("=" * 80)
    print("Example edge cases:")
    print(" - Precision Priority : 1.0 0.0 0.0 (Fast tracking, aggressive thrust)")
    print(" - Energy Priority    : 0.0 1.0 0.0 (Slow tracking, minimal thrust)")
    print(" - Smoothness Priority: 0.0 0.0 1.0 (Very smooth and gradual control)")
    print(" - Balanced           : 0.33 0.33 0.34 (Optimal trade-off)")

    while True:
        try:
            user_input = input(
                "\nEnter 3 values separated by space (e.g., 1.0 0.0 0.0): "
            )
            values = [float(x) for x in user_input.strip().split()]

            if len(values) != 3:
                print("[!] Please enter exactly 3 numbers.")
                continue

            omega = np.array(values, dtype=np.float32)

            # Chuẩn hóa vector để tổng bằng 1 (Đơn hình chuẩn)
            if np.sum(omega) == 0:
                print("[!] Sum of weights cannot be zero. Try again.")
                continue

            omega = omega / np.sum(omega)
            print(
                f"[OK] Normalized Omega Vector: [{omega[0]:.3f}, {omega[1]:.3f}, {omega[2]:.3f}]"
            )
            return omega

        except ValueError:
            print("[!] Invalid input. Please enter numbers only.")


def run_3d_simulation_morl(omega, stress_test=True):
    scenario = "Extreme Storm" if stress_test else "Calm Weather"
    print("\n" + "=" * 95)
    print(f" EVALUATING MULTI-OBJECTIVE AGENT 3D | {scenario} ")
    print("=" * 95)

    # Khởi tạo môi trường với chế độ hiển thị 3D
    env = MORLControlEnv(render_mode="human", stress_test=stress_test)
    model_path = os.path.join(
        project_root, "models", "morl_control", "sac_morl_optimized"
    )

    if not os.path.exists(model_path + ".zip"):
        print(f"[ERROR] Model not found at {model_path}.zip")
        return

    # Tải mạng Nơ-ron đa mục tiêu
    model = SAC.load(model_path, env=env)
    print("[OK] MORL C-SAC Agent loaded successfully.")

    # Tiêm vector ưu tiên omega vào môi trường thông qua tham số options
    obs, info = env.reset(options={"omega": omega})
    done = False
    cumulative_scalar_reward = 0.0

    print(
        f"=> Starting 3D flight simulation (Stress Test: {stress_test}) (Press Ctrl+C to stop)..."
    )

    try:
        while not done:
            # Tác tử C-SAC đưa ra hành động dựa trên trạng thái động học và omega
            action, _ = model.predict(obs, deterministic=True)

            # Cập nhật môi trường vật lý
            obs, step_reward, terminated, truncated, info = env.step(action)
            cumulative_scalar_reward += step_reward
            done = terminated or truncated

            # Trích xuất dữ liệu chi tiết
            unwrapped_env = env.unwrapped
            step_count = unwrapped_env.steps
            z_error = unwrapped_env.error_z
            u_total = unwrapped_env.prev_u

            # Trích xuất vector phần thưởng thành phần
            vector_r = info["vector_reward"]

            # In log đồng bộ hiển thị rõ sự tương tác đa mục tiêu
            print(
                f"Step: {step_count:03d} | Z_Err: {z_error:6.3f}m | "
                f"U_Tot: {u_total:6.2f}N | "
                f"R_Vec: [{vector_r[0]:5.2f}, {vector_r[1]:6.2f}, {vector_r[2]:6.2f}] | "
                f"R_Sca: {step_reward:7.2f}"
            )

            # Giữ nhịp Render 3D khớp với Frame Rate (Chống nghẽn CPU)
            plt.pause(0.01)

    except KeyboardInterrupt:
        print("\n[!] Simulation stopped by user.")
    finally:
        print("-" * 95)
        print("MORL 3D SIMULATION FINISHED!")
        print(f"Total Steps        : {env.unwrapped.steps}")
        print(f"Max Overshoot (OS) : {env.unwrapped.max_overshoot:.3f} m")
        print(f"Cumulative Reward  : {cumulative_scalar_reward:.2f}")
        print("=" * 95)
        plt.close("all")


def main():
    # Lấy vector ưu tiên từ người dùng
    omega = get_user_omega()

    # Khởi chạy mô phỏng 3D trong điều kiện Siêu bão để thấy rõ sự đánh đổi
    run_3d_simulation_morl(omega, stress_test=True)


if __name__ == "__main__":
    main()
