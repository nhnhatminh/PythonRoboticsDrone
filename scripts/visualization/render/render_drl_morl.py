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
from envs.morl_control_env import MORLControlEnv


def get_user_omega():
    # Khối tương tác dòng lệnh thu thập vector ưu tiên mong muốn từ người dùng
    print("\n" + "=" * 85)
    print(" CHOOSE PREFERENCE VECTOR OMEGA (Precision, Energy, Smoothness) ")
    print("=" * 85)
    print("Core target nodes on Pareto Simplex:")
    print(" - Precision Priority : 1.0 0.0 0.0 (Aggressive tracking, high thrust)")
    print(" - Energy Priority    : 0.0 1.0 0.0 (Relaxed tracking, low power)")
    print(" - Smoothness Priority: 0.0 0.0 1.0 (Gradual adjustments, low chattering)")
    print(" - Balanced Profile   : 0.33 0.33 0.34 (Optimal Pareto trade-off)")

    while True:
        try:
            user_input = input("\nEnter 3 weights separated by space (e.g., 0.33 0.33 0.34): ")
            values = [float(x) for x in user_input.strip().split()]

            if len(values) != 3:
                print("[!] Error: Please provide exactly 3 preference values.")
                continue

            omega = np.array(values, dtype=np.float32)

            if np.sum(omega) == 0:
                print("[!] Error: Sum of weights cannot be zero. Please re-enter.")
                continue

            # Chuẩn hóa vector đầu vào về không gian đơn hình Simplex liên tục
            omega = omega / np.sum(omega)
            print(f"[OK] Standardized Preference Vector: [{omega[0]:.3f}, {omega[1]:.3f}, {omega[2]:.3f}]")
            return omega

        except ValueError:
            print("[!] Error: Invalid characters detected. Use numbers only.")


def run_3d_simulation_morl(omega, stress_test=False):
    scenario = "Extreme Storm" if stress_test else "Calm Weather"
    print("\n" + "=" * 115)
    print(f" EVALUATING MULTI-OBJECTIVE AGENT 3D | Scenario: {scenario} ")
    print("=" * 115)

    env = MORLControlEnv(render_mode="human", stress_test=stress_test)
    model_path = os.path.join(DIR_CONFIG["models"], "morl_control", "sac_morl_optimized")

    if not os.path.exists(model_path + ".zip"):
        print(f"[ERROR] Optimized MODRL target model weights missing at: {model_path}.zip")
        return

    model = SAC.load(model_path, env=env)
    obs, info = env.reset(options={"omega": omega})
    done = False
    cumulative_reward = 0.0

    print(f"=> Launching 3D Flight Simulation Framework (Press Ctrl+C to force terminate)...")

    try:
        while not done:
            # Tác tử tính toán hành động dựa trên vector quan sát động học kết hợp tham số ưu tiên omega
            action, _ = model.predict(obs, deterministic=True)

            obs, step_reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            cumulative_reward += step_reward

            # Khối bóc tách viễn trắc phẳng đồng bộ với cấu trúc của toàn hệ thống
            unwrapped = env.unwrapped
            step_count = unwrapped.steps
            current_z = unwrapped.current_z
            z_error = unwrapped.error_z
            u_total = unwrapped.prev_u
            
            w_pid = unwrapped.w_pid * 100.0
            w_flc = unwrapped.w_flc * 100.0
            w_lqr = unwrapped.w_lqr * 100.0
            
            wind = getattr(unwrapped, "wind_noise", 0.0)
            vector_r = info.get("vector_reward", np.zeros(3))

            # Xuất log viễn trắc Terminal chính quy 100% tiếng Anh kiểm soát đa mục tiêu liên tục
            print(
                f"Step: {step_count:03d} | "
                f"Z: {current_z:5.2f}m | "
                f"Err: {z_error:6.3f}m | "
                f"Weights [PID/FLC/LQR]: [{w_pid:4.1f}%, {w_flc:4.1f}%, {w_lqr:4.1f}%] | "
                f"Thrust: {u_total:6.2f}N | "
                f"Wind: {wind:5.2f}N | "
                f"S_Rew: {step_reward:7.2f}"
            )

            plt.pause(0.01)

    except KeyboardInterrupt:
        print("\n[!] Simulation interrupted by user call.")
    finally:
        print("-" * 115)
        print(f"MULTI-OBJECTIVE 3D SIMULATION EPISODE FINISHED ({scenario.upper()})")
        print(f"Total Flight Steps : {env.unwrapped.steps}")
        print(f"Max Overshoot (OS) : {env.unwrapped.max_overshoot:.3f} m")
        print(f"Cumulative Reward  : {cumulative_reward:.2f}")
        print("=" * 115)
        plt.close("all")


def main():
    # Thu thập ý đồ ưu tiên điều khiển đa mục tiêu từ kỹ sư
    omega = get_user_omega()

    # Tự động kích hoạt chuỗi kiểm định song song nối tiếp tương tự Task 1 - 5
    run_3d_simulation_morl(omega, stress_test=False)
    run_3d_simulation_morl(omega, stress_test=True)


if __name__ == "__main__":
    main()