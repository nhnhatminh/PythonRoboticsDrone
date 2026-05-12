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

from envs.meta_control_env import MetaControlEnv


def run_3d_simulation(stress_test=False):
    scenario = "Extreme Storm" if stress_test else "Calm Weather"
    print("=" * 95)
    print(f" EVALUATING TRAINED AGENT (META-CONTROL) 3D | {scenario} ")
    print("=" * 95)

    env = MetaControlEnv(render_mode="human", stress_test=stress_test)
    model_path = os.path.join(project_root, "models", "meta_control", "sac_optimized")

    if not os.path.exists(model_path + ".zip"):
        print(f"[ERROR] Model not found at {model_path}.zip")
        return

    model = SAC.load(model_path, env=env)
    print("[OK] Meta-Agent loaded successfully.")

    obs, info = env.reset()
    done = False
    cumulative_qc = 0.0

    print(
        f"=> Starting 3D flight simulation (Stress Test: {stress_test}) (Press Ctrl+C to stop)..."
    )

    try:
        while not done:
            # Lấy hành động từ mô hình đã hội tụ
            action, _ = model.predict(obs, deterministic=True)

            # Cập nhật môi trường
            obs, step_qc, terminated, truncated, info = env.step(action)
            cumulative_qc += step_qc
            done = terminated or truncated

            # Lấy dữ liệu chi tiết từ môi trường gốc
            unwrapped_env = env.unwrapped
            step_count = unwrapped_env.steps
            z_error = unwrapped_env.error_z
            u_total = unwrapped_env.prev_u

            # Trích xuất 3 trọng số hòa trộn từ dictionary info
            w_pid, w_flc, w_lqr = info["weights"]

            # In log đồng bộ, 100% tiếng Anh, làm nổi bật tỷ lệ % của 3 chuyên gia
            print(
                f"Step: {step_count:03d} | Z_Err: {z_error:6.3f}m | "
                f"W_PID: {w_pid*100:4.1f}% W_FLC: {w_flc*100:4.1f}% W_LQR: {w_lqr*100:4.1f}% | "
                f"U_Tot: {u_total:6.2f}N | QC: {step_qc:7.2f}"
            )

            # Giữ nhịp Render 3D khớp với Frame Rate (Chống nghẽn CPU)
            plt.pause(0.01)

    except KeyboardInterrupt:
        print("\n[!] Simulation stopped by user.")
    finally:
        print("-" * 95)
        print("META-CONTROL 3D SIMULATION FINISHED!")
        print(f"Total Steps        : {env.unwrapped.steps}")
        print(f"Max Overshoot (OS) : {env.unwrapped.max_overshoot:.3f} m")
        print(f"Cumulative QC      : {cumulative_qc:.2f}")
        print("=" * 95)
        plt.close("all")


def main():
    run_3d_simulation(stress_test=False)
    run_3d_simulation(stress_test=True)


if __name__ == "__main__":
    main()
