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

from envs.drl_lqr_env import DroneLQREnv


def run_3d_simulation(stress_test=False):
    scenario = "Extreme Storm" if stress_test else "Calm Weather"
    print("=" * 85)
    print(f" EVALUATING TRAINED AGENT (DRL-LQR) 3D | {scenario} ")
    print("=" * 85)

    env = DroneLQREnv(render_mode="human", stress_test=stress_test)
    model_path = os.path.join(project_root, "models", "drl_lqr", "sac_optimized")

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

            # Giải mã hệ số Scaling Factors (alpha)
            alpha_q1 = np.interp(action[0], [-1, 1], [0.1, 10.0])
            alpha_q2 = np.interp(action[1], [-1, 1], [0.1, 10.0])
            alpha_q3 = np.interp(action[2], [-1, 1], [0.1, 10.0])
            alpha_r = np.interp(action[3], [-1, 1], [0.1, 10.0])

            # Tính trung bình hệ số Q để log hiển thị gọn gàng
            q_avg_scale = (alpha_q1 + alpha_q2 + alpha_q3) / 3.0

            obs, step_qc, terminated, truncated, info = env.step(action)
            cumulative_qc += step_qc
            done = terminated or truncated

            unwrapped_env = env.unwrapped
            step_count = unwrapped_env.steps
            z_error = unwrapped_env.error_z

            # In log đồng bộ, 100% tiếng Anh
            print(
                f"Step: {step_count:03d} | Z_Error: {z_error:6.3f}m | "
                f"Q_Scale: {q_avg_scale:4.1f}x, R_Scale: {alpha_r:4.1f}x | "
                f"Step QC: {step_qc:7.2f}"
            )

            # Giữ nhịp Render 3D khớp với Frame Rate
            plt.pause(0.01)

    except KeyboardInterrupt:
        print("\n[!] Simulation stopped by user.")
    finally:
        print("-" * 85)
        print("DRL-LQR 3D SIMULATION FINISHED!")
        print(f"Total Steps        : {env.unwrapped.steps}")
        print(f"Max Overshoot (OS) : {env.unwrapped.max_overshoot:.3f} m")
        print(f"Cumulative QC      : {cumulative_qc:.2f}")
        print("=" * 85)
        plt.close("all")


def main():
    run_3d_simulation(stress_test=False)
    run_3d_simulation(stress_test=True)


if __name__ == "__main__":
    main()
