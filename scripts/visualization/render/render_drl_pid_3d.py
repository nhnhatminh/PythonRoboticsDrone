import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO

# Kết nối định tuyến dự án
project_root = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)
sys.path.append(project_root)

# Sử dụng hạ tầng chuẩn hóa
from config import DIR_CONFIG
from envs.drl_pid_env import DronePIDEnv


def run_3d_simulation(stress_test=False):
    scenario = "Extreme Storm" if stress_test else "Calm Weather"
    print("=" * 95)
    print(f" EVALUATING TRAINED AGENT (DRL-PID) 3D | {scenario} ")
    print("=" * 95)

    env = DronePIDEnv(render_mode="human", stress_test=stress_test)

    # Nạp đường dẫn từ config tập trung
    model_path = os.path.join(DIR_CONFIG["models"], "drl_pid", "ppo_optimized")

    if not os.path.exists(model_path + ".zip"):
        print(f"[ERROR] Model not found at {model_path}.zip")
        return

    model = PPO.load(model_path, env=env)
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

            # Giải mã hệ số
            kp = (action[0] + 1.0) * 5.0
            ki = (action[1] + 1.0) * 0.05
            kd = (action[2] + 1.0) * 2.5

            obs, step_qc, terminated, truncated, info = env.step(action)
            cumulative_qc += step_qc
            done = terminated or truncated

            unwrapped_env = env.unwrapped
            step_count = unwrapped_env.steps
            z_error = unwrapped_env.error_z
            current_z = unwrapped_env.current_z

            # Phục hồi giá trị Lực đẩy (Thrust) để chứng minh khả năng bù trọng trường
            u_t = (
                (kp * z_error)
                + (ki * unwrapped_env.integral_error)
                + (kd * unwrapped_env.dot_error_z)
            )
            thrust = unwrapped_env.m * (unwrapped_env.g + u_t)

            # In log đồng bộ với đầy đủ thông số viễn trắc
            print(
                f"Step: {step_count:03d} | Z: {current_z:5.2f}m | Z_Error: {z_error:6.3f}m | "
                f"Kp: {kp:5.2f}, Ki: {ki:6.4f}, Kd: {kd:5.2f} | "
                f"Thrust: {thrust:6.2f}N | QC: {step_qc:7.2f}"
            )

            plt.pause(0.01)

    except KeyboardInterrupt:
        print("\n[!] Simulation stopped by user.")
    finally:
        print("-" * 95)
        print("DRL-PID 3D SIMULATION FINISHED!")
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
