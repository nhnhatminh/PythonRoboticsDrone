import os
import sys
import time
import numpy as np
from stable_baselines3 import PPO

# Cấu hình đường dẫn project
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(project_root)

from envs.drl_pid_env import DronePIDEnv


def main():
    print("=" * 65)
    print(" EVALUATING TRAINED PPO AGENT (DRL-PID) ")
    print("=" * 65)

    # 1. Khởi tạo môi trường
    env = DronePIDEnv(render_mode="human")

    # 2. Tải mô hình PPO
    model_path = os.path.join(project_root, "models", "drl_pid", "ppo_optimized")
    if not os.path.exists(model_path + ".zip"):
        print(f"[ERROR] Model not found at {model_path}.zip")
        return

    model = PPO.load(model_path, env=env)
    print("[OK] Model loaded successfully.")

    obs, info = env.reset()

    done = False
    step_count = 0
    cumulative_qc = 0.0

    print("=> Starting flight simulation (Press Ctrl+C to stop)...")

    # 3. Vòng lặp mô phỏng
    while not done:
        # Chọn hành động tối ưu (deterministic=True)
        action, _states = model.predict(obs, deterministic=True)

        # Giải mã hệ số hiển thị log
        kp = (action[0] + 1.0) * 5.0
        ki = (action[1] + 1.0) * 0.05
        kd = (action[2] + 1.0) * 2.5

        # Thực thi hành động
        obs, step_qc, terminated, truncated, info = env.step(action)
        cumulative_qc += step_qc
        step_count += 1
        done = terminated or truncated

        z_error = obs[0]

        # In log mô phỏng
        print(
            f"Step: {step_count:03d} | Z_Error: {z_error:6.3f}m | "
            f"Kp: {kp:5.2f}, Ki: {ki:6.4f}, Kd: {kd:5.2f} | "
            f"Step QC: {step_qc:7.2f}"
        )

        time.sleep(0.05)

    print("-" * 65)
    print("DRL-PID SIMULATION FINISHED!")
    print(f"Total Steps        : {step_count}")
    print(f"Max Overshoot (OS) : {env.unwrapped.max_overshoot:.3f} m")
    print(f"Cumulative QC      : {cumulative_qc:.2f}")
    print("=" * 65)


if __name__ == "__main__":
    main()
