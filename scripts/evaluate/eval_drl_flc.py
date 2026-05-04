import os
import sys
import time
import numpy as np
from stable_baselines3 import SAC

# Cấu hình đường dẫn project
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(project_root)

from envs.drl_flc_env import DroneFLCEnv


def main():
    print("=" * 65)
    print(" EVALUATING TRAINED SAC AGENT (DRL-FLC) ")
    print("=" * 65)

    # Chọn kịch bản: True (Nhiễu động), False (Tĩnh lặng)
    STRESS_TEST = False
    env = DroneFLCEnv(render_mode="human", stress_test=STRESS_TEST)

    # Tải mô hình SAC
    model_path = os.path.join(project_root, "models", "drl_flc", "sac_optimized")
    if not os.path.exists(model_path + ".zip"):
        print(f"[ERROR] Model not found at {model_path}.zip")
        return

    model = SAC.load(model_path, env=env)
    print("[OK] Model loaded successfully.")

    obs, info = env.reset()

    done = False
    step_count = 0
    cumulative_qc = 0.0

    print(
        f"=> Starting flight simulation (Stress Test: {STRESS_TEST}) (Press Ctrl+C to stop)..."
    )

    while not done:
        action, _states = model.predict(obs, deterministic=True)

        # Giải mã hệ số hiển thị log
        ke = np.interp(action[0], [-1, 1], [0.01, 1.0])
        kde = np.interp(action[1], [-1, 1], [0.01, 1.0])
        ku = np.interp(action[2], [-1, 1], [0.1, 10.0])

        obs, step_qc, terminated, truncated, info = env.step(action)
        cumulative_qc += step_qc
        step_count += 1
        done = terminated or truncated

        z_error = obs[0]

        # In log mô phỏng
        print(
            f"Step: {step_count:03d} | Z_Error: {z_error:6.3f}m | "
            f"Ke: {ke:5.3f}, Kde: {kde:5.3f}, Ku: {ku:6.2f} | "
            f"Step QC: {step_qc:7.2f}"
        )

        time.sleep(0.05)

    print("-" * 65)
    print("DRL-FLC SIMULATION FINISHED!")
    print(f"Total Steps        : {step_count}")
    print(f"Max Overshoot (OS) : {env.unwrapped.max_overshoot:.3f} m")
    print(f"Cumulative QC      : {cumulative_qc:.2f}")
    print("=" * 65)


if __name__ == "__main__":
    main()
