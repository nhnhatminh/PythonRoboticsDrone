import os
import sys
import time
import numpy as np

# Đường dẫn
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(project_root)

from envs.drl_pid_env import DronePIDEnv


def main():
    print("=" * 65)
    print(" EVALUATING BASELINE CLASSICAL PID (STATIC) ")
    print("=" * 65)

    env = DronePIDEnv(render_mode="human")
    obs, info = env.reset()

    # Thiết lập bộ PID tĩnh
    static_kp = 5.65
    static_ki = 0.074
    static_kd = 2.95

    print(f"=> Using Static PID: Kp={static_kp}, Ki={static_ki}, Kd={static_kd}")
    print("=> Starting flight simulation (Press Ctrl+C to stop)...")

    # Ánh xạ ngược về Action Space [-1, 1]
    a_0 = (static_kp / 5.0) - 1.0
    a_1 = (static_ki / 0.05) - 1.0
    a_2 = (static_kd / 2.5) - 1.0
    static_action = np.array([a_0, a_1, a_2], dtype=np.float32)

    done = False
    step_count = 0
    cumulative_qc = 0.0

    while not done:
        obs, step_qc, terminated, truncated, info = env.step(static_action)
        cumulative_qc += step_qc
        step_count += 1
        done = terminated or truncated

        z_error = obs[0]
        # In log đồng nhất format
        print(
            f"Step: {step_count:03d} | Z_Error: {z_error:6.3f}m | "
            f"Kp: {static_kp:5.2f}, Ki: {static_ki:6.4f}, Kd: {static_kd:5.2f} | "
            f"Step QC: {step_qc:7.2f}"
        )

        time.sleep(0.05)

    print("-" * 65)
    print("BASELINE SIMULATION FINISHED!")
    print(f"Total Steps        : {step_count}")
    print(f"Max Overshoot (OS) : {env.unwrapped.max_overshoot:.3f} m")
    print(f"Cumulative QC      : {cumulative_qc:.2f}")
    print("=" * 65)


if __name__ == "__main__":
    main()
