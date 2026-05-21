import os
import sys
import numpy as np
import pandas as pd
from stable_baselines3 import PPO

# Kết nối định tuyến
project_root = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)
if project_root not in sys.path:
    sys.path.append(project_root)

from config import DIR_CONFIG
from envs.drl_pid_env import DronePIDEnv

# Lưu chung vào thư mục drl_pid để dễ dàng vẽ biểu đồ đối chứng song song
SAVE_DIR = os.path.join(DIR_CONFIG["results_trajectory"], "drl_pid")
os.makedirs(SAVE_DIR, exist_ok=True)


def evaluate_ablation_trajectory(stress_test=True):
    scenario = "stress" if stress_test else "nominal"
    filename = f"{scenario}_ablation.csv"

    # Khởi tạo môi trường
    env = DronePIDEnv(stress_test=stress_test)

    # Kích hoạt Ablation Mode (Zero-Touch)
    env.unwrapped.w_2 = 0.0
    env.unwrapped.w_du = 0.0

    # Nạp mô hình Ablated
    model_path = os.path.join(
        DIR_CONFIG["models"], "drl_pid_ablation", "ppo_ablated.zip"
    )
    if not os.path.exists(model_path):
        print(f"[ERROR] Ablated model not found at {model_path}")
        return

    model = PPO.load(model_path, env=env)

    obs, _ = env.reset()
    done = False
    data = []

    while not done:
        action, _ = model.predict(obs, deterministic=True)

        # Giải mã Kp, Ki, Kd
        kp = (action[0] + 1.0) * 5.0
        ki = (action[1] + 1.0) * 0.05
        kd = (action[2] + 1.0) * 2.5

        obs, step_qc, term, trunc, _ = env.step(action)
        unwrapped = env.unwrapped

        # Khôi phục tín hiệu Lực đẩy thực tế (Thrust)
        u_t = (
            (kp * unwrapped.error_z)
            + (ki * unwrapped.integral_error)
            + (kd * unwrapped.dot_error_z)
        )
        thrust = unwrapped.m * (unwrapped.g + u_t)
        # Giả lập lại khâu bão hòa để dữ liệu viễn trắc khớp vật lý
        actual_thrust = np.clip(thrust, unwrapped.min_thrust, unwrapped.max_thrust)

        data.append(
            {
                "Time(s)": unwrapped.steps * unwrapped.dt,
                "Target_Z(m)": unwrapped.target_z,
                "Z(m)": unwrapped.current_z,
                "Error(m)": unwrapped.error_z,
                "Kp": kp,
                "Ki": ki,
                "Kd": kd,
                "Thrust(N)": actual_thrust,
                "QC": step_qc,
            }
        )
        done = term or trunc

    df = pd.DataFrame(data)
    df.to_csv(os.path.join(SAVE_DIR, filename), index=False)
    print(f"[+] Exported Ablation Trajectory Data: {filename}")


def main():
    print("=" * 65)
    print(" EXTRACTING ABLATED DRL-PID TRAJECTORY (ZERO-TOUCH) ")
    print("=" * 65)
    evaluate_ablation_trajectory(stress_test=False)
    evaluate_ablation_trajectory(stress_test=True)
    print("[OK] Done.")


if __name__ == "__main__":
    main()
