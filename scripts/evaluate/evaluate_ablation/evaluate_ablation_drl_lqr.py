import os
import sys
import numpy as np
import pandas as pd
from stable_baselines3 import SAC

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

from config import DIR_CONFIG
from envs.drl_lqr_env import DroneLQREnv

SAVE_DIR = os.path.join(DIR_CONFIG["results_trajectory"], "drl_lqr")
os.makedirs(SAVE_DIR, exist_ok=True)


def evaluate_ablation_trajectory(stress_test=True):
    scenario_label = "true" if stress_test else "false"
    filename = f"ablation_{scenario_label}.csv"

    env = DroneLQREnv(render_mode=None, stress_test=stress_test)

    # Triệt tiêu hình phạt năng lượng và biến thiên cơ cấu chấp hành
    env.unwrapped.w_2 = 0.0
    env.unwrapped.w_du = 0.0

    model_path = os.path.join(
        DIR_CONFIG["models"], "drl_lqr_ablation", "sac_ablated.zip"
    )
    if not os.path.exists(model_path):
        print(f"[ERROR] Ablated model missing at: {model_path}")
        return

    model = SAC.load(model_path, env=env)
    obs, _ = env.reset()
    done = False
    data = []

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, step_qc, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        unwrapped = env.unwrapped

        # Trích xuất hệ số trung bình của ma trận Q
        q_avg = (unwrapped.q1_scale + unwrapped.q2_scale + unwrapped.q3_scale) / 3.0

        data.append(
            {
                "Time(s)": unwrapped.steps * unwrapped.dt,
                "Target_Z(m)": unwrapped.target_z,
                "Z(m)": unwrapped.current_z,
                "Error(m)": unwrapped.error_z,
                "Q_Scale": q_avg,
                "R_Scale": unwrapped.r_scale,
                "QC": step_qc,
            }
        )

    df = pd.DataFrame(data)
    df.to_csv(os.path.join(SAVE_DIR, filename), index=False)
    print(f"[+] Exported Ablated LQR Trajectory: {filename}")


def main():
    print("=" * 65)
    print(" EXTRACTING ABLATED DRL-LQR TELEMETRY DATA ")
    print("=" * 65)
    evaluate_ablation_trajectory(stress_test=False)
    evaluate_ablation_trajectory(stress_test=True)


if __name__ == "__main__":
    main()
