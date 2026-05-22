import os
import sys
import numpy as np
import pandas as pd
from stable_baselines3 import SAC

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

from config import DIR_CONFIG
from envs.drl_flc_env import DroneFLCEnv

SAVE_DIR = os.path.join(DIR_CONFIG["results_trajectory"], "drl_flc")
os.makedirs(SAVE_DIR, exist_ok=True)


def evaluate_ablation_trajectory(stress_test=True):
    scenario_label = "true" if stress_test else "false"
    filename = f"ablation_{scenario_label}.csv"

    env = DroneFLCEnv(render_mode=None, stress_test=stress_test)

    # Can thiệp ngoại vi triệt tiêu hàm phạt
    env.unwrapped.w_2 = 0.0
    env.unwrapped.w_du = 0.0

    model_path = os.path.join(
        DIR_CONFIG["models"], "drl_flc_ablation", "sac_ablated.zip"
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

        data.append(
            {
                "Time(s)": unwrapped.steps * unwrapped.dt,
                "Target_Z(m)": unwrapped.target_z,
                "Z(m)": unwrapped.current_z,
                "Error(m)": unwrapped.error_z,
                "Ke": unwrapped.ke,
                "Kde": unwrapped.kde,
                "Ku": unwrapped.ku,
                "QC": step_qc,
            }
        )

    df = pd.DataFrame(data)
    df.to_csv(os.path.join(SAVE_DIR, filename), index=False)
    print(f"[+] Exported Ablated FLC Trajectory: {filename}")


def main():
    print("=" * 65)
    print(" EXTRACTING ABLATED DRL-FLC TELEMETRY DATA ")
    print("=" * 65)
    evaluate_ablation_trajectory(stress_test=False)
    evaluate_ablation_trajectory(stress_test=True)


if __name__ == "__main__":
    main()
