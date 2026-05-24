import os
import sys
import numpy as np
import pandas as pd
from stable_baselines3 import SAC

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

from config import DIR_CONFIG
from envs.hrl_control_env import HRLControlEnv

DATA_SAVE_DIR = os.path.join(DIR_CONFIG["results_trajectory"], "hrl_control")
os.makedirs(DATA_SAVE_DIR, exist_ok=True)


def execute_high_res_extraction(model_path):
    print(
        "[*] Extracting High-Resolution Telemetry for Hierarchical Control Analysis..."
    )

    # Khoi tao moi truong trong dieu kien sieu bao co gio giat manh de lay du lieu doi chung
    env = HRLControlEnv(render_mode=None, stress_test=True)
    model = SAC.load(model_path)

    obs, _ = env.reset()
    done = False
    data = []

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        unwrapped = env.unwrapped
        meta_step = unwrapped.meta_steps

        # Doc cac bien mang da tan so tu dictionary info
        q_scale = info.get("q_scale", 1.0)
        r_scale = info.get("r_scale", 1.0)
        inner_wind = info.get("inner_wind", [])
        inner_thrust = info.get("inner_thrust", [])
        inner_error = info.get("inner_error", [])

        # Bung mang du lieu (Unpack) tu 2Hz sang chuoi thoi gian 10Hz dong bo liên tuc
        for i in range(len(inner_wind)):
            current_base_step = (meta_step - 1) * unwrapped.inner_steps + (i + 1)
            time_s = current_base_step * unwrapped.dt_base

            data.append(
                {
                    "Time(s)": time_s,
                    "Wind_Disturbance": inner_wind[i],
                    "Meta_Q_Scale": q_scale,
                    "Meta_R_Scale": r_scale,
                    "Base_Thrust(N)": inner_thrust[i],
                    "Z_Error(m)": inner_error[i],
                }
            )

    df_hrl = pd.DataFrame(data)
    save_path = os.path.join(DATA_SAVE_DIR, "hrl_high_res_timeline.csv")
    df_hrl.to_csv(save_path, index=False)
    print(f"    -> Exported high-resolution synchronized timeline to: {save_path}")


def main():
    print("=" * 75)
    print(" HRL TELEMETRY EXTRACTION PIPELINE ")
    print("=" * 75)

    model_path = os.path.join(
        DIR_CONFIG["models"], "hrl_control", "sac_hrl_optimized.zip"
    )
    if not os.path.exists(model_path):
        print(f"[ERROR] Optimized HRL weights missing at: {model_path}")
        return

    execute_high_res_extraction(model_path)
    print("[OK] HRL data extraction completed.")


if __name__ == "__main__":
    main()
