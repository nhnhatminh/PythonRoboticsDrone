import os
import sys
import numpy as np
import pandas as pd
from stable_baselines3 import SAC

# Back 2 levels to project root
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(project_root)

from envs.drl_flc_env import DroneFLCEnv


def run_simulation(env, model=None, is_baseline=False):
    """Run 1 episode and collect trajectory data"""
    obs, _ = env.reset()
    done = False
    data = []

    # Static action for Baseline FLC (Ke=0.1, Kde=0.2, Ku=5.0)
    a0 = 2.0 * (0.1 - 0.01) / (1.0 - 0.01) - 1.0
    a1 = 2.0 * (0.2 - 0.01) / (1.0 - 0.01) - 1.0
    a2 = 2.0 * (5.0 - 0.1) / (10.0 - 0.1) - 1.0
    static_action = np.array([a0, a1, a2], dtype=np.float32)

    while not done:
        if is_baseline:
            action = static_action
        else:
            action, _ = model.predict(obs, deterministic=True)

        # Decode scaling factors
        ke = np.interp(action[0], [-1, 1], [0.01, 1.0])
        kde = np.interp(action[1], [-1, 1], [0.01, 1.0])
        ku = np.interp(action[2], [-1, 1], [0.1, 10.0])

        obs, step_qc, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        unwrapped_env = env.unwrapped
        data.append(
            {
                "Time(s)": unwrapped_env.steps * unwrapped_env.dt,
                "Target_Z(m)": unwrapped_env.target_z,
                "Z(m)": unwrapped_env.current_z,
                "Ke": ke,
                "Kde": kde,
                "Ku": ku,
                "Error(m)": unwrapped_env.error_z,
                "QC": step_qc,
            }
        )

    return pd.DataFrame(data)


def freeze_data(stress_test=False):
    scenario = "Extreme Storm" if stress_test else "Calm Weather"
    print(f"[*] Freezing DRL-FLC data | Scenario: {scenario}")

    env = DroneFLCEnv(render_mode=None, stress_test=stress_test)
    model_path = os.path.join(project_root, "models", "drl_flc", "sac_optimized.zip")

    if not os.path.exists(model_path):
        print(f"[ERROR] Model not found: {model_path}")
        return

    model = SAC.load(model_path, env=env)

    # Run simulations
    df_base = run_simulation(env, is_baseline=True)
    df_drl = run_simulation(env, model=model, is_baseline=False)

    # Fix Data Truncation Bug: Use maximum length for master index
    max_len = max(len(df_base), len(df_drl))
    master_time = np.arange(max_len) * env.dt

    # Merge data and handle asymmetric survival times
    df_merged = pd.DataFrame(
        {
            "Time(s)": master_time,
            "Target_Z(m)": env.target_z,
            "Base_Z(m)": pd.Series(df_base["Z(m)"]),
            "DRL_Z(m)": pd.Series(df_drl["Z(m)"]),
            "Base_Error(m)": pd.Series(df_base["Error(m)"]),
            "DRL_Error(m)": pd.Series(df_drl["Error(m)"]),
            "DRL_Ke": pd.Series(df_drl["Ke"]),
            "DRL_Kde": pd.Series(df_drl["Kde"]),
            "DRL_Ku": pd.Series(df_drl["Ku"]),
            "Base_QC": pd.Series(df_base["QC"]),
            "DRL_QC": pd.Series(df_drl["QC"]),
        }
    )

    # Save to CSV
    save_dir = os.path.join(project_root, "results", "trajectory_data", "drl_flc")
    os.makedirs(save_dir, exist_ok=True)
    file_name = "stress_true.csv" if stress_test else "stress_false.csv"
    save_path = os.path.join(save_dir, file_name)

    df_merged.to_csv(save_path, index=False)
    print(f"    -> File exported: {save_path}")


def main():
    print("=" * 65)
    print(" GENERATING TRAJECTORY DATA FOR DRL-FLC ")
    print("=" * 65)
    freeze_data(stress_test=False)
    freeze_data(stress_test=True)
    print("=" * 65)


if __name__ == "__main__":
    main()
