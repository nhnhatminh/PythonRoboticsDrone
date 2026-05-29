import os
import sys
import time
import numpy as np
import pandas as pd
from stable_baselines3 import SAC

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

from config import DIR_CONFIG
from envs.drl_flc_env import DroneFLCEnv

DATA_SAVE_DIR = os.path.join(DIR_CONFIG["results_trajectory"], "drl_flc")
os.makedirs(DATA_SAVE_DIR, exist_ok=True)


def physical_to_action(ke_phys, kde_phys, ku_phys):
    a_0 = 2.0 * (ke_phys - 0.01) / (1.0 - 0.01) - 1.0
    a_1 = 2.0 * (kde_phys - 0.01) / (1.0 - 0.01) - 1.0
    a_2 = 2.0 * (ku_phys - 0.1) / (10.0 - 0.1) - 1.0
    return np.array([a_0, a_1, a_2], dtype=np.float32)


def run_trajectory_episode(env, model=None, is_baseline=False):
    obs, _ = env.reset()
    done, data = False, []
    baseline_action = physical_to_action(0.1, 0.2, 5.0)

    while not done:
        action = (
            baseline_action
            if is_baseline
            else model.predict(obs, deterministic=True)[0]
        )
        obs, step_qc, term, trunc, _ = env.step(action)
        unwrapped = env.unwrapped
        done = term or trunc

        data.append(
            {
                "Time(s)": unwrapped.steps * unwrapped.dt,
                "Target_Z(m)": unwrapped.target_z,
                "Z(m)": unwrapped.current_z,
                "Ke": unwrapped.ke,
                "Kde": unwrapped.kde,
                "Ku": unwrapped.ku,
                "Thrust(N)": unwrapped.actual_thrust,
                "Error(m)": unwrapped.error_z,
                "QC": step_qc,
            }
        )
    return pd.DataFrame(data)


def execute_trajectory_assessment(model_path, ablated_path):
    print("[*] Running Trajectory Tracking Assessment...")
    model = SAC.load(model_path)
    ablated_model = SAC.load(ablated_path)

    for stress in [False, True]:
        scenario = "true" if stress else "false"
        env = DroneFLCEnv(stress_test=stress)

        df_base = run_trajectory_episode(env, is_baseline=True)
        df_drl = run_trajectory_episode(env, model=model)
        df_abl = run_trajectory_episode(env, model=ablated_model)

        # Xuất bản dữ liệu đồng bộ
        df_base.to_csv(
            os.path.join(DATA_SAVE_DIR, f"baseline_{scenario}.csv"), index=False
        )
        df_drl.to_csv(
            os.path.join(DATA_SAVE_DIR, f"stress_{scenario}.csv"), index=False
        )
        df_abl.to_csv(
            os.path.join(DATA_SAVE_DIR, f"ablation_{scenario}.csv"), index=False
        )


def execute_monte_carlo_robustness(model_path, ablated_path, num_seeds=100):
    print(f"[*] Running Monte Carlo Robustness Test ({num_seeds} Seeds)...")
    model = SAC.load(model_path)
    ablated_model = SAC.load(ablated_path)
    env = DroneFLCEnv(stress_test=True)
    baseline_action = physical_to_action(0.1, 0.2, 5.0)
    results = []

    for idx in range(num_seeds):
        seed = int(2026 + idx)

        # 1. Baseline FLC tĩnh
        obs, _ = env.reset(seed=seed)
        done, base_err, base_qc = False, [], 0.0
        while not done:
            obs, r, term, trunc, _ = env.step(baseline_action)
            base_err.append(env.unwrapped.error_z)
            base_qc += r
            done = term or trunc

        # 2. Full DRL-FLC toàn vẹn
        obs, _ = env.reset(seed=seed)
        done, drl_err, drl_qc = False, [], 0.0
        while not done:
            obs, r, term, trunc, _ = env.step(model.predict(obs, deterministic=True)[0])
            drl_err.append(env.unwrapped.error_z)
            drl_qc += r
            done = term or trunc

        # 3. Ablated Agent
        obs, _ = env.reset(seed=seed)
        done, abl_err, abl_qc = False, [], 0.0
        while not done:
            obs, r, term, trunc, _ = env.step(
                ablated_model.predict(obs, deterministic=True)[0]
            )
            abl_err.append(env.unwrapped.error_z)
            abl_qc += r
            done = term or trunc

        results.append(
            {
                "Seed": seed,
                "Base_RMSE": np.sqrt(np.mean(np.square(base_err))),
                "Base_QC": base_qc,
                "DRL_Warm_RMSE": np.sqrt(np.mean(np.square(drl_err))),
                "DRL_Warm_QC": drl_qc,
                "Ablated_RMSE": np.sqrt(np.mean(np.square(abl_err))),
                "Ablated_QC": abl_qc,
            }
        )
    pd.DataFrame(results).to_csv(
        os.path.join(DATA_SAVE_DIR, "monte_carlo_results.csv"), index=False
    )


def execute_latency_profiling(model_path, samples=1000):
    env = DroneFLCEnv(stress_test=False)
    model = SAC.load(model_path)
    obs, _ = env.reset()
    timings = []
    for _ in range(samples):
        start = time.perf_counter_ns()
        _ = model.predict(obs, deterministic=True)
        timings.append((time.perf_counter_ns() - start) / 1e6)
    pd.DataFrame({"Inference_Time_ms": timings}).to_csv(
        os.path.join(DATA_SAVE_DIR, "inference_timings.csv"), index=False
    )


def main():
    model_path = os.path.join(DIR_CONFIG["models"], "drl_flc", "sac_optimized.zip")
    ablated_path = os.path.join(
        DIR_CONFIG["models"], "drl_flc_ablation", "sac_ablated.zip"
    )
    if not os.path.exists(model_path) or not os.path.exists(ablated_path):
        return
    execute_trajectory_assessment(model_path, ablated_path)
    execute_monte_carlo_robustness(model_path, ablated_path, 100)
    execute_latency_profiling(model_path, 1000)
    print("[OK] Task 2 multi-tier assessment completed.")


if __name__ == "__main__":
    main()
