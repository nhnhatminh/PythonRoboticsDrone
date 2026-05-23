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
from envs.meta_control_env import MetaControlEnv

DATA_SAVE_DIR = os.path.join(DIR_CONFIG["results_trajectory"], "meta_control")
os.makedirs(DATA_SAVE_DIR, exist_ok=True)


def run_trajectory_episode(env, model):
    """Thuc thi mo phong 1 episode va trich xuat toan bo trong so hoa tron mem"""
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
                "W_PID": unwrapped.w_pid,
                "W_FLC": unwrapped.w_flc,
                "W_LQR": unwrapped.w_lqr,
                "U_TOTAL": unwrapped.prev_u,
                "QC": step_qc,
            }
        )

    return pd.DataFrame(data)


def execute_trajectory_assessment(model_path):
    print("[*] Running Meta-Control Trajectory Tracking Assessment...")
    model = SAC.load(model_path)

    for stress in [False, True]:
        scenario_label = "true" if stress else "false"
        env = MetaControlEnv(render_mode=None, stress_test=stress)

        df_meta = run_trajectory_episode(env, model=model)

        save_path = os.path.join(DATA_SAVE_DIR, f"stress_{scenario_label}.csv")
        df_meta.to_csv(save_path, index=False)
        print(f"    -> Exported Highly Detailed Telemetry: {save_path}")


def execute_monte_carlo_robustness(model_path, num_seeds=100):
    print(
        f"[*] Running Monte Carlo Robustness Test ({num_seeds} Seeds) for Meta-Framework..."
    )
    model = SAC.load(model_path)
    env = MetaControlEnv(render_mode=None, stress_test=True)
    results = []

    for idx in range(num_seeds):
        seed = int(2026 + idx)
        obs, _ = env.reset(seed=seed)
        done, meta_errors = False, []

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, _ = env.step(action)
            meta_errors.append(env.unwrapped.error_z)
            done = term or trunc

        meta_rmse = np.sqrt(np.mean(np.square(meta_errors)))
        results.append({"Seed": seed, "Meta_RMSE": meta_rmse})

    df_mc = pd.DataFrame(results)
    save_path = os.path.join(DATA_SAVE_DIR, "monte_carlo_results.csv")
    df_mc.to_csv(save_path, index=False)
    print(f"    -> Exported Statistical Data: {save_path}")


def execute_latency_profiling(model_path, samples=1000):
    print(f"[*] Profiling Meta-Inference Latency Over {samples} Samples...")
    env = MetaControlEnv(render_mode=None, stress_test=False)
    model = SAC.load(model_path)

    obs, _ = env.reset()
    timings = []

    for _ in range(10):
        _ = model.predict(obs, deterministic=True)

    for _ in range(samples):
        start_time = time.perf_counter()
        _, _ = model.predict(obs, deterministic=True)
        end_time = time.perf_counter()
        timings.append((end_time - start_time) * 1000.0)

    df_latency = pd.DataFrame({"Inference_Time_ms": timings})
    save_path = os.path.join(DATA_SAVE_DIR, "inference_timings.csv")
    df_latency.to_csv(save_path, index=False)
    print(f"    -> Exported Hardware Telemetry: {save_path}")


def main():
    print("=" * 65)
    print(" UNIFIED MULTI-TIER EVALUATION PIPELINE FOR META-CONTROL ")
    print("=" * 65)

    model_path = os.path.join(DIR_CONFIG["models"], "meta_control", "sac_optimized.zip")
    if not os.path.exists(model_path):
        print(f"[ERROR] Optimized SAC model weights missing at: {model_path}")
        return

    execute_trajectory_assessment(model_path)
    execute_monte_carlo_robustness(model_path, num_seeds=100)
    execute_latency_profiling(model_path, samples=1000)
    print("[OK] All assessment stages completed successfully.")


if __name__ == "__main__":
    main()
