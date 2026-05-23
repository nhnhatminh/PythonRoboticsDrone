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
from envs.drl_ekf_env import DroneEKFEnv

DATA_SAVE_DIR = os.path.join(DIR_CONFIG["results_trajectory"], "drl_ekf")
os.makedirs(DATA_SAVE_DIR, exist_ok=True)


def run_trajectory_episode(env, model=None, is_baseline=False):
    """Trích xuất dữ liệu quỹ đạo và đo lường mức độ bất định của EKF"""
    obs, _ = env.reset()
    done = False
    data = []

    # Action tĩnh cho Baseline EKF (alpha = 1.0 -> Giữ nguyên ma trận nhiễu Q_base, R_base)
    static_action = np.array([-0.81818, -0.81818, -0.81818, -0.81818], dtype=np.float32)

    while not done:
        if is_baseline:
            action = static_action
        else:
            action, _ = model.predict(obs, deterministic=True)

        obs, step_qc, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        unwrapped = env.unwrapped

        # Trích xuất hệ số tỉ lệ trung bình và độ bất định
        q_avg_scale = (unwrapped.q1_scale + unwrapped.q2_scale) / 2.0
        r_avg_scale = (unwrapped.r1_scale + unwrapped.r2_scale) / 2.0
        trace_P = np.trace(unwrapped.est_P)
        true_error = unwrapped.target_z - unwrapped.true_z

        data.append(
            {
                "Time(s)": unwrapped.steps * unwrapped.dt,
                "Target_Z(m)": unwrapped.target_z,
                "Z(m)": unwrapped.true_z,
                "Z_est(m)": unwrapped.est_X[0, 0],
                "Trace_P": trace_P,
                "Q_Scale": q_avg_scale,
                "R_Scale": r_avg_scale,
                "Error(m)": true_error,
                "QC": step_qc,
            }
        )

    return pd.DataFrame(data)


def execute_trajectory_assessment(model_path):
    print("[*] Running Trajectory and Uncertainty Tracking Assessment...")
    model = SAC.load(model_path)

    for stress in [False, True]:
        scenario_label = "true" if stress else "false"
        env = DroneEKFEnv(render_mode=None, stress_test=stress)

        df_base = run_trajectory_episode(env, is_baseline=True)
        df_drl = run_trajectory_episode(env, model=model, is_baseline=False)

        max_len = max(len(df_base), len(df_drl))
        master_time = np.arange(max_len) * env.unwrapped.dt

        df_merged = pd.DataFrame(
            {
                "Time(s)": master_time,
                "Target_Z(m)": env.unwrapped.target_z,
                "Base_Z(m)": pd.Series(df_base["Z(m)"]),
                "DRL_Z(m)": pd.Series(df_drl["Z(m)"]),
                "Base_Trace_P": pd.Series(df_base["Trace_P"]),
                "DRL_Trace_P": pd.Series(df_drl["Trace_P"]),
                "Base_Error(m)": pd.Series(df_base["Error(m)"]),
                "DRL_Error(m)": pd.Series(df_drl["Error(m)"]),
                "DRL_Q_Scale": pd.Series(df_drl["Q_Scale"]),
                "DRL_R_Scale": pd.Series(df_drl["R_Scale"]),
                "Base_QC": pd.Series(df_base["QC"]),
                "DRL_QC": pd.Series(df_drl["QC"]),
            }
        )

        save_path = os.path.join(DATA_SAVE_DIR, f"stress_{scenario_label}.csv")
        df_merged.to_csv(save_path, index=False)
        print(f"    -> Exported: {save_path}")


def execute_monte_carlo_robustness(model_path, num_seeds=100):
    print(f"[*] Running Monte Carlo Robustness Test ({num_seeds} Seeds)...")
    model = SAC.load(model_path)
    env = DroneEKFEnv(render_mode=None, stress_test=True)

    static_action = np.array([-0.81818, -0.81818, -0.81818, -0.81818], dtype=np.float32)
    results = []

    for idx in range(num_seeds):
        seed = int(2026 + idx)

        obs, _ = env.reset(seed=seed)
        done, base_errors = False, []
        while not done:
            obs, _, term, trunc, _ = env.step(static_action)
            # Obs[0] là sai số ước lượng. Ta cần trích xuất sai số Ground Truth để đánh giá khách quan
            true_error = env.unwrapped.target_z - env.unwrapped.true_z
            base_errors.append(true_error)
            done = term or trunc
        base_rmse = np.sqrt(np.mean(np.square(base_errors)))

        obs, _ = env.reset(seed=seed)
        done, drl_errors = False, []
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, _ = env.step(action)
            true_error = env.unwrapped.target_z - env.unwrapped.true_z
            drl_errors.append(true_error)
            done = term or trunc
        drl_rmse = np.sqrt(np.mean(np.square(drl_errors)))

        results.append(
            {"Seed": seed, "Base_RMSE": base_rmse, "DRL_Warm_RMSE": drl_rmse}
        )

    df_mc = pd.DataFrame(results)
    save_path = os.path.join(DATA_SAVE_DIR, "monte_carlo_results.csv")
    df_mc.to_csv(save_path, index=False)
    print(f"    -> Exported Statistical Data: {save_path}")


def execute_latency_profiling(model_path, samples=1000):
    print(f"[*] Profiling Inference Latency Over {samples} Samples...")
    env = DroneEKFEnv(render_mode=None, stress_test=False)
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
    print(" UNIFIED MULTI-TIER EVALUATION PIPELINE FOR DRL-EKF ")
    print("=" * 65)

    model_path = os.path.join(DIR_CONFIG["models"], "drl_ekf", "sac_optimized.zip")
    if not os.path.exists(model_path):
        print(f"[ERROR] Optimized SAC model weights missing at: {model_path}")
        return

    execute_trajectory_assessment(model_path)
    execute_monte_carlo_robustness(model_path, num_seeds=100)
    execute_latency_profiling(model_path, samples=1000)
    print("[OK] All assessment stages completed successfully.")


if __name__ == "__main__":
    main()
