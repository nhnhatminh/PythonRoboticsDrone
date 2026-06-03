import os
import sys
import time
import numpy as np
import pandas as pd
from stable_baselines3 import SAC

# Định cấu hình hệ thống đường dẫn về thư mục gốc của dự án
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

from config import DIR_CONFIG
from envs.drl_ekf_env import DroneEKFEnv

DATA_SAVE_DIR = os.path.join(DIR_CONFIG["results_trajectory"], "drl_ekf")
os.makedirs(DATA_SAVE_DIR, exist_ok=True)


def run_trajectory_episode(env, model=None, is_baseline=False):
    # Khối trích xuất chuỗi dữ liệu thời gian viễn trắc cho kịch bản đơn chu kỳ
    obs, _ = env.reset()
    done = False
    data = []
    static_action = np.array([-0.81818, -0.81818, -0.81818, -0.81818], dtype=np.float32)
    cumulative_qc = 0.0

    while not done:
        if is_baseline:
            action = static_action
        else:
            action, _ = model.predict(obs, deterministic=True)

        obs, step_qc, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        cumulative_qc += step_qc

        unwrapped = env.unwrapped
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

    return pd.DataFrame(data), cumulative_qc


def execute_trajectory_assessment(model_path):
    # Khối đánh giá quỹ đạo đáp ứng động học và độ bất định ước lượng trạng thái
    model = SAC.load(model_path)

    for stress in [False, True]:
        scenario_label = "true" if stress else "false"
        env = DroneEKFEnv(render_mode=None, stress_test=stress)

        df_base, qc_base = run_trajectory_episode(env, is_baseline=True)
        df_drl, qc_drl = run_trajectory_episode(env, model=model, is_baseline=False)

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
        print(f"    -> Exported Telemetry Dataset: {save_path}")


def execute_monte_carlo_robustness(model_path, num_seeds=100):
    # Khối quét 100 seeds ngẫu nhiên kiểm định phân phối RMSE và điểm số QC toàn cục
    model = SAC.load(model_path)
    env = DroneEKFEnv(render_mode=None, stress_test=True)

    static_action = np.array([-0.81818, -0.81818, -0.81818, -0.81818], dtype=np.float32)
    results = []

    for idx in range(num_seeds):
        seed = int(2026 + idx)

        obs, _ = env.reset(seed=seed)
        done, base_errors, base_qc = False, [], 0.0
        while not done:
            obs, r, term, trunc, _ = env.step(static_action)
            true_error = env.unwrapped.target_z - env.unwrapped.true_z
            base_errors.append(true_error)
            base_qc += r
            done = term or trunc
        base_rmse = np.sqrt(np.mean(np.square(base_errors)))

        obs, _ = env.reset(seed=seed)
        done, drl_errors, drl_qc = False, [], 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, _ = env.step(action)
            true_error = env.unwrapped.target_z - env.unwrapped.true_z
            drl_errors.append(true_error)
            drl_qc += r
            done = term or trunc
        drl_rmse = np.sqrt(np.mean(np.square(drl_errors)))

        results.append(
            {
                "Seed": seed,
                "Base_RMSE": base_rmse,
                "DRL_Warm_RMSE": drl_rmse,
                "Base_QC": base_qc,
                "DRL_Warm_QC": drl_qc,
            }
        )

    df_mc = pd.DataFrame(results)
    save_path = os.path.join(DATA_SAVE_DIR, "monte_carlo_results.csv")
    df_mc.to_csv(save_path, index=False)
    print(f"    -> Exported Statistical Analysis Data: {save_path}")


def execute_latency_profiling(model_path, samples=1000):
    # Khối đo đạc phân phối xung nhịp thời gian thực hệ thống nhúng của mạng nơ-ron SAC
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
    print(f"    -> Exported Hardware Telemetry Profile: {save_path}")


def main():
    print("=" * 70)
    print(" UNIFIED MULTI-TIER EVALUATION PIPELINE FOR DRL EKF ")
    print("=" * 70)

    model_path = os.path.join(DIR_CONFIG["models"], "drl_ekf", "sac_optimized.zip")
    if not os.path.exists(model_path):
        print(
            f"[ERROR] Optimized SAC model weights missing for DRL EKF. Execution aborted."
        )
        return

    env_calm = DroneEKFEnv(stress_test=False)
    env_storm = DroneEKFEnv(stress_test=True)

    print("[1/4] Evaluating flight trajectories for DRL EKF...")
    qc_nom_base = run_trajectory_episode(env_calm, is_baseline=True)[1]
    qc_nom_drl = run_trajectory_episode(env_calm, model=SAC.load(model_path))[1]

    qc_str_base = run_trajectory_episode(env_storm, is_baseline=True)[1]
    qc_str_drl = run_trajectory_episode(env_storm, model=SAC.load(model_path))[1]

    print("\n>>> SINGLE EPISODE CUMULATIVE QC SUMMARY FOR DRL EKF:")
    print(
        f"    Nominal Scenario -> Static EKF: {qc_nom_base:.2f} | Full DRL EKF: {qc_nom_drl:.2f}"
    )
    print(
        f"    Storm Scenario   -> Static EKF: {qc_str_base:.2f} | Full DRL EKF: {qc_str_drl:.2f}\n"
    )

    print("[2/4] Generating trajectory files across climate settings...")
    execute_trajectory_assessment(model_path)

    print("[3/4] Running Monte Carlo verification (100 seeds)...")
    execute_monte_carlo_robustness(model_path, num_seeds=100)

    print("[4/4] Profiling hardware inference latency for DRL EKF...")
    execute_latency_profiling(model_path, 1000)

    print(
        f"[SUCCESS] Multi-tier evaluation for DRL EKF completed. Storage: {DATA_SAVE_DIR}"
    )


if __name__ == "__main__":
    main()
