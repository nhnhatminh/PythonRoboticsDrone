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
from envs.drl_lqr_env import DroneLQREnv

DATA_SAVE_DIR = os.path.join(DIR_CONFIG["results_trajectory"], "drl_lqr")
os.makedirs(DATA_SAVE_DIR, exist_ok=True)


def run_trajectory_episode(env, model=None, is_baseline=False):
    # Khối trích xuất chuỗi dữ liệu thời gian viễn trắc cho kịch bản đơn chu kỳ
    obs, _ = env.reset()
    done = False
    data = []
    # Giá trị -0.81818 ánh xạ chính xác qua hàm nội suy về tỉ lệ hệ số 1.0 chuẩn hóa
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
        q_avg_scale = (unwrapped.q1_scale + unwrapped.q2_scale + unwrapped.q3_scale) / 3.0
        r_scale = unwrapped.r_scale

        data.append(
            {
                "Time(s)": unwrapped.steps * unwrapped.dt,
                "Target_Z(m)": unwrapped.target_z,
                "Z(m)": unwrapped.current_z,
                "Q_Scale": q_avg_scale,
                "R_Scale": r_scale,
                "Error(m)": unwrapped.error_z,
                "QC": step_qc,
            }
        )

    return pd.DataFrame(data), cumulative_qc


def execute_trajectory_assessment(env, model, scenario_suffix):
    # Khối đánh giá và xuất bản dữ liệu quỹ đạo đáp ứng động học đơn hành trình
    df_base, qc_base = run_trajectory_episode(env, is_baseline=True)
    df_drl, qc_drl = run_trajectory_episode(env, model=model, is_baseline=False)

    df_base.to_csv(os.path.join(DATA_SAVE_DIR, f"{scenario_suffix}_base.csv"), index=False)
    df_drl.to_csv(os.path.join(DATA_SAVE_DIR, f"{scenario_suffix}_drl.csv"), index=False)

    return qc_base, qc_drl


def execute_monte_carlo_robustness(model_path, num_seeds=100):
    # Khối chạy thực nghiệm Monte Carlo qua 100 hạt giống kiểm định độ ổn định thống kê sòng phẳng
    model = SAC.load(model_path)
    env = DroneLQREnv(render_mode=None, stress_test=True)

    static_action = np.array([-0.81818, -0.81818, -0.81818, -0.81818], dtype=np.float32)
    results = []

    for idx in range(num_seeds):
        seed = int(2026 + idx)

        obs, _ = env.reset(seed=seed)
        done, base_errors, base_qc = False, [], 0.0
        while not done:
            obs, r, term, trunc, _ = env.step(static_action)
            base_errors.append(env.unwrapped.error_z)
            base_qc += r
            done = term or trunc
        base_rmse = np.sqrt(np.mean(np.square(base_errors)))

        obs, _ = env.reset(seed=seed)
        done, drl_errors, drl_qc = False, [], 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, _ = env.step(action)
            drl_errors.append(env.unwrapped.error_z)
            drl_qc += r
            done = term or trunc
        drl_rmse = np.sqrt(np.mean(np.square(drl_errors)))

        results.append(
            {
                "Seed": seed,
                "Base_RMSE": base_rmse,
                "DRL_RMSE": drl_rmse,
                "Base_QC": base_qc,
                "DRL_QC": drl_qc,
            }
        )

    df_mc = pd.DataFrame(results)
    save_path = os.path.join(DATA_SAVE_DIR, "monte_carlo_results.csv")
    df_mc.to_csv(save_path, index=False)


def execute_latency_profiling(model_path, samples=1000):
    # Khối đo đạc phân phối xung nhịp thời gian thực hệ thống nhúng của mạng SAC bằng nano giây
    env = DroneLQREnv(render_mode=None, stress_test=False)
    model = SAC.load(model_path)

    obs, _ = env.reset()
    timings = []

    for _ in range(samples):
        start_time = time.perf_counter_ns()
        _, _ = model.predict(obs, deterministic=True)
        end_time = time.perf_counter_ns()
        timings.append((end_time - start_time) / 1e6)

    df_latency = pd.DataFrame({"Inference_Time_ms": timings})
    save_path = os.path.join(DATA_SAVE_DIR, "inference_timings.csv")
    df_latency.to_csv(save_path, index=False)


def main():
    print("=" * 70)
    print(" UNIFIED MULTI-TIER EVALUATION PIPELINE FOR DRL LQR ")
    print("=" * 70)

    model_path = os.path.join(DIR_CONFIG["models"], "drl_lqr", "sac_optimized.zip")

    if not os.path.exists(model_path):
        print("[ERROR] Optimized target weights missing for DRL LQR. Execution aborted.")
        return

    model = SAC.load(model_path)

    env_calm = DroneLQREnv(stress_test=False)
    env_storm = DroneLQREnv(stress_test=True)

    print("[1/4] Evaluating flight trajectories for DRL LQR...")
    qc_nom_base, qc_nom_drl = execute_trajectory_assessment(env_calm, model, "nominal")
    qc_str_base, qc_str_drl = execute_trajectory_assessment(env_storm, model, "stress")

    print("\n>>> SINGLE EPISODE CUMULATIVE QC SUMMARY FOR DRL LQR:")
    print(f"    Nominal Scenario -> Static LQR: {qc_nom_base:.2f} | Full DRL LQR: {qc_nom_drl:.2f}")
    print(f"    Storm Scenario   -> Static LQR: {qc_str_base:.2f} | Full DRL LQR: {qc_str_drl:.2f}\n")

    print("[2/4] Running Monte Carlo verification (100 seeds)...")
    execute_monte_carlo_robustness(model_path, 100)

    print("[3/4] Profiling hardware inference latency for DRL LQR...")
    execute_latency_profiling(model_path, 1000)

    print(f"[SUCCESS] Multi-tier evaluation for DRL LQR completed. Storage: {DATA_SAVE_DIR}")


if __name__ == "__main__":
    main()