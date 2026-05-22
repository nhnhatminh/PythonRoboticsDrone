import os
import sys
import time
import numpy as np
import pandas as pd
from stable_baselines3 import SAC

# Định tuyến hệ thống về thư mục gốc
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

from config import DIR_CONFIG
from envs.drl_flc_env import DroneFLCEnv

# Cấu hình thư mục lưu trữ dữ liệu thực nghiệm theo quy hoạch
DATA_SAVE_DIR = os.path.join(DIR_CONFIG["results_trajectory"], "drl_flc")
os.makedirs(DATA_SAVE_DIR, exist_ok=True)


def physical_to_action(ke_phys, kde_phys, ku_phys):
    """Ánh xạ ngược tham số mờ do chuyên gia thiết lập về không gian hành động [-1, 1]"""
    a_0 = 2.0 * (ke_phys - 0.01) / (1.0 - 0.01) - 1.0
    a_1 = 2.0 * (kde_phys - 0.01) / (1.0 - 0.01) - 1.0
    a_2 = 2.0 * (ku_phys - 0.1) / (10.0 - 0.1) - 1.0
    return np.array([a_0, a_1, a_2], dtype=np.float32)


def run_trajectory_episode(env, model=None, is_baseline=False):
    """Thực thi một Episode để trích xuất chuỗi thời gian viễn trắc quỹ đạo"""
    obs, _ = env.reset()
    done = False
    data = []

    # Cấu hình bộ tham số FLC tĩnh (Baseline đối chứng)
    static_ke, static_kde, static_ku = 0.1, 0.2, 5.0
    baseline_action = physical_to_action(static_ke, static_kde, static_ku)

    while not done:
        if is_baseline:
            action = baseline_action
        else:
            action, _ = model.predict(obs, deterministic=True)

        # Giải mã các hệ số mở rộng (Scaling Factors) từ Action của SAC
        ke = np.interp(action[0], [-1, 1], [0.01, 1.0])
        kde = np.interp(action[1], [-1, 1], [0.01, 1.0])
        ku = np.interp(action[2], [-1, 1], [0.1, 10.0])

        obs, step_qc, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        unwrapped = env.unwrapped

        data.append(
            {
                "Time(s)": unwrapped.steps * unwrapped.dt,
                "Target_Z(m)": unwrapped.target_z,
                "Z(m)": unwrapped.current_z,
                "Ke": ke,
                "Kde": kde,
                "Ku": ku,
                "Error(m)": unwrapped.error_z,
                "QC": step_qc,
            }
        )

    return pd.DataFrame(data)


def execute_trajectory_assessment(model_path):
    """Tầng 1 & 2: Trích xuất và đóng băng dữ liệu hành trình phi tuyến"""
    print("[*] Running Trajectory Tracking Assessment...")
    model = SAC.load(model_path)

    for stress in [False, True]:
        scenario_label = "true" if stress else "false"
        env = DroneFLCEnv(render_mode=None, stress_test=stress)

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
                "Base_Error(m)": pd.Series(df_base["Error(m)"]),
                "DRL_Error(m)": pd.Series(df_drl["Error(m)"]),
                "DRL_Ke": pd.Series(df_drl["Ke"]),
                "DRL_Kde": pd.Series(df_drl["Kde"]),
                "DRL_Ku": pd.Series(df_drl["Ku"]),
                "Base_QC": pd.Series(df_base["QC"]),
                "DRL_QC": pd.Series(df_drl["QC"]),
            }
        )

        save_path = os.path.join(DATA_SAVE_DIR, f"stress_{scenario_label}.csv")
        df_merged.to_csv(save_path, index=False)
        print(f"    -> Exported: {save_path}")


def execute_monte_carlo_robustness(model_path, num_seeds=100):
    """Tầng 3: Phép thử bền vững Monte Carlo qua 100 hạt giống ngẫu nhiên"""
    print(f"[*] Running Monte Carlo Robustness Test ({num_seeds} Seeds)...")
    model = SAC.load(model_path)
    env = DroneFLCEnv(render_mode=None, stress_test=True)

    static_ke, static_kde, static_ku = 0.1, 0.2, 5.0
    baseline_action = physical_to_action(static_ke, static_kde, static_ku)
    results = []

    for idx in range(num_seeds):
        # Thiết lập seed đồng bộ cho cả 2 cấu trúc điều khiển
        seed = int(2026 + idx)

        # Đo lường sai số hệ FLC tĩnh
        obs, _ = env.reset(seed=seed)
        done, base_errors = False, []
        while not done:
            obs, _, term, trunc, _ = env.step(baseline_action)
            base_errors.append(obs[0])
            done = term or trunc
        base_rmse = np.sqrt(np.mean(np.square(base_errors)))

        # Đo lường sai số hệ DRL-FLC thích nghi
        obs, _ = env.reset(seed=seed)
        done, drl_errors = False, []
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, _ = env.step(action)
            drl_errors.append(obs[0])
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
    """Tầng 4: Phân tích tần suất xung nhịp thời gian thực của thuật toán SAC"""
    print(f"[*] Profiling Inference Latency Over {samples} Samples...")
    env = DroneFLCEnv(render_mode=None, stress_test=False)
    model = SAC.load(model_path)

    obs, _ = env.reset()
    timings = []

    # Khởi động nguội phần cứng (Warm-up phase)
    for _ in range(10):
        _ = model.predict(obs, deterministic=True)

    for _ in range(samples):
        start_time = time.perf_counter()
        _, _ = model.predict(obs, deterministic=True)
        end_time = time.perf_counter()

        # Quy đổi ra đơn vị mili-giây (ms)
        timings.append((end_time - start_time) * 1000.0)

    df_latency = pd.DataFrame({"Inference_Time_ms": timings})
    save_path = os.path.join(DATA_SAVE_DIR, "inference_timings.csv")
    df_latency.to_csv(save_path, index=False)
    print(f"    -> Exported Hardware Telemetry: {save_path}")


def main():
    print("=" * 65)
    print(" UNIFIED MULTI-TIER EVALUATION PIPELINE FOR DRL-FLC ")
    print("=" * 65)

    model_path = os.path.join(DIR_CONFIG["models"], "drl_flc", "sac_optimized.zip")
    if not os.path.exists(model_path):
        print(f"[ERROR] Optimized SAC model weights missing at: {model_path}")
        return

    execute_trajectory_assessment(model_path)
    execute_monte_carlo_robustness(model_path, num_seeds=100)
    execute_latency_profiling(model_path, samples=1000)
    print("[OK] All assessment stages completed successfully.")


if __name__ == "__main__":
    main()
