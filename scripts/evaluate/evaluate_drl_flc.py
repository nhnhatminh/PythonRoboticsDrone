import os
import sys
import time
import numpy as np
import pandas as pd
from stable_baselines3 import SAC

# Cấu hình đường dẫn hệ thống về thư mục gốc dự án
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

from config import DIR_CONFIG
from envs.drl_flc_env import DroneFLCEnv

DATA_SAVE_DIR = os.path.join(DIR_CONFIG["results_trajectory"], "drl_flc")
os.makedirs(DATA_SAVE_DIR, exist_ok=True)


def physical_to_action(ke_phys, kde_phys, ku_phys):
    # Ánh xạ bộ ba tham số vật lý của chuyên gia về dải hành động chuẩn hóa [-1, 1]
    a_0 = 2.0 * (ke_phys - 0.01) / (1.0 - 0.01) - 1.0
    a_1 = 2.0 * (kde_phys - 0.01) / (1.0 - 0.01) - 1.0
    a_2 = 2.0 * (ku_phys - 0.1) / (10.0 - 0.1) - 1.0
    return np.array([a_0, a_1, a_2], dtype=np.float32)


def run_trajectory_episode(env, model=None, is_baseline=False):
    # Khối trích xuất dữ liệu chuỗi thời gian viễn trắc cho kịch bản đơn chu kỳ
    obs, _ = env.reset()
    done, data = False, []
    baseline_action = physical_to_action(0.1, 0.2, 5.0)
    cumulative_qc = 0.0

    while not done:
        if is_baseline:
            action = baseline_action
        else:
            action, _ = model.predict(obs, deterministic=True)

        obs, step_qc, term, trunc, _ = env.step(action)
        unwrapped = env.unwrapped
        cumulative_qc += step_qc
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
    return pd.DataFrame(data), cumulative_qc


def execute_trajectory_assessment(env, model, ablated_model, scenario):
    # Khối đánh giá đáp ứng động học và xuất bản dữ liệu quỹ đạo đơn hành trình
    df_base, qc_base = run_trajectory_episode(env, is_baseline=True)
    df_drl, qc_drl = run_trajectory_episode(env, model=model)
    df_abl, qc_abl = run_trajectory_episode(env, model=ablated_model)

    df_base.to_csv(os.path.join(DATA_SAVE_DIR, f"baseline_{scenario}.csv"), index=False)
    df_drl.to_csv(os.path.join(DATA_SAVE_DIR, f"stress_{scenario}.csv"), index=False)
    df_abl.to_csv(os.path.join(DATA_SAVE_DIR, f"ablation_{scenario}.csv"), index=False)

    return qc_base, qc_drl, qc_abl


def execute_monte_carlo_robustness(model_path, ablated_path, num_seeds=100):
    # Khối quét 100 seeds ngẫu nhiên kiểm định phân phối RMSE và điểm số QC
    model = SAC.load(model_path)
    ablated_model = SAC.load(ablated_path)
    env = DroneFLCEnv(stress_test=True)
    baseline_action = physical_to_action(0.1, 0.2, 5.0)
    results = []

    for idx in range(num_seeds):
        seed = int(2026 + idx)

        obs, _ = env.reset(seed=seed)
        done, base_err, base_qc = False, [], 0.0
        while not done:
            obs, r, term, trunc, _ = env.step(baseline_action)
            base_err.append(env.unwrapped.error_z)
            base_qc += r
            done = term or trunc

        obs, _ = env.reset(seed=seed)
        done, drl_err, drl_qc = False, [], 0.0
        while not done:
            obs, r, term, trunc, _ = env.step(model.predict(obs, deterministic=True)[0])
            drl_err.append(env.unwrapped.error_z)
            drl_qc += r
            done = term or trunc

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
    # Khối đo đạc xung nhịp thời gian thực hệ thống nhúng của mạng nơ-ron SAC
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
    print("=" * 65)
    print(" INITIALIZING MULTI-TIER EVALUATION SUITE FOR DRL FLC ")
    print("=" * 65)

    model_path = os.path.join(DIR_CONFIG["models"], "drl_flc", "sac_optimized.zip")
    ablated_path = os.path.join(
        DIR_CONFIG["models"], "drl_flc_ablation", "sac_ablated.zip"
    )

    if not os.path.exists(model_path) or not os.path.exists(ablated_path):
        print(
            "[ERROR] Optimized or Ablated target weights missing. Pipeline terminated."
        )
        return

    model = SAC.load(model_path)
    ablated_model = SAC.load(ablated_path)

    env_calm = DroneFLCEnv(stress_test=False)
    env_storm = DroneFLCEnv(stress_test=True)

    print("[1/4] Evaluating nominal flight trajectories...")
    qc_nom_base, qc_nom_drl, qc_nom_abl = execute_trajectory_assessment(
        env_calm, model, ablated_model, "false"
    )

    print("[2/4] Evaluating stress flight trajectories...")
    qc_str_base, qc_str_drl, qc_str_abl = execute_trajectory_assessment(
        env_storm, model, ablated_model, "true"
    )

    print("\n>>> SINGLE EPISODE CUMULATIVE QC SUMMARY:")
    print(
        f"    Nominal -> Base FLC: {qc_nom_base:.2f} | Full DRL: {qc_nom_drl:.2f} | Ablated: {qc_nom_abl:.2f}"
    )
    print(
        f"    Storm   -> Base FLC: {qc_str_base:.2f} | Full DRL: {qc_str_drl:.2f} | Ablated: {qc_str_abl:.2f}\n"
    )

    print("[3/4] Running Monte Carlo verification (100 seeds)...")
    execute_monte_carlo_robustness(model_path, ablated_path, 100)

    print("[4/4] Profiling hardware inference latency...")
    execute_latency_profiling(model_path, 1000)

    print(
        f"[OK] DRL FLC evaluation complete. Clean data structured in: {DATA_SAVE_DIR}"
    )


if __name__ == "__main__":
    main()
