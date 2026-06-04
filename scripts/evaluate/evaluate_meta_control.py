import os
import sys
import time
import numpy as np
import pandas as pd
from stable_baselines3 import SAC

# Định cấu hình đường dẫn hệ thống quay về thư mục gốc dự án
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

from config import DIR_CONFIG
from envs.meta_control_env import MetaControlEnv

DATA_SAVE_DIR = os.path.join(DIR_CONFIG["results_trajectory"], "meta_control")
os.makedirs(DATA_SAVE_DIR, exist_ok=True)


def run_trajectory_episode(env, model=None, mode="meta"):
    # Khối trích xuất chuỗi dữ liệu thời gian viễn trắc cho kịch bản đơn chu kỳ đa chế độ
    obs, _ = env.reset()
    done = False
    data = []
    cumulative_qc = 0.0

    # Thiết lập các vector hành động ép cấu trúc Softmax nhả 100% tỷ trọng cố định
    pid_action = np.array([20.0, -20.0, -20.0], dtype=np.float32)
    flc_action = np.array([-20.0, 20.0, -20.0], dtype=np.float32)
    lqr_action = np.array([-20.0, -20.0, 20.0], dtype=np.float32)

    while not done:
        if mode == "meta":
            action, _ = model.predict(obs, deterministic=True)
        elif mode == "pid":
            action = pid_action
        elif mode == "flc":
            action = flc_action
        elif mode == "lqr":
            action = lqr_action

        obs, step_qc, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        cumulative_qc += step_qc

        unwrapped = env.unwrapped
        data.append(
            {
                "Time(s)": unwrapped.steps * unwrapped.dt,
                "Z(m)": unwrapped.current_z,
                "Error(m)": unwrapped.error_z,
                "W_PID": unwrapped.w_pid,
                "W_FLC": unwrapped.w_flc,
                "W_LQR": unwrapped.w_lqr,
                "QC": step_qc,
            }
        )

    return pd.DataFrame(data), cumulative_qc


def execute_trajectory_assessment(model_path):
    # Khối đánh giá quỹ đạo đáp ứng động học và tổ hợp trọng số điều phối đa chế độ
    model = SAC.load(model_path)

    for stress in [False, True]:
        scenario_label = "true" if stress else "false"
        env = MetaControlEnv(render_mode=None, stress_test=stress)

        df_pid, _ = run_trajectory_episode(env, mode="pid")
        df_flc, _ = run_trajectory_episode(env, mode="flc")
        df_lqr, _ = run_trajectory_episode(env, mode="lqr")
        df_meta, _ = run_trajectory_episode(env, model=model, mode="meta")

        max_len = max(len(df_pid), len(df_flc), len(df_lqr), len(df_meta))
        master_time = np.arange(max_len) * env.unwrapped.dt

        df_merged = pd.DataFrame(
            {
                "Time(s)": master_time,
                "Target_Z(m)": env.unwrapped.target_z,
                "PID_Z(m)": pd.Series(df_pid["Z(m)"]),
                "FLC_Z(m)": pd.Series(df_flc["Z(m)"]),
                "LQR_Z(m)": pd.Series(df_lqr["Z(m)"]),
                "Meta_Z(m)": pd.Series(df_meta["Z(m)"]),
                "PID_Error(m)": pd.Series(df_pid["Error(m)"]),
                "FLC_Error(m)": pd.Series(df_flc["Error(m)"]),
                "LQR_Error(m)": pd.Series(df_lqr["Error(m)"]),
                "Meta_Error(m)": pd.Series(df_meta["Error(m)"]),
                "Meta_W_PID": pd.Series(df_meta["W_PID"]),
                "Meta_W_FLC": pd.Series(df_meta["W_FLC"]),
                "Meta_W_LQR": pd.Series(df_meta["W_LQR"]),
                "PID_QC": pd.Series(df_pid["QC"]),
                "FLC_QC": pd.Series(df_flc["QC"]),
                "LQR_QC": pd.Series(df_lqr["QC"]),
                "Meta_QC": pd.Series(df_meta["QC"]),
            }
        )

        save_path = os.path.join(DATA_SAVE_DIR, f"stress_{scenario_label}.csv")
        df_merged.to_csv(save_path, index=False)
        print(f"    -> Exported Highly Detailed Telemetry: {save_path}")


def execute_monte_carlo_robustness(model_path, num_seeds=100):
    # Khối quét 100 seeds ngẫu nhiên kiểm định phân phối RMSE và điểm số QC toàn cục đối chứng
    model = SAC.load(model_path)
    env = MetaControlEnv(render_mode=None, stress_test=True)
    results = []

    pid_action = np.array([20.0, -20.0, -20.0], dtype=np.float32)
    flc_action = np.array([-20.0, 20.0, -20.0], dtype=np.float32)
    lqr_action = np.array([-20.0, -20.0, 20.0], dtype=np.float32)

    for idx in range(num_seeds):
        seed = int(2026 + idx)

        # 1. Khảo sát Static PID chuyên gia đơn lẻ
        obs, _ = env.reset(seed=seed)
        done, pid_errors, pid_qc = False, [], 0.0
        while not done:
            obs, r, term, trunc, _ = env.step(pid_action)
            pid_errors.append(env.unwrapped.error_z)
            pid_qc += r
            done = term or trunc
        pid_rmse = np.sqrt(np.mean(np.square(pid_errors)))

        # 2. Khảo sát Static FLC chuyên gia đơn lẻ
        obs, _ = env.reset(seed=seed)
        done, flc_errors, flc_qc = False, [], 0.0
        while not done:
            obs, r, term, trunc, _ = env.step(flc_action)
            flc_errors.append(env.unwrapped.error_z)
            flc_qc += r
            done = term or trunc
        flc_rmse = np.sqrt(np.mean(np.square(flc_errors)))

        # 3. Khảo sát Static LQR chuyên gia đơn lẻ
        obs, _ = env.reset(seed=seed)
        done, lqr_errors, lqr_qc = False, [], 0.0
        while not done:
            obs, r, term, trunc, _ = env.step(lqr_action)
            lqr_errors.append(env.unwrapped.error_z)
            lqr_qc += r
            done = term or trunc
        lqr_rmse = np.sqrt(np.mean(np.square(lqr_errors)))

        # 4. Khảo sát DRL Meta-Control khung điều phối đề xuất
        obs, _ = env.reset(seed=seed)
        done, meta_errors, meta_qc = False, [], 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, _ = env.step(action)
            meta_errors.append(env.unwrapped.error_z)
            meta_qc += r
            done = term or trunc
        meta_rmse = np.sqrt(np.mean(np.square(meta_errors)))

        results.append(
            {
                "Seed": seed,
                "PID_RMSE": pid_rmse,
                "FLC_RMSE": flc_rmse,
                "LQR_RMSE": lqr_rmse,
                "Meta_RMSE": meta_rmse,
                "PID_QC": pid_qc,
                "FLC_QC": flc_qc,
                "LQR_QC": lqr_qc,
                "Meta_QC": meta_qc,
            }
        )

    df_mc = pd.DataFrame(results)
    save_path = os.path.join(DATA_SAVE_DIR, "monte_carlo_results.csv")
    df_mc.to_csv(save_path, index=False)
    print(f"    -> Exported Statistical Analysis Data: {save_path}")


def execute_latency_profiling(model_path, samples=1000):
    # Khối đo đạc phân phối xung nhịp thời gian thực hệ thống nhúng của tầng giám sát tối cao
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
    print(" UNIFIED MULTI-TIER EVALUATION PIPELINE FOR DRL META-CONTROL ")
    print("=" * 65)

    model_path = os.path.join(DIR_CONFIG["models"], "meta_control", "sac_optimized.zip")
    if not os.path.exists(model_path):
        print(
            f"[ERROR] Optimized SAC model weights missing for DRL Meta-Control. Execution aborted."
        )
        return

    env_calm = MetaControlEnv(stress_test=False)
    env_storm = MetaControlEnv(stress_test=True)

    print("[1/4] Evaluating individual agent responses...")
    _, qc_nom_pid = run_trajectory_episode(env_calm, mode="pid")
    _, qc_nom_flc = run_trajectory_episode(env_calm, mode="flc")
    _, qc_nom_lqr = run_trajectory_episode(env_calm, mode="lqr")
    _, qc_nom_meta = run_trajectory_episode(
        env_calm, model=SAC.load(model_path), mode="meta"
    )

    _, qc_str_pid = run_trajectory_episode(env_storm, mode="pid")
    _, qc_str_flc = run_trajectory_episode(env_storm, mode="flc")
    _, qc_str_lqr = run_trajectory_episode(env_storm, mode="lqr")
    _, qc_str_meta = run_trajectory_episode(
        env_storm, model=SAC.load(model_path), mode="meta"
    )

    print("\n>>> SINGLE EPISODE CUMULATIVE QC SUMMARY FOR DRL META-CONTROL:")
    print(
        f"    Nominal Scenario -> Static PID: {qc_nom_pid:.2f} | Static FLC: {qc_nom_flc:.2f} | Static LQR: {qc_nom_lqr:.2f} | DRL Meta-Control: {qc_nom_meta:.2f}"
    )
    print(
        f"    Storm Scenario   -> Static PID: {qc_str_pid:.2f} | Static FLC: {qc_str_flc:.2f} | Static LQR: {qc_str_lqr:.2f} | DRL Meta-Control: {qc_str_meta:.2f}\n"
    )

    print("[2/4] Generating detailed trajectory files across climate settings...")
    execute_trajectory_assessment(model_path)

    print("[3/4] Running Monte Carlo verification (100 seeds)...")
    execute_monte_carlo_robustness(model_path, 100)

    print("[4/4] Profiling hardware inference latency for DRL Meta-Control...")
    execute_latency_profiling(model_path, 1000)

    print(
        f"[SUCCESS] Multi-tier evaluation for DRL Meta-Control completed. Storage: {DATA_SAVE_DIR}"
    )


if __name__ == "__main__":
    main()
