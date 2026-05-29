import os
import sys
import time
import numpy as np
import pandas as pd
from stable_baselines3 import PPO

# Kết nối đường dẫn gốc dự án
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

from config import DIR_CONFIG
from envs.drl_pid_env import DronePIDEnv

# Thư mục lưu trữ dữ liệu viễn trắc độc lập
SAVE_DIR = os.path.join(DIR_CONFIG["results_trajectory"], "drl_pid")
os.makedirs(SAVE_DIR, exist_ok=True)


def get_baseline_action():
    # Ánh xạ tĩnh bộ tham số PID của chuyên gia về dải [-1, 1]
    return np.array(
        [(5.65 / 5.0) - 1.0, (0.074 / 0.05) - 1.0, (2.95 / 2.5) - 1.0], dtype=np.float32
    )


def evaluate_trajectory(env, model, filename, is_ablation=False):
    # Trích xuất chuỗi thời gian viễn trắc cho kịch bản đơn chu kỳ
    if is_ablation:
        env.unwrapped.w_2 = 0.0
        env.unwrapped.w_du = 0.0

    obs, _ = env.reset()
    done = False
    data = []
    cumulative_qc = 0.0

    while not done:
        if model is None:
            action = get_baseline_action()
        else:
            action, _ = model.predict(obs, deterministic=True)

        kp = (action[0] + 1.0) * 5.0
        ki = (action[1] + 1.0) * 0.05
        kd = (action[2] + 1.0) * 2.5

        obs, step_qc, terminated, truncated, _ = env.step(action)
        unwrapped = env.unwrapped
        cumulative_qc += step_qc

        data.append(
            {
                "Time(s)": unwrapped.steps * unwrapped.dt,
                "Target_Z(m)": unwrapped.target_z,
                "Z(m)": unwrapped.current_z,
                "Error(m)": unwrapped.error_z,
                "Kp": kp,
                "Ki": ki,
                "Kd": kd,
                "Thrust(N)": unwrapped.actual_thrust,
                "QC": step_qc,
            }
        )
        done = terminated or truncated

    if is_ablation:
        env.unwrapped.w_2 = 0.002
        env.unwrapped.w_du = 0.01

    df = pd.DataFrame(data)
    df.to_csv(os.path.join(SAVE_DIR, filename), index=False)
    return cumulative_qc


def evaluate_monte_carlo(env, model, ablated_model, n_episodes=100):
    # Quét 100 seeds ngẫu nhiên kiểm định độ bền vững RMSE và điểm số QC
    mc_data = []
    for seed in range(n_episodes):
        # 1. Baseline PID tĩnh
        obs, _ = env.reset(seed=seed)
        done = False
        base_errors = []
        base_qc_sum = 0.0
        while not done:
            obs, reward, term, trunc, _ = env.step(get_baseline_action())
            base_errors.append(env.unwrapped.error_z)
            base_qc_sum += reward
            done = term or trunc
        base_rmse = np.sqrt(np.mean(np.square(base_errors)))

        # 2. Full DRL-PID toàn vẹn
        obs, _ = env.reset(seed=seed)
        done = False
        drl_errors = []
        drl_qc_sum = 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, term, trunc, _ = env.step(action)
            drl_errors.append(env.unwrapped.error_z)
            drl_qc_sum += reward
            done = term or trunc
        drl_rmse = np.sqrt(np.mean(np.square(drl_errors)))

        # 3. Ablated DRL-PID cắt bỏ Regularization
        env.unwrapped.w_2 = 0.0
        env.unwrapped.w_du = 0.0
        obs, _ = env.reset(seed=seed)
        done = False
        ablated_errors = []
        ablated_qc_sum = 0.0
        while not done:
            action, _ = ablated_model.predict(obs, deterministic=True)
            obs, reward, term, trunc, _ = env.step(action)
            ablated_errors.append(env.unwrapped.error_z)
            ablated_qc_sum += reward
            done = term or trunc
        ablated_rmse = np.sqrt(np.mean(np.square(ablated_errors)))

        # Khôi phục trạng thái phạt mặc định
        env.unwrapped.w_2 = 0.002
        env.unwrapped.w_du = 0.01

        mc_data.append(
            {
                "Seed": seed,
                "Base_RMSE": base_rmse,
                "DRL_RMSE": drl_rmse,
                "Ablated_RMSE": ablated_rmse,
                "Base_QC": base_qc_sum,
                "DRL_QC": drl_qc_sum,
                "Ablated_QC": ablated_qc_sum,
            }
        )

    df_mc = pd.DataFrame(mc_data)
    df_mc.to_csv(os.path.join(SAVE_DIR, "monte_carlo_results.csv"), index=False)


def evaluate_inference_time(env, model, n_samples=1000):
    # Đo đạc phân phối độ trễ suy luận mạng nơ-ron
    obs, _ = env.reset()
    timings = []
    for _ in range(n_samples):
        start = time.perf_counter_ns()
        model.predict(obs, deterministic=True)
        end = time.perf_counter_ns()
        timings.append((end - start) / 1e6)

    df_time = pd.DataFrame({"Inference_Time_ms": timings})
    df_time.to_csv(os.path.join(SAVE_DIR, "inference_timings.csv"), index=False)


def main():
    print("=" * 65)
    print(" INITIALIZING MULTI-TIER EVALUATION SUITE ")
    print("=" * 65)

    env_calm = DronePIDEnv(stress_test=False)
    env_storm = DronePIDEnv(stress_test=True)

    model_path = os.path.join(DIR_CONFIG["models"], "drl_pid", "ppo_optimized.zip")
    ablated_path = os.path.join(
        DIR_CONFIG["models"], "drl_pid_ablation", "ppo_ablated.zip"
    )

    if not os.path.exists(model_path) or not os.path.exists(ablated_path):
        print("[ERROR] Missing models. Please train full and ablated agents first.")
        return

    model = PPO.load(model_path, env=env_calm)
    ablated_model = PPO.load(ablated_path, env=env_calm)

    print("[1/4] Generating nominal flight trajectories...")
    qc_nom_base = evaluate_trajectory(env_calm, None, "nominal_base.csv")
    qc_nom_drl = evaluate_trajectory(env_calm, model, "nominal_drl.csv")
    qc_nom_abl = evaluate_trajectory(
        env_calm, ablated_model, "nominal_ablation.csv", is_ablation=True
    )

    print("[2/4] Generating stress flight trajectories...")
    qc_str_base = evaluate_trajectory(env_storm, None, "stress_base.csv")
    qc_str_drl = evaluate_trajectory(env_storm, model, "stress_drl.csv")
    qc_str_abl = evaluate_trajectory(
        env_storm, ablated_model, "stress_ablation.csv", is_ablation=True
    )

    print("\n>>> SINGLE EPISODE CUMULATIVE QC SUMMARY:")
    print(
        f"    Nominal Scenario -> Baseline PID: {qc_nom_base:.2f} | Full DRL: {qc_nom_drl:.2f} | Ablated: {qc_nom_abl:.2f}"
    )
    print(
        f"    Storm Scenario   -> Baseline PID: {qc_str_base:.2f} | Full DRL: {qc_str_drl:.2f} | Ablated: {qc_str_abl:.2f}\n"
    )

    print("[3/4] Running Monte Carlo simulations (100 episodes)...")
    evaluate_monte_carlo(env_storm, model, ablated_model, 100)

    print("[4/4] Profiling inference latency (1000 samples)...")
    evaluate_inference_time(env_calm, model, 1000)

    print(f"[OK] Evaluation complete. Datasets isolated in: {SAVE_DIR}")


if __name__ == "__main__":
    main()
