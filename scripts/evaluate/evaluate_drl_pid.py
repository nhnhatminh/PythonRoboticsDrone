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

# Cấu trúc thư mục dữ liệu đầu ra biệt lập cho Task 1
SAVE_DIR = os.path.join(DIR_CONFIG["results_trajectory"], "drl_pid")
os.makedirs(SAVE_DIR, exist_ok=True)


def get_baseline_action():
    # Ánh xạ tĩnh Kp=5.65, Ki=0.074, Kd=2.95 về không gian hành động [-1, 1]
    return np.array(
        [(5.65 / 5.0) - 1.0, (0.074 / 0.05) - 1.0, (2.95 / 2.5) - 1.0], dtype=np.float32
    )


def evaluate_trajectory(env, model, filename):
    # Trích xuất dữ liệu quỹ đạo bay cho 1 episode hoàn chỉnh
    obs, _ = env.reset()
    done = False
    data = []

    while not done:
        if model is None:
            action = get_baseline_action()
        else:
            action, _ = model.predict(obs, deterministic=True)

        # Giải mã các hệ số để lưu trữ log
        kp = (action[0] + 1.0) * 5.0
        ki = (action[1] + 1.0) * 0.05
        kd = (action[2] + 1.0) * 2.5

        obs, step_qc, terminated, truncated, _ = env.step(action)
        unwrapped = env.unwrapped

        data.append(
            {
                "Time(s)": unwrapped.steps * unwrapped.dt,
                "Target_Z(m)": unwrapped.target_z,
                "Z(m)": unwrapped.current_z,
                "Error(m)": unwrapped.error_z,
                "Kp": kp,
                "Ki": ki,
                "Kd": kd,
                "QC": step_qc,
            }
        )
        done = terminated or truncated

    df = pd.DataFrame(data)
    df.to_csv(os.path.join(SAVE_DIR, filename), index=False)


def evaluate_monte_carlo(env, model, n_episodes=100):
    # Quét 100 random seeds để lấy phương sai RMSE (Kiểm định độ bền vững)
    mc_data = []
    for seed in range(n_episodes):
        # Chạy kiểm định cho Baseline PID
        obs, _ = env.reset(seed=seed, options={"stress_test": True})
        done = False
        base_errors = []
        while not done:
            obs, _, term, trunc, _ = env.step(get_baseline_action())
            base_errors.append(env.unwrapped.error_z)
            done = term or trunc
        base_rmse = np.sqrt(np.mean(np.square(base_errors)))

        # Chạy kiểm định cho DRL-PID trên cùng một hạt giống nhiễu (seed)
        obs, _ = env.reset(seed=seed, options={"stress_test": True})
        done = False
        drl_errors = []
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, _ = env.step(action)
            drl_errors.append(env.unwrapped.error_z)
            done = term or trunc
        drl_rmse = np.sqrt(np.mean(np.square(drl_errors)))

        mc_data.append({"Seed": seed, "Base_RMSE": base_rmse, "DRL_RMSE": drl_rmse})

    df_mc = pd.DataFrame(mc_data)
    df_mc.to_csv(os.path.join(SAVE_DIR, "monte_carlo_results.csv"), index=False)


def evaluate_inference_time(env, model, n_samples=1000):
    # Sử dụng xung nhịp phần cứng (perf_counter_ns) để đo độ trễ suy luận mạng nơ-ron
    obs, _ = env.reset()
    timings = []
    for _ in range(n_samples):
        start = time.perf_counter_ns()
        model.predict(obs, deterministic=True)
        end = time.perf_counter_ns()
        timings.append((end - start) / 1e6)  # Quy đổi sang milli-giây

    df_time = pd.DataFrame({"Inference_Time_ms": timings})
    df_time.to_csv(os.path.join(SAVE_DIR, "inference_timings.csv"), index=False)


def main():
    print("=" * 65)
    print(" INITIALIZING MULTI-TIER EVALUATION SUITE ")
    print("=" * 65)

    # Khởi tạo 2 trạng thái môi trường song song
    env_calm = DronePIDEnv(stress_test=False)
    env_storm = DronePIDEnv(stress_test=True)

    model_path = os.path.join(DIR_CONFIG["models"], "drl_pid", "ppo_optimized.zip")
    if not os.path.exists(model_path):
        print(f"[ERROR] Model not found: {model_path}. Please run training first.")
        return

    model = PPO.load(model_path, env=env_calm)

    print("[1/4] Generating nominal flight trajectories...")
    evaluate_trajectory(env_calm, None, "nominal_base.csv")
    evaluate_trajectory(env_calm, model, "nominal_drl.csv")

    print("[2/4] Generating stress flight trajectories...")
    evaluate_trajectory(env_storm, None, "stress_base.csv")
    evaluate_trajectory(env_storm, model, "stress_drl.csv")

    print("[3/4] Running Monte Carlo simulations (100 episodes)...")
    evaluate_monte_carlo(env_storm, model, 100)

    print("[4/4] Profiling inference latency (1000 samples)...")
    evaluate_inference_time(env_calm, model, 1000)

    print(f"[OK] Evaluation complete. Datasets isolated in: {SAVE_DIR}")


if __name__ == "__main__":
    main()
