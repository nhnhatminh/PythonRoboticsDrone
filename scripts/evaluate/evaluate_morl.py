import os
import sys
import time
import numpy as np
import pandas as pd
from stable_baselines3 import SAC

# Định cấu hình liên kết hệ thống về thư mục gốc của dự án
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

from config import DIR_CONFIG
from envs.morl_control_env import MORLControlEnv

DATA_SAVE_DIR = os.path.join(DIR_CONFIG["results_trajectory"], "morl_control")
os.makedirs(DATA_SAVE_DIR, exist_ok=True)


def run_priority_episode(env, model=None, mode="meta", omega_preference=None):
    # Khối thực thi mô phỏng đơn chu kỳ trích xuất chuỗi thời gian đa chế độ ưu tiên và chuyên gia đối chứng
    obs, _ = env.reset(options={"omega": omega_preference})
    done = False
    data = []

    # Thiết lập hệ thống vector hành động đặc biệt cưỡng bức hàm Softmax nhả 100% tỷ trọng cố định cho chuyên gia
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

        obs, scalar_reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        unwrapped = env.unwrapped
        vec_r = info.get("vector_reward", np.zeros(3))

        data.append(
            {
                "Time(s)": unwrapped.steps * unwrapped.dt,
                "Target_Z(m)": unwrapped.target_z,
                "Z(m)": unwrapped.current_z,
                "Error(m)": unwrapped.error_z,
                "R_Precision": vec_r[0],
                "R_Energy": vec_r[1],
                "R_Smoothness": vec_r[2],
                "U_TOTAL": unwrapped.prev_u,
                "W_PID": unwrapped.w_pid,
                "W_FLC": unwrapped.w_flc,
                "W_LQR": unwrapped.w_lqr,
                "Scalar_Reward": scalar_reward,
            }
        )

    return pd.DataFrame(data)


def execute_preference_trajectories(model_path):
    # Khối khảo sát đáp ứng động học chuỗi thời gian cho 4 cấu hình kịch bản biên mục tiêu cốt lõi
    print("[*] Running Target Scenarios for Preference Trajectories...")
    model = SAC.load(model_path)
    env = MORLControlEnv(render_mode=None, stress_test=True)

    scenarios = {
        "test_priority_precision.csv": np.array([0.8, 0.1, 0.1], dtype=np.float32),
        "test_priority_energy.csv": np.array([0.1, 0.8, 0.1], dtype=np.float32),
        "test_priority_smoothness.csv": np.array([0.1, 0.1, 0.8], dtype=np.float32),
        "test_balanced.csv": np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float32),
    }

    for filename, omega in scenarios.items():
        df = run_priority_episode(env, model=model, mode="meta", omega_preference=omega)
        save_path = os.path.join(DATA_SAVE_DIR, filename)
        df.to_csv(save_path, index=False)
        print(f"    -> Exported Preference Scenario [{filename}] to CSV.")


def execute_pareto_front_sampling(model_path, num_samples=150):
    # Khối trích xuất tập mẫu dải rộng dải Dirichlet nhằm thiết lập tập điểm dựng mặt cong Pareto 3D
    print(f"[*] Sampling {num_samples} Points to Construct Pareto Front Curves...")
    model = SAC.load(model_path)
    env = MORLControlEnv(render_mode=None, stress_test=True)
    pareto_data = []

    for i in range(num_samples):
        raw_omega = np.random.exponential(scale=1.0, size=3)
        omega = (raw_omega / np.sum(raw_omega)).astype(np.float32)

        obs, _ = env.reset(options={"omega": omega})
        done = False

        ep_errors = []
        ep_u2 = []
        ep_du2 = []
        last_u = 0.0

        while not done:
            unwrapped = env.unwrapped
            if unwrapped.steps > 0:
                last_u = unwrapped.prev_u

            action, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, _ = env.step(action)
            done = term or trunc

            ep_errors.append(unwrapped.error_z)
            ep_u2.append(unwrapped.prev_u**2)

            if unwrapped.steps > 1:
                ep_du2.append((unwrapped.prev_u - last_u) ** 2)

        rmse = np.sqrt(np.mean(np.square(ep_errors)))
        mean_energy = np.mean(ep_u2)
        mean_chattering = np.mean(ep_du2) if len(ep_du2) > 0 else 0.0

        pareto_data.append(
            {
                "Omega_P": omega[0],
                "Omega_E": omega[1],
                "Omega_S": omega[2],
                "RMSE": rmse,
                "Energy_Metric": mean_energy,
                "Chattering_Metric": mean_chattering,
            }
        )

    df_pareto = pd.DataFrame(pareto_data)
    save_path = os.path.join(DATA_SAVE_DIR, "pareto_front_data.csv")
    df_pareto.to_csv(save_path, index=False)
    print(f"    -> Exported Corrected Pareto Front Dataset: {save_path}")


def execute_monte_carlo_robustness(model_path, num_seeds=100):
    # Khối quét toàn diện 100 hạt giống bão ngẫu nhiên cho cả 4 cấu hình thực thể chứng minh tính chi phối Pareto
    print(f"[*] Running Comprehensive Monte Carlo Robustness Test ({num_seeds} Seeds)...")
    model = SAC.load(model_path)
    env = MORLControlEnv(render_mode=None, stress_test=True)
    balanced_omega = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float32)
    
    modes = ["pid", "flc", "lqr", "meta"]
    results = []

    for idx in range(num_seeds):
        seed = int(2026 + idx)
        seed_record = {"Seed": seed}

        for mode in modes:
            obs, _ = env.reset(seed=seed, options={"omega": balanced_omega})
            done = False
            
            ep_errors = []
            ep_u2 = []
            ep_du2 = []
            last_u = 0.0

            pid_action = np.array([20.0, -20.0, -20.0], dtype=np.float32)
            flc_action = np.array([-20.0, 20.0, -20.0], dtype=np.float32)
            lqr_action = np.array([-20.0, -20.0, 20.0], dtype=np.float32)

            while not done:
                unwrapped = env.unwrapped
                if unwrapped.steps > 0:
                    last_u = unwrapped.prev_u

                if mode == "meta":
                    action, _ = model.predict(obs, deterministic=True)
                elif mode == "pid":
                    action = pid_action
                elif mode == "flc":
                    action = flc_action
                elif mode == "lqr":
                    action = lqr_action

                obs, _, term, trunc, _ = env.step(action)
                done = term or trunc

                ep_errors.append(unwrapped.error_z)
                ep_u2.append(unwrapped.prev_u**2)
                
                if unwrapped.steps > 1:
                    ep_du2.append((unwrapped.prev_u - last_u) ** 2)

            rmse = np.sqrt(np.mean(np.square(ep_errors)))
            energy = np.mean(ep_u2)
            chattering = np.mean(ep_du2) if len(ep_du2) > 0 else 0.0

            prefix = mode.upper() if mode != "meta" else "MORL_BALANCED"
            seed_record[f"{prefix}_RMSE"] = rmse
            seed_record[f"{prefix}_Energy"] = energy
            seed_record[f"{prefix}_Chattering"] = chattering

        results.append(seed_record)

    df_mc = pd.DataFrame(results)
    save_path = os.path.join(DATA_SAVE_DIR, "monte_carlo_results.csv")
    df_mc.to_csv(save_path, index=False)
    print(f"    -> Exported Exhaustive Monte Carlo Statistical Data: {save_path}")


def execute_latency_profiling(model_path, samples=1000):
    # Khối đo đạc phân phối xung nhịp thời gian thực hệ thống nhúng khi tăng thêm chiều tham số omega
    print(f"[*] Profiling MORL Network Inference Latency Over {samples} Samples...")
    env = MORLControlEnv(render_mode=None, stress_test=False)
    model = SAC.load(model_path)
    balanced_omega = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float32)

    obs, _ = env.reset(options={"omega": balanced_omega})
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
    print("=" * 75)
    print(" UNIFIED MULTI-TIER EVALUATION PIPELINE FOR MORL CONTROL ")
    print("=" * 75)

    model_path = os.path.join(DIR_CONFIG["models"], "morl_control", "sac_morl_optimized.zip")
    if not os.path.exists(model_path):
        print(f"[ERROR] Optimized MORL weights missing at: {model_path}. Execution aborted.")
        return

    execute_preference_trajectories(model_path)
    execute_pareto_front_sampling(model_path, num_samples=150)
    execute_monte_carlo_robustness(model_path, num_seeds=100)
    execute_latency_profiling(model_path, samples=1000)
    print("[SUCCESS] All MORL multi-tier assessment stages completed successfully.")


if __name__ == "__main__":
    main()