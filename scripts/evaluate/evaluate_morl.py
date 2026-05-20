import os
import sys
import time
import numpy as np
import pandas as pd
from stable_baselines3 import SAC

# Thiết lập đường dẫn hệ thống để import môi trường
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(project_root)

from envs.morl_control_env import MORLControlEnv


def run_episode(env, model, omega, stress_test=True):
    """
    Thực thi một chu kỳ mô phỏng với một vector ưu tiên omega cụ thể.
    Đồng thời đo đạc thời gian suy luận (Inference Time).
    """
    # Khởi tạo môi trường với vector omega cố định cho episode này
    obs, _ = env.reset(options={"omega": omega})
    done = False
    data = []
    inference_times = []

    while not done:
        # Đo thời gian bắt đầu suy luận
        start_time = time.perf_counter()

        # Tác tử SAC dự đoán hành động dựa trên trạng thái vật lý và omega
        action, _ = model.predict(obs, deterministic=True)

        # Tính toán thời gian thực thi của mạng Nơ-ron
        inference_times.append(time.perf_counter() - start_time)

        # Cập nhật môi trường
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        # Trích xuất dữ liệu từ môi trường
        unwrapped = env.unwrapped
        vector_r = info["vector_reward"]  # [R_precision, R_energy, R_smoothness]

        data.append(
            {
                "Time(s)": unwrapped.steps * unwrapped.dt,
                "Z(m)": unwrapped.current_z,
                "Error(m)": unwrapped.error_z,
                "U_Total(N)": unwrapped.prev_u,
                "R_Precision": vector_r[0],
                "R_Energy": vector_r[1],
                "R_Smoothness": vector_r[2],
                "W_PID": info["weights"][0],
                "W_FLC": info["weights"][1],
                "W_LQR": info["weights"][2],
            }
        )

    df = pd.DataFrame(data)
    avg_inference = np.mean(inference_times)

    # Tính toán các chỉ số tổng hợp cho phân tích Pareto
    summary = {
        "omega": omega,
        "cum_r_precision": df["R_Precision"].sum(),
        "cum_r_energy": df["R_Energy"].sum(),
        "cum_r_smoothness": df["R_Smoothness"].sum(),
        "rmse": np.sqrt(np.mean(df["Error(m)"] ** 2)),
        "avg_inference_ms": avg_inference * 1000,
    }

    return df, summary


def main():
    print("=" * 80)
    print(" EVALUATING MULTI-OBJECTIVE MODEL: ZERO-SHOT INTERPOLATION ")
    print("=" * 80)

    # Khởi tạo môi trường và tải mô hình tối ưu
    env = MORLControlEnv(render_mode=None, stress_test=True)
    model_path = os.path.join(
        project_root, "models", "morl_control", "sac_morl_optimized.zip"
    )

    if not os.path.exists(model_path):
        print(f"[ERROR] Model not found: {model_path}")
        return

    model = SAC.load(model_path)

    # Tạo thư mục lưu trữ kết quả
    save_dir = os.path.join(project_root, "results", "trajectory_data", "morl_control")
    os.makedirs(save_dir, exist_ok=True)

    # -----------------------------------------------------------------
    # PHẦN 1: THỬ NGHIỆM CÁC VECTOR ƯU TIÊN BIÊN (EDGE CASES)
    # -----------------------------------------------------------------
    test_omegas = {
        "priority_precision": [1.0, 0.0, 0.0],
        "priority_energy": [0.0, 1.0, 0.0],
        "priority_smoothness": [0.0, 0.0, 1.0],
        "balanced": [0.33, 0.33, 0.34],
    }

    print("[*] Running Interpolation Tests...")
    for name, omega in test_omegas.items():
        df, _ = run_episode(env, model, np.array(omega, dtype=np.float32))
        file_path = os.path.join(save_dir, f"test_{name}.csv")
        df.to_csv(file_path, index=False)
        print(f"    -> Saved results for {name} to: {file_path}")

    # -----------------------------------------------------------------
    # PHẦN 2: THU THẬP DỮ LIỆU MẶT BIÊN PARETO (PARETO FRONT DATA)
    # -----------------------------------------------------------------
    print("\n[*] Sampling 100 random preference vectors for Pareto Front analysis...")
    pareto_data = []

    for i in range(100):
        # Lấy mẫu omega ngẫu nhiên từ phân phối Dirichlet
        random_omega = np.random.dirichlet([1.0, 1.0, 1.0]).astype(np.float32)
        _, summary = run_episode(env, model, random_omega)
        pareto_data.append(
            {
                "w_pre": random_omega[0],
                "w_ene": random_omega[1],
                "w_smo": random_omega[2],
                "obj_precision": summary["cum_r_precision"],
                "obj_energy": summary["cum_r_energy"],
                "obj_smoothness": summary["cum_r_smoothness"],
                "RMSE": summary["rmse"],
                "Inference_ms": summary["avg_inference_ms"],
            }
        )
        if (i + 1) % 20 == 0:
            print(f"    Completed {i+1}/100 episodes...")

    # Lưu dữ liệu Pareto
    pareto_df = pd.DataFrame(pareto_data)
    pareto_path = os.path.join(save_dir, "pareto_front_data.csv")
    pareto_df.to_csv(pareto_path, index=False)

    print("-" * 80)
    print(f"PARETO DATASET GENERATED: {pareto_path}")
    print(f"Average Inference Time: {pareto_df['Inference_ms'].mean():.4f} ms")
    print("=" * 80)


if __name__ == "__main__":
    main()
