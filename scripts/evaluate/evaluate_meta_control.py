import os
import sys
import numpy as np
import pandas as pd
from stable_baselines3 import SAC

# Lùi 2 cấp về project gốc
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(project_root)

from envs.meta_control_env import MetaControlEnv


def run_simulation(env, model):
    """Chạy mô phỏng 1 episode và trút toàn bộ dữ liệu nội bộ của Meta-Agent"""
    obs, _ = env.reset()
    done = False
    data = []

    while not done:
        # Lấy hành động tối ưu từ SAC (deterministic=True)
        action, _ = model.predict(obs, deterministic=True)

        # Thực thi một bước môi trường
        obs, step_qc, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        # Truy xuất các tham số nội bộ (Unwrapped Environment)
        unwrapped_env = env.unwrapped

        # Tỷ lệ trọng số (đã qua Softmax) được trả về qua dict 'info'
        w_pid, w_flc, w_lqr = info["weights"]

        # Lực đẩy đề xuất từ 3 chuyên gia
        u_pid, u_flc, u_lqr = unwrapped_env.u_proposals

        # Lực đẩy tổng hợp cuối cùng
        u_total = unwrapped_env.prev_u

        data.append(
            {
                "Time(s)": unwrapped_env.steps * unwrapped_env.dt,
                "Target_Z(m)": unwrapped_env.target_z,
                "Z(m)": unwrapped_env.current_z,
                "Error(m)": unwrapped_env.error_z,
                "U_PID(N)": u_pid,
                "U_FLC(N)": u_flc,
                "U_LQR(N)": u_lqr,
                "W_PID(%)": w_pid,
                "W_FLC(%)": w_flc,
                "W_LQR(%)": w_lqr,
                "U_TOTAL(N)": u_total,
                "QC": step_qc,
            }
        )

    return pd.DataFrame(data)


def freeze_data(stress_test=False):
    scenario = "Extreme Storm" if stress_test else "Calm Weather"
    print(f"[*] Freezing Meta-Control data | Scenario: {scenario}")

    env = MetaControlEnv(render_mode=None, stress_test=stress_test)
    model_path = os.path.join(
        project_root, "models", "meta_control", "sac_optimized.zip"
    )

    if not os.path.exists(model_path):
        print(f"[ERROR] Model not found: {model_path}")
        return

    model = SAC.load(model_path, env=env)

    # Chạy mô phỏng trích xuất dữ liệu
    df_meta = run_simulation(env, model=model)

    # Lưu CSV
    save_dir = os.path.join(project_root, "results", "trajectory_data", "meta_control")
    os.makedirs(save_dir, exist_ok=True)
    file_name = "stress_true.csv" if stress_test else "stress_false.csv"
    save_path = os.path.join(save_dir, file_name)

    df_meta.to_csv(save_path, index=False)
    print(f"    -> Extracted highly detailed CSV to: {save_path}")


def main():
    print("=" * 70)
    print(" GENERATING TRAJECTORY DATA FOR UNIFIED META-CONTROL ")
    print("=" * 70)
    freeze_data(stress_test=False)
    freeze_data(stress_test=True)
    print("=" * 70)


if __name__ == "__main__":
    main()
