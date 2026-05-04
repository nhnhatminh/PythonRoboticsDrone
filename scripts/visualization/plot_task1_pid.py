import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(project_root)
from envs.drl_pid_env import DronePIDEnv


def main():
    # ==========================================
    STRESS_TEST = False  # Tùy chọn: True (Nhiễu động), False (Tĩnh lặng)
    # ==========================================

    env = DronePIDEnv(render_mode=None, stress_test=STRESS_TEST)
    model_path = os.path.join(project_root, "models", "drl_pid", "ppo_optimized.zip")

    # 1. Đánh giá Baseline (Static PID)
    obs, _ = env.reset()
    z_base = [obs[3]]
    done = False
    while not done:
        # Action [0,0,0]: Hệ số PID tĩnh mặc định
        obs, _, term, trunc, _ = env.step(np.array([0.0, 0.0, 0.0], dtype=np.float32))
        z_base.append(obs[3])
        done = term or trunc

    # 2. Đánh giá DRL-PID (PPO)
    model = PPO.load(model_path)
    obs, _ = env.reset()
    z_drl = [obs[3]]
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, term, trunc, _ = env.step(action)
        z_drl.append(obs[3])
        done = term or trunc

    # 3. Vẽ biểu đồ và Lưu kết quả
    plt.figure(figsize=(10, 6))
    plt.plot(z_base, label="Baseline PID (Static)", color="red", linestyle="--")
    plt.plot(z_drl, label="DRL-PID (PPO Optimized)", color="blue", linewidth=2)
    plt.axhline(y=10, color="green", linestyle=":", label="Target (10m)")
    plt.title(f"Task 1 Comparison - Stress Test: {STRESS_TEST}")
    plt.xlabel("Steps"), plt.ylabel("Altitude (m)"), plt.legend(), plt.grid(True)

    save_dir = os.path.join(project_root, "results", "thesis_plots", "task1")
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(
        os.path.join(save_dir, f"pid_compare_stress_{STRESS_TEST}.png"), dpi=300
    )
    plt.show()


if __name__ == "__main__":
    main()
