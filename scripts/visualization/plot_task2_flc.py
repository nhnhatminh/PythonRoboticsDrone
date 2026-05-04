import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import SAC

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(project_root)
from envs.drl_flc_env import DroneFLCEnv


def main():
    STRESS_TEST = False  # Tùy chọn: True (Nhiễu động), False (Tĩnh lặng)
    env = DroneFLCEnv(render_mode=None, stress_test=STRESS_TEST)
    model_path = os.path.join(project_root, "models", "drl_flc", "sac_optimized.zip")

    # 1. Đánh giá Baseline FLC (Hệ số tĩnh: Ke=0.1, Kde=0.2, Ku=5.0)
    # Ánh xạ hệ số về không gian Action [-1, 1]
    a0 = 2.0 * (0.1 - 0.01) / (1.0 - 0.01) - 1.0
    a1 = 2.0 * (0.2 - 0.01) / (1.0 - 0.01) - 1.0
    a2 = 2.0 * (5.0 - 0.1) / (10.0 - 0.1) - 1.0
    static_action = np.array([a0, a1, a2], dtype=np.float32)

    obs, _ = env.reset()
    z_base = [obs[3]]
    done = False
    while not done:
        obs, _, term, trunc, _ = env.step(static_action)
        z_base.append(obs[3])
        done = term or trunc

    # 2. Đánh giá DRL-FLC (SAC Adaptive)
    model = SAC.load(model_path)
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
    plt.plot(z_base, label="Baseline FLC (Static SFs)", color="red", linestyle="--")
    plt.plot(z_drl, label="DRL-FLC (SAC Adaptive)", color="purple", linewidth=2)
    plt.axhline(y=10, color="green", linestyle=":", label="Target (10m)")
    plt.title(f"Task 2 Comparison - Stress Test: {STRESS_TEST}")
    plt.legend(), plt.grid(True)

    save_dir = os.path.join(project_root, "results", "thesis_plots", "task2")
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(
        os.path.join(save_dir, f"flc_compare_stress_{STRESS_TEST}.png"), dpi=300
    )
    plt.show()


if __name__ == "__main__":
    main()
