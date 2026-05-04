import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import SAC

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(project_root)
from envs.drl_lqr_env import DroneLQREnv


def main():
    STRESS_TEST = True
    env = DroneLQREnv(render_mode=None, stress_test=STRESS_TEST)
    model_path = os.path.join(project_root, "models", "drl_lqr", "sac_optimized.zip")

    # 1. Đánh giá Baseline LQR (Hệ số tĩnh: alpha = 1.0, giữ nguyên trọng số Bryson)
    # Ánh xạ ngược: Action = -0.818 để đạt giá trị alpha = 1.0 trên dải [0.1, 10.0]
    static_action = np.array([-0.818, -0.818, -0.818, -0.818], dtype=np.float32)

    obs, _ = env.reset()
    z_base = [obs[3]]
    done = False
    while not done:
        obs, _, term, trunc, _ = env.step(static_action)
        z_base.append(obs[3])
        done = term or trunc

    # 2. Đánh giá Adaptive DRL-LQR (Meta-Agent)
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
    plt.plot(z_base, label="Baseline LQR (Static Bryson)", color="red", linestyle="--")
    plt.plot(
        z_drl, label="Adaptive DRL-LQR (Meta-Agent)", color="orange", linewidth=2.5
    )
    plt.axhline(y=10, color="green", linestyle=":", label="Target (10m)")
    plt.title(f"Task 3 Comparison - Stress Test: {STRESS_TEST}")
    plt.legend(), plt.grid(True)

    save_dir = os.path.join(project_root, "results", "thesis_plots", "task3")
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(
        os.path.join(save_dir, f"lqr_compare_stress_{STRESS_TEST}.png"), dpi=300
    )
    plt.show()


if __name__ == "__main__":
    main()
