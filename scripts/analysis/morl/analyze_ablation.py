import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from stable_baselines3 import SAC

project_root = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)
sys.path.append(project_root)

from envs.morl_control_env import MORLControlEnv


def run_ablation_scenario(env, model, omega, scenario_name):
    """Thực thi mô phỏng và thu thập tín hiệu điều khiển U_total"""
    obs, _ = env.reset(seed=42, options={"omega": omega})
    done = False
    data = []

    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        data.append(
            {
                "Time": env.unwrapped.steps * env.unwrapped.dt,
                "U_Total": env.unwrapped.prev_u,
                "Error": env.unwrapped.error_z,
            }
        )

    df = pd.DataFrame(data)
    df["Scenario"] = scenario_name
    return df


def main():
    print("=" * 80)
    print(" INITIATING ABLATION STUDY: MULTI-OBJECTIVE COMPONENT ANALYSIS ")
    print("=" * 80)

    env = MORLControlEnv(render_mode=None, stress_test=True)
    model_path = os.path.join(
        project_root, "models", "morl_control", "sac_morl_optimized.zip"
    )
    model = SAC.load(model_path)

    # Kịch bản 1: Cắt bỏ hoàn toàn hàm phạt Năng lượng và Độ trơn
    print("[*] Running Ablated Model (Precision Only: w=[1, 0, 0])...")
    omega_ablated = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    df_ablated = run_ablation_scenario(
        env, model, omega_ablated, "Ablated (No Constraints)"
    )

    # Kịch bản 2: Mô hình đề xuất đầy đủ
    print(
        "[*] Running Proposed Model (Balanced Multi-Objective: w=[0.33, 0.33, 0.34])..."
    )
    omega_proposed = np.array([0.33, 0.33, 0.34], dtype=np.float32)
    df_proposed = run_ablation_scenario(
        env, model, omega_proposed, "Proposed (Full Constraints)"
    )

    # Tính toán chỉ số Chattering (Tổng bình phương đạo hàm bậc 1 của tín hiệu điều khiển)
    chattering_ablated = np.sum(np.diff(df_ablated["U_Total"]) ** 2)
    chattering_proposed = np.sum(np.diff(df_proposed["U_Total"]) ** 2)

    print("-" * 80)
    print(f" Chattering Index (Ablated)  : {chattering_ablated:.2f}")
    print(f" Chattering Index (Proposed) : {chattering_proposed:.2f}")
    print("-" * 80)

    # Trực quan hóa so sánh tín hiệu điều khiển
    plt.figure(figsize=(12, 5))

    plt.plot(
        df_ablated["Time"],
        df_ablated["U_Total"],
        label="Ablated (No Smoothness Penalty)",
        color="red",
        alpha=0.7,
        linestyle="--",
    )
    plt.plot(
        df_proposed["Time"],
        df_proposed["U_Total"],
        label="Proposed (Full Multi-Objective)",
        color="blue",
        linewidth=2,
    )

    plt.title(
        "Ablation Study: Control Effort Chattering Analysis in Extreme Storm",
        fontsize=14,
        fontweight="bold",
    )
    plt.xlabel("Time (s)", fontsize=12)
    plt.ylabel("Control Signal $U_{Total}$ (N)", fontsize=12)
    plt.legend(loc="upper right")
    plt.grid(True, linestyle=":", alpha=0.6)

    # Lưu kết quả
    fig_dir = os.path.join(project_root, "results", "figures", "morl_control")
    os.makedirs(fig_dir, exist_ok=True)
    fig_path = os.path.join(fig_dir, "ablation_chattering_analysis.png")
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")

    print(f"[*] Figure saved to: {fig_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
