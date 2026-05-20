import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from stable_baselines3 import SAC

project_root = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)
sys.path.append(project_root)

from envs.morl_control_env import MORLControlEnv


def run_simulation(env, model=None, is_baseline=False, seed=0, omega=None):
    """
    Thực thi mô phỏng một chu kỳ đánh giá duy nhất.
    Nếu is_baseline=True, ép hệ thống sử dụng 100% trọng số của PID.
    Nếu is_baseline=False, sử dụng mạng nơ-ron SAC để dự đoán hành động.
    """
    # Đồng bộ hóa bộ sinh số ngẫu nhiên để nhiễu gió luôn giống nhau ở cùng một seed
    np.random.seed(seed)

    obs, _ = env.reset(seed=seed, options={"omega": omega})
    done = False
    errors = []

    # Hành động tĩnh tạo ra trọng số [1.0, 0.0, 0.0] qua hàm Softmax
    baseline_action = np.array([20.0, -20.0, -20.0], dtype=np.float32)

    while not done:
        if is_baseline:
            action = baseline_action
        else:
            action, _ = model.predict(obs, deterministic=True)

        obs, _, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        errors.append(env.unwrapped.error_z)

    # Trả về giá trị Root Mean Square Error (RMSE)
    rmse = np.sqrt(np.mean(np.square(errors)))
    return rmse


def main():
    print("=" * 80)
    print(" INITIATING MONTE CARLO STATISTICAL ANALYSIS (100 EPISODES) ")
    print("=" * 80)

    # Khởi tạo môi trường đánh giá trong điều kiện siêu bão
    env = MORLControlEnv(render_mode=None, stress_test=True)

    # Tải mô hình Conditioned-SAC đã hội tụ
    model_path = os.path.join(
        project_root, "models", "morl_control", "sac_morl_optimized.zip"
    )
    if not os.path.exists(model_path):
        print(f"[ERROR] Trained model not found at {model_path}")
        return
    model = SAC.load(model_path)

    n_episodes = 100
    results = []

    # Vector ưu tiên cân bằng cho tác tử MORL
    balanced_omega = np.array([0.33, 0.33, 0.34], dtype=np.float32)

    print(f"[*] Running {n_episodes} simulations for Baseline PID and MORL C-SAC...")

    for seed in range(n_episodes):
        # 1. Chạy Baseline PID
        rmse_pid = run_simulation(
            env, is_baseline=True, seed=seed, omega=balanced_omega
        )
        results.append({"Controller": "Static PID", "RMSE": rmse_pid})

        # 2. Chạy tác tử MORL (Conditioned-SAC)
        rmse_morl = run_simulation(
            env, model=model, is_baseline=False, seed=seed, omega=balanced_omega
        )
        results.append({"Controller": "MORL C-SAC", "RMSE": rmse_morl})

        if (seed + 1) % 10 == 0:
            print(f"    Completed {seed + 1}/{n_episodes} simulations...")

    # Chuyển đổi dữ liệu thành DataFrame để phân tích thống kê
    df = pd.DataFrame(results)

    # Lưu dữ liệu thô ra file CSV
    data_dir = os.path.join(project_root, "results", "trajectory_data", "morl_control")
    os.makedirs(data_dir, exist_ok=True)
    csv_path = os.path.join(data_dir, "monte_carlo_results.csv")
    df.to_csv(csv_path, index=False)

    # Thiết lập tham số đồ họa cho Boxplot
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(10, 6))

    # Vẽ biểu đồ Boxplot
    ax = sns.boxplot(x="Controller", y="RMSE", data=df, width=0.5, palette="Set2")

    # Vẽ phân tán các điểm dữ liệu (Swarmplot) để hiển thị mật độ và ngoại lai
    sns.swarmplot(x="Controller", y="RMSE", data=df, color=".25", alpha=0.6, size=4)

    plt.title(
        "Monte Carlo Robustness Evaluation (100 Seeds, Extreme Storm)",
        fontsize=14,
        fontweight="bold",
    )
    plt.ylabel("Root Mean Square Error (m) [Lower is Better]", fontsize=12)
    plt.xlabel("Control Architecture", fontsize=12)

    # Lưu biểu đồ
    fig_dir = os.path.join(project_root, "results", "figures", "morl_control")
    os.makedirs(fig_dir, exist_ok=True)
    fig_path = os.path.join(fig_dir, "monte_carlo_boxplot.png")
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")

    # Tính toán các chỉ số thống kê mô tả (Descriptive Statistics)
    stats = (
        df.groupby("Controller")["RMSE"]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )

    print("-" * 80)
    print(" STATISTICAL SUMMARY ")
    print("-" * 80)
    print(stats.to_string(index=False))
    print(f"\n[*] Data saved to: {csv_path}")
    print(f"[*] Boxplot saved to: {fig_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
