import os
import sys
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.linalg as la
from stable_baselines3 import SAC

# Thiết lập đường dẫn dự án
project_root = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)
sys.path.append(project_root)


def setup_lqr_baseline():
    """Khởi tạo các ma trận LQR và tính toán ma trận độ lợi K tĩnh"""
    m = 0.2
    A = np.array([[0, 1, 0], [0, 0, 0], [1, 0, 0]], dtype=np.float32)
    B = np.array([[0], [-1.0 / m], [0]], dtype=np.float32)
    Q = np.diag([0.0044, 0.04, 0.0025])
    R = np.array([[0.0044]])

    P = la.solve_continuous_are(A, B, Q, R)
    K = np.linalg.inv(R) @ B.T @ P
    return K, m


def main():
    print("=" * 80)
    print(" INITIATING INFERENCE LATENCY ANALYSIS (REAL-TIME FEASIBILITY) ")
    print("=" * 80)

    # 1. Tải mô hình MORL C-SAC
    model_path = os.path.join(
        project_root, "models", "morl_control", "sac_morl_optimized.zip"
    )
    if not os.path.exists(model_path):
        print(f"[ERROR] Model not found: {model_path}")
        return
    model = SAC.load(model_path)

    # 2. Khởi tạo ma trận LQR
    K_lqr, m = setup_lqr_baseline()

    # 3. Tạo dữ liệu đầu vào giả định (Dummy Observation)
    n_samples = 10000

    # Trạng thái 13D cho MORL C-SAC
    dummy_obs_sac = np.random.randn(13).astype(np.float32)

    # Trạng thái 3D cho LQR
    dummy_obs_lqr = np.random.randn(3, 1).astype(np.float32)

    sac_times = []
    lqr_times = []

    print(f"[*] Running warm-up phase (Hardware caching)...")
    # Khởi động nóng (Warm-up) để nạp bộ nhớ cache của CPU, tránh độ trễ lần gọi đầu tiên
    for _ in range(100):
        model.predict(dummy_obs_sac, deterministic=True)
        _ = (-(K_lqr @ dummy_obs_lqr)[0, 0]) / m

    print(f"[*] Executing {n_samples} inference iterations for benchmarking...")

    # 4. Đo đạc thời gian LQR (Baseline)
    for _ in range(n_samples):
        start_time = time.perf_counter()
        _ = (-(K_lqr @ dummy_obs_lqr)[0, 0]) / m
        lqr_times.append(
            (time.perf_counter() - start_time) * 1000
        )  # Chuyển đổi sang mili-giây (ms)

    # 5. Đo đạc thời gian MORL C-SAC
    for _ in range(n_samples):
        start_time = time.perf_counter()
        model.predict(dummy_obs_sac, deterministic=True)
        sac_times.append((time.perf_counter() - start_time) * 1000)

    # 6. Xử lý dữ liệu thống kê
    df_lqr = pd.DataFrame(
        {"Architecture": "Static LQR (Matrix Mult)", "Latency (ms)": lqr_times}
    )
    df_sac = pd.DataFrame(
        {"Architecture": "MORL C-SAC (Neural Net)", "Latency (ms)": sac_times}
    )
    df = pd.concat([df_lqr, df_sac], ignore_index=True)

    # Lọc bỏ 1% giá trị ngoại lai cực đại do độ trễ ngẫu nhiên của Hệ điều hành
    q99_sac = df_sac["Latency (ms)"].quantile(0.99)
    df_filtered = df[
        (df["Latency (ms)"] <= q99_sac)
        | (df["Architecture"] == "Static LQR (Matrix Mult)")
    ]

    # 7. Trực quan hóa dữ liệu (Distribution Plot)
    plt.figure(figsize=(10, 6))
    sns.set_theme(style="whitegrid")

    ax = sns.violinplot(
        x="Architecture",
        y="Latency (ms)",
        hue="Architecture",
        data=df_filtered,
        palette="muted",
        inner="quartile",
        legend=False,
    )

    # Vẽ đường tham chiếu giới hạn tần số điều khiển (Control Loop Deadlines)
    plt.axhline(
        y=10.0,
        color="r",
        linestyle="--",
        linewidth=1.5,
        label="100Hz Real-time Deadline (10ms)",
    )
    plt.axhline(
        y=4.0,
        color="orange",
        linestyle="--",
        linewidth=1.5,
        label="250Hz Real-time Deadline (4ms)",
    )

    plt.title(
        "Inference Latency Distribution: Neural Network vs. Linear Algebra",
        fontsize=14,
        fontweight="bold",
    )
    plt.ylabel("Execution Time per Step (ms) [Log Scale]", fontsize=12)
    plt.xlabel("Control Architecture", fontsize=12)
    plt.yscale(
        "log"
    )  # Sử dụng thang đo Logarithmic do sự chênh lệch lớn giữa LQR và SAC
    plt.legend(loc="upper left")

    # Lưu kết quả
    fig_dir = os.path.join(project_root, "results", "figures", "morl_control")
    os.makedirs(fig_dir, exist_ok=True)
    fig_path = os.path.join(fig_dir, "inference_time_analysis.png")
    plt.savefig(fig_path, dpi=300, bbox_inches="tight")

    # Bảng tóm tắt thống kê
    stats = (
        df.groupby("Architecture")["Latency (ms)"]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )

    print("-" * 80)
    print(" INFERENCE LATENCY STATISTICAL SUMMARY (Milliseconds) ")
    print("-" * 80)
    print(stats.to_string(index=False))
    print(f"\n[*] Figure saved to: {fig_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
