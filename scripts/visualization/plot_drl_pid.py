import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Kết nối với thư mục gốc để nạp cấu hình hệ thống
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

from config import DIR_CONFIG

# Khởi tạo cây thư mục cho biểu đồ độc lập
DATA_DIR = os.path.join(DIR_CONFIG["results_trajectory"], "drl_pid")
SAVE_DIR = os.path.join(DIR_CONFIG["results_figures"], "drl_pid")
SUB_DIRS = ["tracking", "error", "gains", "analysis"]

for sub in SUB_DIRS:
    os.makedirs(os.path.join(SAVE_DIR, sub), exist_ok=True)


def plot_tracking(base_file, drl_file, title, save_name):
    # Trực quan hóa quỹ đạo bám điểm mục tiêu
    df_base = pd.read_csv(os.path.join(DATA_DIR, base_file))
    df_drl = pd.read_csv(os.path.join(DATA_DIR, drl_file))

    plt.figure(figsize=(10, 5))
    plt.plot(
        df_base["Time(s)"],
        df_base["Target_Z(m)"],
        "k--",
        label="Target Z",
        linewidth=1.5,
    )
    plt.plot(
        df_base["Time(s)"],
        df_base["Z(m)"],
        label="Baseline PID",
        color="#C0392B",
        linestyle=":",
        linewidth=2,
    )
    plt.plot(
        df_drl["Time(s)"], df_drl["Z(m)"], label="DRL-PID", color="#2980B9", linewidth=2
    )

    plt.xlabel("Time (s)", fontweight="bold")
    plt.ylabel("Altitude Z (m)", fontweight="bold")
    plt.title(title, fontsize=14, fontweight="bold")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(
        os.path.join(SAVE_DIR, "tracking", save_name), dpi=300, bbox_inches="tight"
    )
    plt.close()


def plot_error(base_file, drl_file, title, save_name):
    # Trực quan hóa biến thiên sai số
    df_base = pd.read_csv(os.path.join(DATA_DIR, base_file))
    df_drl = pd.read_csv(os.path.join(DATA_DIR, drl_file))

    plt.figure(figsize=(10, 4))
    plt.plot(
        df_base["Time(s)"],
        df_base["Error(m)"],
        label="Baseline Error",
        color="#C0392B",
        alpha=0.7,
        linestyle=":",
    )
    plt.plot(
        df_drl["Time(s)"],
        df_drl["Error(m)"],
        label="DRL-PID Error",
        color="#8E44AD",
        linewidth=2,
    )

    plt.xlabel("Time (s)", fontweight="bold")
    plt.ylabel("Error (m)", fontweight="bold")
    plt.title(title, fontsize=14, fontweight="bold")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(
        os.path.join(SAVE_DIR, "error", save_name), dpi=300, bbox_inches="tight"
    )
    plt.close()


def plot_gains(drl_file, title, save_name):
    # Trực quan hóa khả năng tinh chỉnh hệ số linh hoạt của mạng Nơ-ron
    df_drl = pd.read_csv(os.path.join(DATA_DIR, drl_file))

    plt.figure(figsize=(10, 5))
    plt.plot(
        df_drl["Time(s)"], df_drl["Kp"], label="Kp", color="#D35400", linewidth=1.8
    )
    plt.plot(
        df_drl["Time(s)"], df_drl["Ki"], label="Ki", color="#F39C12", linewidth=1.8
    )
    plt.plot(
        df_drl["Time(s)"], df_drl["Kd"], label="Kd", color="#16A085", linewidth=1.8
    )

    plt.xlabel("Time (s)", fontweight="bold")
    plt.ylabel("Gain Value", fontweight="bold")
    plt.title(title, fontsize=14, fontweight="bold")
    plt.legend(ncol=3)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(
        os.path.join(SAVE_DIR, "gains", save_name), dpi=300, bbox_inches="tight"
    )
    plt.close()


def plot_monte_carlo(csv_file, save_name):
    # Vẽ biểu đồ Hộp (Boxplot) với trục Logarit để xử lý chênh lệch thang đo RMSE
    file_path = os.path.join(DATA_DIR, csv_file)
    if not os.path.exists(file_path):
        return

    df = pd.read_csv(file_path)
    df_melted = df.melt(
        id_vars=["Seed"],
        value_vars=["Base_RMSE", "DRL_RMSE"],
        var_name="Controller",
        value_name="RMSE (m)",
    )

    plt.figure(figsize=(8, 6))
    sns.boxplot(x="Controller", y="RMSE (m)", data=df_melted, palette="Set2")

    # Thiết lập thang đo Logarit để nén các giá trị lỗi khổng lồ của Baseline
    plt.yscale("log")
    plt.ylabel("RMSE (m) [Log Scale]", fontweight="bold")
    plt.title(
        "Monte Carlo Analysis: RMSE Robustness (100 Seeds)",
        fontsize=14,
        fontweight="bold",
    )
    plt.grid(True, axis="y", alpha=0.3, which="both")
    plt.tight_layout()
    plt.savefig(
        os.path.join(SAVE_DIR, "analysis", save_name), dpi=300, bbox_inches="tight"
    )
    plt.close()


def plot_inference_time(csv_file, save_name):
    # Vẽ biểu đồ Violin để đánh giá phân phối độ trễ suy luận
    file_path = os.path.join(DATA_DIR, csv_file)
    if not os.path.exists(file_path):
        return

    df = pd.read_csv(file_path)

    # Lọc 1% dữ liệu ngoại lai (Cold start) để biểu đồ không bị kéo giãn vô lý
    q99 = df["Inference_Time_ms"].quantile(0.99)
    filtered_df = df[df["Inference_Time_ms"] <= q99]

    plt.figure(figsize=(6, 5))
    # cut=0 ngăn thuật toán KDE nội suy vượt xuống vùng thời gian âm
    sns.violinplot(
        y=filtered_df["Inference_Time_ms"], color="#3498DB", inner="quartile", cut=0
    )

    plt.ylabel("Inference Time (ms)", fontweight="bold")
    plt.title(
        "Neural Network Inference Latency Distribution", fontsize=14, fontweight="bold"
    )
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        os.path.join(SAVE_DIR, "analysis", save_name), dpi=300, bbox_inches="tight"
    )
    plt.close()


def main():
    print("=" * 65)
    print(" GENERATING ACADEMIC PLOTS FOR DRL-PID ")
    print("=" * 65)

    # Biểu đồ kịch bản tĩnh lặng (Nominal)
    if os.path.exists(os.path.join(DATA_DIR, "nominal_base.csv")):
        plot_tracking(
            "nominal_base.csv",
            "nominal_drl.csv",
            "Nominal Flight Tracking",
            "nominal_tracking.png",
        )
        plot_error(
            "nominal_base.csv",
            "nominal_drl.csv",
            "Nominal Tracking Error",
            "nominal_error.png",
        )
        plot_gains(
            "nominal_drl.csv", "DRL-PID Adaptive Gains (Nominal)", "nominal_gains.png"
        )
        print("[+] Generated Nominal Scenarios Plots.")

    # Biểu đồ kịch bản bão phi tuyến (Stress)
    if os.path.exists(os.path.join(DATA_DIR, "stress_base.csv")):
        plot_tracking(
            "stress_base.csv",
            "stress_drl.csv",
            "Extreme Storm Flight Tracking",
            "stress_tracking.png",
        )
        plot_error(
            "stress_base.csv",
            "stress_drl.csv",
            "Extreme Storm Tracking Error",
            "stress_error.png",
        )
        plot_gains(
            "stress_drl.csv", "DRL-PID Adaptive Gains (Storm)", "stress_gains.png"
        )
        print("[+] Generated Stress Scenarios Plots.")

    # Phân tích định lượng chuyên sâu
    plot_monte_carlo("monte_carlo_results.csv", "monte_carlo_boxplot.png")
    plot_inference_time("inference_timings.csv", "inference_violin.png")
    print("[+] Generated Monte Carlo and Inference Analysis Plots.")

    print(f"\\n[OK] All figures exported successfully to: {SAVE_DIR}")


if __name__ == "__main__":
    main()
