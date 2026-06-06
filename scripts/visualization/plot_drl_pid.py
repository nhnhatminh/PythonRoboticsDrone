import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Kết nối với thư mục gốc nạp cấu hình hệ thống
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
    df_base = pd.read_csv(os.path.join(DATA_DIR, base_file))
    df_drl = pd.read_csv(os.path.join(DATA_DIR, drl_file))

    plt.figure(figsize=(10, 5.5))
    plt.plot(df_base["Time(s)"], df_base["Target_Z(m)"], "k--", label="Target Z", linewidth=1.5)
    plt.plot(df_base["Time(s)"], df_base["Z(m)"], label="Baseline PID", color="#C0392B", linestyle=":", linewidth=2)
    plt.plot(df_drl["Time(s)"], df_drl["Z(m)"], label="DRL-PID (Proposed)", color="#2980B9", linewidth=2)

    plt.xlabel("Time (s)", fontweight="bold")
    plt.ylabel("Altitude Z (m)", fontweight="bold")
    plt.title(title, fontsize=12, fontweight="bold")
    
    # Cấu hình đẩy ô chú thích xuống dưới biểu đồ tránh đè đường line
    plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.savefig(os.path.join(SAVE_DIR, "tracking", save_name), dpi=300, bbox_inches="tight")
    plt.close()


def plot_error(base_file, drl_file, title, save_name):
    df_base = pd.read_csv(os.path.join(DATA_DIR, base_file))
    df_drl = pd.read_csv(os.path.join(DATA_DIR, drl_file))

    plt.figure(figsize=(10, 4.5))
    plt.plot(df_base["Time(s)"], df_base["Error(m)"], label="Baseline Error", color="#C0392B", alpha=0.7, linestyle=":")
    plt.plot(df_drl["Time(s)"], df_drl["Error(m)"], label="DRL-PID Error", color="#8E44AD", linewidth=2)

    plt.xlabel("Time (s)", fontweight="bold")
    plt.ylabel("Error (m)", fontweight="bold")
    plt.title(title, fontsize=12, fontweight="bold")
    
    # Cấu hình đẩy ô chú thích xuống dưới biểu đồ tránh đè đường line
    plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.savefig(os.path.join(SAVE_DIR, "error", save_name), dpi=300, bbox_inches="tight")
    plt.close()


def plot_gains(drl_file, title, save_name):
    df_drl = pd.read_csv(os.path.join(DATA_DIR, drl_file))

    plt.figure(figsize=(10, 5))
    plt.plot(df_drl["Time(s)"], df_drl["Kp"], label="Kp", color="#D35400", linewidth=1.8)
    plt.plot(df_drl["Time(s)"], df_drl["Ki"], label="Ki", color="#F39C12", linewidth=1.8)
    plt.plot(df_drl["Time(s)"], df_drl["Kd"], label="Kd", color="#16A085", linewidth=1.8)

    plt.xlabel("Time (s)", fontweight="bold")
    plt.ylabel("Adaptive Gain Value", fontweight="bold")
    plt.title(title, fontsize=12, fontweight="bold")
    
    # Cấu hình đẩy ô chú thích xuống dưới biểu đồ tránh đè đường line
    plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.savefig(os.path.join(SAVE_DIR, "gains", save_name), dpi=300, bbox_inches="tight")
    plt.close()


def plot_qc_evolution(base_file, drl_file, title, save_name):
    # Theo dõi biến thiên điểm thưởng QC từng bước tại runtime
    df_base = pd.read_csv(os.path.join(DATA_DIR, base_file))
    df_drl = pd.read_csv(os.path.join(DATA_DIR, drl_file))

    plt.figure(figsize=(10, 4.5))
    plt.plot(df_base["Time(s)"], df_base["QC"], label="Baseline PID QC", color="#C0392B", alpha=0.6, linestyle=":")
    plt.plot(df_drl["Time(s)"], df_drl["QC"], label="Full DRL-PID QC (Proposed)", color="#27AE60", linewidth=2)

    plt.xlabel("Time (s)", fontweight="bold")
    plt.ylabel("Step Reward (QC Score)", fontweight="bold")
    plt.title(title, fontsize=12, fontweight="bold")
    
    # Cấu hình đẩy ô chú thích xuống dưới biểu đồ tránh đè đường line
    plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.savefig(os.path.join(SAVE_DIR, "analysis", save_name), dpi=300, bbox_inches="tight")
    plt.close()


def plot_monte_carlo_rmse(csv_file, save_name):
    # Biểu đồ hộp đối chứng dải sai số RMSE (Trục Log)
    file_path = os.path.join(DATA_DIR, csv_file)
    if not os.path.exists(file_path):
        return

    df = pd.read_csv(file_path)
    df_melted = df.melt(id_vars=["Seed"], value_vars=["Base_RMSE", "DRL_RMSE"], var_name="Controller", value_name="RMSE (m)")
    df_melted["Controller"] = df_melted["Controller"].map({"Base_RMSE": "Baseline PID", "DRL_RMSE": "Full DRL-PID"})

    plt.figure(figsize=(7, 5.5))
    sns.boxplot(x="Controller", y="RMSE (m)", data=df_melted, palette="Set2", width=0.3)
    plt.yscale("log")
    plt.ylabel("Global RMSE (m) [Log Scale]", fontweight="bold")
    plt.xlabel("Control Mode", fontweight="bold")
    plt.title("Monte Carlo Analysis: Global RMSE (100 Seeds)", fontsize=12, fontweight="bold")
    plt.grid(True, axis="y", alpha=0.3, which="both")
    plt.savefig(os.path.join(SAVE_DIR, "analysis", save_name), dpi=300, bbox_inches="tight")
    plt.close()


def plot_monte_carlo_qc(csv_file, save_name):
    # Biểu đồ hộp đối chứng phân phối điểm QC tổng hợp (Trục tuyến tính)
    file_path = os.path.join(DATA_DIR, csv_file)
    if not os.path.exists(file_path):
        return

    df = pd.read_csv(file_path)
    df_melted = df.melt(id_vars=["Seed"], value_vars=["Base_QC", "DRL_QC"], var_name="Controller", value_name="Cumulative QC")
    df_melted["Controller"] = df_melted["Controller"].map({"Base_QC": "Baseline PID", "DRL_QC": "Full DRL-PID"})

    plt.figure(figsize=(7, 5.5))
    sns.boxplot(x="Controller", y="Cumulative QC", data=df_melted, palette="Set3", width=0.3)
    plt.ylabel("Cumulative Episode QC Points", fontweight="bold")
    plt.xlabel("Control Mode", fontweight="bold")
    plt.title("Monte Carlo Analysis: Cumulative QC (100 Seeds)", fontsize=12, fontweight="bold")
    plt.grid(True, axis="y", alpha=0.3)
    plt.savefig(os.path.join(SAVE_DIR, "analysis", save_name), dpi=300, bbox_inches="tight")
    plt.close()


def plot_inference_time(csv_file, save_name):
    file_path = os.path.join(DATA_DIR, csv_file)
    if not os.path.exists(file_path):
        return

    df = pd.read_csv(file_path)
    q99 = df["Inference_Time_ms"].quantile(0.99)
    filtered_df = df[df["Inference_Time_ms"] <= q99]

    plt.figure(figsize=(6, 5))
    sns.violinplot(y=filtered_df["Inference_Time_ms"], color="#3498DB", inner="quartile", cut=0)
    plt.ylabel("Inference Latency Time (ms)", fontweight="bold")
    plt.title("Inference Latency Density Profile (PPO)", fontsize=12, fontweight="bold")
    plt.grid(True, axis="y", alpha=0.3)
    plt.savefig(os.path.join(SAVE_DIR, "analysis", save_name), dpi=300, bbox_inches="tight")
    plt.close()


def main():
    print("=" * 65)
    print(" GENERATING ACADEMIC PLOTS FOR DRL-PID ")
    print("=" * 65)

    if os.path.exists(os.path.join(DATA_DIR, "nominal_base.csv")):
        plot_tracking("nominal_base.csv", "nominal_drl.csv", "Flight Tracking: Nominal Flight", "nominal_tracking.png")
        plot_error("nominal_base.csv", "nominal_drl.csv", "Tracking Error: Nominal Flight", "nominal_error.png")
        plot_gains("nominal_drl.csv", "Adaptive Gains: Nominal Flight", "nominal_gains.png")
        plot_qc_evolution("nominal_base.csv", "nominal_drl.csv", "Runtime QC Evolution: Nominal Flight", "nominal_qc_evolution.png")
        print("[+] Generated Nominal Flight Plots.")

    if os.path.exists(os.path.join(DATA_DIR, "stress_base.csv")):
        plot_tracking("stress_base.csv", "stress_drl.csv", "Flight Tracking: Stress Test", "stress_tracking.png")
        plot_error("stress_base.csv", "stress_drl.csv", "Tracking Error: Stress Test", "stress_error.png")
        plot_gains("stress_drl.csv", "Adaptive Gains: Stress Test", "stress_gains.png")
        plot_qc_evolution("stress_base.csv", "stress_drl.csv", "Runtime QC Evolution: Stress Test", "stress_qc_evolution.png")
        print("[+] Generated Stress Test Plots.")

    plot_monte_carlo_rmse("monte_carlo_results.csv", "monte_carlo_boxplot.png")
    plot_monte_carlo_qc("monte_carlo_results.csv", "monte_carlo_qc_boxplot.png")
    plot_inference_time("inference_timings.csv", "inference_violin.png")
    print("[+] Generated Monte Carlo and Inference Analysis Plots.")


if __name__ == "__main__":
    main()