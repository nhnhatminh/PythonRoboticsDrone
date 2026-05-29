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
        df_drl["Time(s)"],
        df_drl["Z(m)"],
        label="DRL-PID (Proposed)",
        color="#2980B9",
        linewidth=2,
    )

    plt.xlabel("Time (s)", fontweight="bold")
    plt.ylabel("Altitude Z (m)", fontweight="bold")
    plt.title(title, fontsize=12, fontweight="bold")
    plt.legend(loc="upper right")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(
        os.path.join(SAVE_DIR, "tracking", save_name), dpi=300, bbox_inches="tight"
    )
    plt.close()


def plot_error(base_file, drl_file, title, save_name):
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
    plt.title(title, fontsize=12, fontweight="bold")
    plt.legend(loc="upper right")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(
        os.path.join(SAVE_DIR, "error", save_name), dpi=300, bbox_inches="tight"
    )
    plt.close()


def plot_gains(drl_file, title, save_name):
    df_drl = pd.read_csv(os.path.join(DATA_DIR, drl_file))

    plt.figure(figsize=(10, 4.5))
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
    plt.ylabel("Adaptive Gain Value", fontweight="bold")
    plt.title(title, fontsize=12, fontweight="bold")
    plt.legend(loc="upper right", ncol=3)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(
        os.path.join(SAVE_DIR, "gains", save_name), dpi=300, bbox_inches="tight"
    )
    plt.close()


def plot_qc_evolution(base_file, drl_file, title, save_name):
    # Theo dõi biến thiên điểm thưởng QC từng bước tại runtime
    df_base = pd.read_csv(os.path.join(DATA_DIR, base_file))
    df_drl = pd.read_csv(os.path.join(DATA_DIR, drl_file))

    plt.figure(figsize=(10, 4))
    plt.plot(
        df_base["Time(s)"],
        df_base["QC"],
        label="Baseline PID QC",
        color="#C0392B",
        alpha=0.6,
        linestyle=":",
    )
    plt.plot(
        df_drl["Time(s)"],
        df_drl["QC"],
        label="Full DRL-PID QC (Proposed)",
        color="#27AE60",
        linewidth=2,
    )

    plt.xlabel("Time (s)", fontweight="bold")
    plt.ylabel("Step Reward (QC Score)", fontweight="bold")
    plt.title(title, fontsize=12, fontweight="bold")
    plt.legend(loc="lower right")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(
        os.path.join(SAVE_DIR, "analysis", save_name), dpi=300, bbox_inches="tight"
    )
    plt.close()


def plot_ablation_chattering(drl_file, ablated_file, title, save_name):
    df_drl = pd.read_csv(os.path.join(DATA_DIR, drl_file))
    df_abl = pd.read_csv(os.path.join(DATA_DIR, ablated_file))

    fig, axs = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    axs[0].plot(df_drl["Time(s)"], df_drl["Target_Z(m)"], "k--", label="Target Z")
    axs[0].plot(
        df_drl["Time(s)"],
        df_drl["Z(m)"],
        label="Full QC DRL-PID",
        color="#2980B9",
        linewidth=2,
    )
    axs[0].plot(
        df_abl["Time(s)"],
        df_abl["Z(m)"],
        label="Ablated Agent",
        color="#E67E22",
        linewidth=2,
        alpha=0.8,
    )
    axs[0].set_ylabel("Altitude Z (m)", fontweight="bold")
    axs[0].legend(loc="upper right")
    axs[0].grid(True, linestyle="--", alpha=0.5)

    axs[1].plot(
        df_drl["Time(s)"],
        df_drl["Thrust(N)"],
        label="Full QC Managed Thrust",
        color="#27AE60",
        linewidth=1.8,
    )
    axs[1].plot(
        df_abl["Time(s)"],
        df_abl["Thrust(N)"],
        label="Ablated Thrust (Chattering)",
        color="#C0392B",
        linewidth=1.2,
        alpha=0.7,
    )
    axs[1].set_xlabel("Time (s)", fontweight="bold")
    axs[1].set_ylabel("Actuator Thrust (N)", fontweight="bold")
    axs[1].legend(loc="upper right")
    axs[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(
        os.path.join(SAVE_DIR, "analysis", save_name), dpi=300, bbox_inches="tight"
    )
    plt.close()


def plot_monte_carlo_rmse(csv_file, save_name):
    # Biểu đồ hộp đối chứng dải sai số RMSE (Trục Log)
    file_path = os.path.join(DATA_DIR, csv_file)
    if not os.path.exists(file_path):
        return

    df = pd.read_csv(file_path)
    df_melted = df.melt(
        id_vars=["Seed"],
        value_vars=["Base_RMSE", "DRL_RMSE", "Ablated_RMSE"],
        var_name="Controller",
        value_name="RMSE (m)",
    )
    df_melted["Controller"] = df_melted["Controller"].map(
        {
            "Base_RMSE": "Baseline PID",
            "DRL_RMSE": "Full DRL-PID",
            "Ablated_RMSE": "Ablated Agent",
        }
    )

    plt.figure(figsize=(8, 5.5))
    sns.boxplot(x="Controller", y="RMSE (m)", data=df_melted, palette="Set2", width=0.4)
    plt.yscale("log")
    plt.ylabel("Global RMSE (m) [Log Scale]", fontweight="bold")
    plt.title(
        "Monte Carlo Robustness Verification: RMSE (100 Seeds)",
        fontsize=12,
        fontweight="bold",
    )
    plt.grid(True, axis="y", alpha=0.3, which="both")
    plt.tight_layout()
    plt.savefig(
        os.path.join(SAVE_DIR, "analysis", save_name), dpi=300, bbox_inches="tight"
    )
    plt.close()


def plot_monte_carlo_qc(csv_file, save_name):
    # Biểu đồ hộp đối chứng phân phối điểm QC tổng hợp (Trục tuyến tính)
    file_path = os.path.join(DATA_DIR, csv_file)
    if not os.path.exists(file_path):
        return

    df = pd.read_csv(file_path)
    df_melted = df.melt(
        id_vars=["Seed"],
        value_vars=["Base_QC", "DRL_QC", "Ablated_QC"],
        var_name="Controller",
        value_name="Cumulative QC",
    )
    df_melted["Controller"] = df_melted["Controller"].map(
        {
            "Base_QC": "Baseline PID",
            "DRL_QC": "Full DRL-PID",
            "Ablated_QC": "Ablated Agent",
        }
    )

    plt.figure(figsize=(8, 5.5))
    sns.boxplot(
        x="Controller", y="Cumulative QC", data=df_melted, palette="Set3", width=0.4
    )
    plt.ylabel("Cumulative Episode QC Points", fontweight="bold")
    plt.title(
        "Monte Carlo Optimality Verification: Cumulative QC (100 Seeds)",
        fontsize=12,
        fontweight="bold",
    )
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        os.path.join(SAVE_DIR, "analysis", save_name), dpi=300, bbox_inches="tight"
    )
    plt.close()


def plot_inference_time(csv_file, save_name):
    file_path = os.path.join(DATA_DIR, csv_file)
    if not os.path.exists(file_path):
        return

    df = pd.read_csv(file_path)
    q99 = df["Inference_Time_ms"].quantile(0.99)
    filtered_df = df[df["Inference_Time_ms"] <= q99]

    plt.figure(figsize=(6, 5))
    sns.violinplot(
        y=filtered_df["Inference_Time_ms"], color="#3498DB", inner="quartile", cut=0
    )
    plt.ylabel("Inference Latency Time (ms)", fontweight="bold")
    plt.title(
        "Neural Network Inference Latency Density Profile (PPO)",
        fontsize=12,
        fontweight="bold",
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

    if os.path.exists(os.path.join(DATA_DIR, "nominal_base.csv")):
        plot_tracking(
            "nominal_base.csv",
            "nominal_drl.csv",
            "Nominal Flight Tracking Response",
            "nominal_tracking.png",
        )
        plot_error(
            "nominal_base.csv",
            "nominal_drl.csv",
            "Nominal Tracking Residual Error",
            "nominal_error.png",
        )
        plot_gains(
            "nominal_drl.csv",
            "DRL-PID Adaptive Tuning Profile (Nominal)",
            "nominal_gains.png",
        )
        plot_qc_evolution(
            "nominal_base.csv",
            "nominal_drl.csv",
            "Nominal Runtime QC Optimization Profile",
            "nominal_qc_evolution.png",
        )
        plot_ablation_chattering(
            "nominal_drl.csv",
            "nominal_ablation.csv",
            "Nominal Ablation Investigation",
            "ablation_nominal.png",
        )
        print("[+] Generated Nominal Scenarios Plots.")

    if os.path.exists(os.path.join(DATA_DIR, "stress_base.csv")):
        plot_tracking(
            "stress_base.csv",
            "stress_drl.csv",
            "Extreme Storm Flight Tracking Response",
            "stress_tracking.png",
        )
        plot_error(
            "stress_base.csv",
            "stress_drl.csv",
            "Extreme Storm Tracking Residual Error",
            "stress_error.png",
        )
        plot_gains(
            "stress_drl.csv",
            "DRL-PID Adaptive Tuning Profile (Storm)",
            "stress_gains.png",
        )
        plot_qc_evolution(
            "stress_base.csv",
            "stress_drl.csv",
            "Extreme Storm Runtime QC Optimization Profile",
            "stress_qc_evolution.png",
        )
        plot_ablation_chattering(
            "stress_drl.csv",
            "stress_ablation.csv",
            "Extreme Storm Ablation Investigation",
            "ablation_stress.png",
        )
        print("[+] Generated Stress Scenarios Plots.")

    plot_monte_carlo_rmse("monte_carlo_results.csv", "monte_carlo_boxplot.png")
    plot_monte_carlo_qc("monte_carlo_results.csv", "monte_carlo_qc_boxplot.png")
    plot_inference_time("inference_timings.csv", "inference_violin.png")
    print("[+] Generated Monte Carlo and Inference Analysis Plots.")


if __name__ == "__main__":
    main()
