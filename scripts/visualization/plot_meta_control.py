import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Khối liên kết đường dẫn hệ thống về thư mục gốc dự án
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

from config import DIR_CONFIG

# Khối quy hoạch hạ tầng lưu trữ đồ họa học thuật cho hệ thống DRL Meta-Control
BASE_FIGURES_DIR = os.path.join(DIR_CONFIG["results_figures"], "meta_control")
TRACKING_DIR = os.path.join(BASE_FIGURES_DIR, "tracking")
ERROR_DIR = os.path.join(BASE_FIGURES_DIR, "error")
WEIGHTS_DIR = os.path.join(BASE_FIGURES_DIR, "weights")
ANALYSIS_DIR = os.path.join(BASE_FIGURES_DIR, "analysis")

for path in [TRACKING_DIR, ERROR_DIR, WEIGHTS_DIR, ANALYSIS_DIR]:
    os.makedirs(path, exist_ok=True)


def generate_time_series_plots():
    # Khối đồ họa chuỗi thời gian: Trajectory, Error, Weights Blending, QC Evolution
    print("[*] Generating DRL Meta-Control Time-Series Academic Figures...")

    for stress in [False, True]:
        scenario_file = "stress_true.csv" if stress else "stress_false.csv"
        scenario_title = "Extreme Storm" if stress else "Calm Weather"
        save_suffix = "stress" if stress else "nominal"

        data_path = os.path.join(
            DIR_CONFIG["results_trajectory"], "meta_control", scenario_file
        )
        if not os.path.exists(data_path):
            print(f"[WARNING] Telemetry data missing at: {data_path}. Skipping.")
            continue

        df = pd.read_csv(data_path)
        time = df["Time(s)"]

        # 1. Biểu đồ đáp ứng bám quỹ đạo độ cao thực tế đối chứng 4 bên
        plt.figure(figsize=(11, 5))
        plt.plot(time, df["Target_Z(m)"], "k--", label="Target Altitude", linewidth=2)
        plt.plot(
            time,
            df["PID_Z(m)"],
            label="Static PID",
            color="#E74C3C",
            linestyle=":",
            linewidth=2,
        )
        plt.plot(
            time,
            df["FLC_Z(m)"],
            label="Static FLC",
            color="#2ECC71",
            linestyle="-.",
            linewidth=2,
        )
        plt.plot(
            time,
            df["LQR_Z(m)"],
            label="Static LQR",
            color="#3498DB",
            linestyle="--",
            linewidth=1.5,
        )
        plt.plot(
            time,
            df["Meta_Z(m)"],
            label="DRL Meta-Control (Proposed)",
            color="#8E44AD",
            linewidth=2.5,
        )
        plt.title(
            f"Multi-Agent Trajectory Tracking Response under Non-linear Dynamics\nFramework: DRL Meta-Control | Scenario: {scenario_title}",
            fontsize=12,
            fontweight="bold",
        )
        plt.xlabel("Time (s)", fontweight="bold")
        plt.ylabel("Altitude Z (m)", fontweight="bold")
        plt.legend(loc="upper right")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.savefig(
            os.path.join(TRACKING_DIR, f"{save_suffix}_tracking.png"),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

        # 2. Biểu đồ hội tụ sai số vị trí thực tế dải thời gian thực đối chứng 4 bên
        plt.figure(figsize=(11, 5))
        plt.plot(
            time,
            df["PID_Error(m)"],
            label="Static PID Error",
            color="#C0392B",
            linestyle=":",
            linewidth=2,
        )
        plt.plot(
            time,
            df["FLC_Error(m)"],
            label="Static FLC Error",
            color="#27AE60",
            linestyle="-.",
            linewidth=2,
        )
        plt.plot(
            time,
            df["LQR_Error(m)"],
            label="Static LQR Error",
            color="#2980B9",
            linestyle="--",
            linewidth=1.5,
        )
        plt.plot(
            time,
            df["Meta_Error(m)"],
            label="DRL Meta-Control Error",
            color="#F39C12",
            linewidth=2,
        )
        plt.axhline(0, color="black", linestyle="-", alpha=0.4, linewidth=1)
        plt.title(
            f"Tracking Error Convergence Profile Comparison\nFramework: DRL Meta-Control | Scenario: {scenario_title}",
            fontsize=12,
            fontweight="bold",
        )
        plt.xlabel("Time (s)", fontweight="bold")
        plt.ylabel("Error (m)", fontweight="bold")
        plt.legend(loc="upper right")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.savefig(
            os.path.join(ERROR_DIR, f"{save_suffix}_error.png"),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

        # 3. Biểu đồ diện tích lũy tiến phân phối tỷ trọng trọng số điều phối giám sát (Meta-Weights)
        plt.figure(figsize=(11, 5))
        plt.stackplot(
            time,
            df["Meta_W_PID"],
            df["Meta_W_FLC"],
            df["Meta_W_LQR"],
            labels=[
                "Static PID Weight Allocation",
                "Static FLC Weight Allocation",
                "Static LQR Weight Allocation",
            ],
            colors=["#F1948A", "#A9DFBF", "#AED6F1"],
            alpha=0.85,
        )
        plt.title(
            f"Dynamic Soft Blending Allocation Profile (Supervisory Weighting Over Time)\nFramework: DRL Meta-Control | Scenario: {scenario_title}",
            fontsize=12,
            fontweight="bold",
        )
        plt.xlabel("Time (s)", fontweight="bold")
        plt.ylabel("Blending Weight Proportion (\u03c9)", fontweight="bold")
        plt.ylim(0, 1.0)
        plt.legend(loc="lower left")
        plt.grid(True, linestyle="--", alpha=0.4)
        plt.savefig(
            os.path.join(WEIGHTS_DIR, f"{save_suffix}_weights_blending.png"),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

        # 4. Biểu đồ tiến hóa chi phí chất lượng QC tức thời từng nhịp thời gian thực
        plt.figure(figsize=(11, 5))
        plt.plot(
            time,
            df["PID_QC"],
            label="Static PID QC Score",
            color="#C0392B",
            linestyle=":",
            linewidth=1.5,
        )
        plt.plot(
            time,
            df["FLC_QC"],
            label="Static FLC QC Score",
            color="#27AE60",
            linestyle="-.",
            linewidth=1.5,
        )
        plt.plot(
            time,
            df["LQR_QC"],
            label="Static LQR QC Score",
            color="#2980B9",
            linestyle="--",
            linewidth=1.2,
        )
        plt.plot(
            time,
            df["Meta_QC"],
            label="DRL Meta-Control QC Score (Proposed)",
            color="#2ECC71",
            linewidth=2.5,
        )
        plt.title(
            f"Runtime Quality Cost (QC) Optimization Profile Comparison\nFramework: DRL Meta-Control | Scenario: {scenario_title}",
            fontsize=12,
            fontweight="bold",
        )
        plt.xlabel("Time (s)", fontweight="bold")
        plt.ylabel("Step Reward (QC Score)", fontweight="bold")
        plt.legend(loc="lower right")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.savefig(
            os.path.join(BASE_FIGURES_DIR, f"{save_suffix}_qc_evolution.png"),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

    print("[OK] Time-series plots exported successfully.")


def generate_statistical_plots():
    # Khối đồ họa thống kê vĩ mô: Monte Carlo RMSE, Monte Carlo QC, Inference Latency
    print("[*] Generating DRL Meta-Control Statistical Analysis Figures...")

    trajectory_dir = os.path.join(DIR_CONFIG["results_trajectory"], "meta_control")
    mc_path = os.path.join(trajectory_dir, "monte_carlo_results.csv")
    latency_path = os.path.join(trajectory_dir, "inference_timings.csv")

    # 1. Biểu đồ hộp Boxplot kiểm chứng độ bền vững phân phối vị trí hình học (RMSE) qua 100 Seeds
    if os.path.exists(mc_path):
        df_mc = pd.read_csv(mc_path)

        plt.figure(figsize=(9, 6))
        df_rmse = df_mc.melt(
            id_vars=["Seed"],
            value_vars=["PID_RMSE", "FLC_RMSE", "LQR_RMSE", "Meta_RMSE"],
            var_name="Architecture",
            value_name="RMSE",
        )
        df_rmse["Architecture"] = df_rmse["Architecture"].replace(
            {
                "PID_RMSE": "Static PID",
                "FLC_RMSE": "Static FLC",
                "LQR_RMSE": "Static LQR",
                "Meta_RMSE": "DRL Meta-Control",
            }
        )
        sns.boxplot(
            x="Architecture",
            y="RMSE",
            hue="Architecture",
            data=df_rmse,
            palette=["#F1948A", "#A9DFBF", "#AED6F1", "#D7BDE2"],
            width=0.4,
            legend=False,
        )
        plt.yscale("log")
        plt.title(
            "Monte Carlo Analysis: Global RMSE Robustness Verification (100 Seeds)\nFramework: DRL Meta-Control | Target: 10m Altitude Step Request",
            fontsize=11,
            fontweight="bold",
        )
        plt.ylabel("Global RMSE (m) [Log Scale]", fontweight="bold")
        plt.xlabel("Control Architecture Mode", fontweight="bold")
        plt.grid(True, which="both", linestyle="--", alpha=0.5)
        save_path = os.path.join(ANALYSIS_DIR, "monte_carlo_boxplot.png")
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"    -> Exported: {save_path}")

        # 2. Biểu đồ hộp Boxplot kiểm chứng độ tối ưu hóa tích lũy điểm chất lượng QC qua 100 Seeds
        plt.figure(figsize=(9, 6))
        df_qc = df_mc.melt(
            id_vars=["Seed"],
            value_vars=["PID_QC", "FLC_QC", "LQR_QC", "Meta_QC"],
            var_name="Architecture",
            value_name="QC",
        )
        df_qc["Architecture"] = df_qc["Architecture"].replace(
            {
                "PID_QC": "Static PID",
                "FLC_QC": "Static FLC",
                "LQR_QC": "Static LQR",
                "Meta_QC": "DRL Meta-Control",
            }
        )
        sns.boxplot(
            x="Architecture",
            y="QC",
            hue="Architecture",
            data=df_qc,
            palette=["#F1948A", "#A9DFBF", "#AED6F1", "#FCF3CF"],
            width=0.4,
            legend=False,
        )
        plt.title(
            "Monte Carlo Analysis: Optimality Verification via Cumulative QC (100 Seeds)\nFramework: DRL Meta-Control | Target: 10m Altitude Step Request",
            fontsize=11,
            fontweight="bold",
        )
        plt.ylabel("Cumulative Episode QC Points", fontweight="bold")
        plt.xlabel("Control Architecture Mode", fontweight="bold")
        plt.grid(True, linestyle="--", alpha=0.5)
        save_path = os.path.join(ANALYSIS_DIR, "monte_carlo_qc_boxplot.png")
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"    -> Exported: {save_path}")

    # 3. Biểu đồ vĩ cầm Violin phân phối độ trễ tính toán thời gian thực của mạng giám sát SAC
    if os.path.exists(latency_path):
        df_latency = pd.read_csv(latency_path)
        plt.figure(figsize=(7, 6))
        sns.violinplot(
            y="Inference_Time_ms",
            data=df_latency,
            color="#5DADE2",
            inner="quartile",
            cut=0,
        )
        plt.title(
            "Neural Network Inference Latency Distribution\nFramework: DRL Meta-Control | Core Algorithm: Continuous SAC Supervisor",
            fontsize=11,
            fontweight="bold",
        )
        plt.ylabel("Inference Time per Step (ms)", fontweight="bold")
        plt.grid(True, linestyle="--", alpha=0.5)
        save_path = os.path.join(ANALYSIS_DIR, "inference_violin.png")
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"    -> Exported: {save_path}")


def main():
    print("=" * 70)
    print(" EXECUTING ACADEMIC PLOTTING PIPELINE FOR DRL META-CONTROL ")
    print("=" * 70)
    generate_time_series_plots()
    generate_statistical_plots()
    print(
        "[SUCCESS] All structured figures for DRL Meta-Control generated successfully."
    )


if __name__ == "__main__":
    main()
