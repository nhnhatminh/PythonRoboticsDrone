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

# Khối quy hoạch hạ tầng lưu trữ đồ họa học thuật cho hệ thống DRL EKF
BASE_FIGURES_DIR = os.path.join(DIR_CONFIG["results_figures"], "drl_ekf")
TRACKING_DIR = os.path.join(BASE_FIGURES_DIR, "tracking")
ERROR_DIR = os.path.join(BASE_FIGURES_DIR, "error")
GAINS_DIR = os.path.join(BASE_FIGURES_DIR, "gains")
ANALYSIS_DIR = os.path.join(BASE_FIGURES_DIR, "analysis")

for path in [TRACKING_DIR, ERROR_DIR, GAINS_DIR, ANALYSIS_DIR]:
    os.makedirs(path, exist_ok=True)


def generate_time_series_plots():
    # Khối đồ họa chuỗi thời gian: Trajectory, Error, Covariance Trace, Adaptation, QC Evolution
    print("[*] Generating DRL EKF Time-Series Academic Figures...")

    for stress in [False, True]:
        scenario_file = "stress_true.csv" if stress else "stress_false.csv"
        scenario_title = "Extreme Storm" if stress else "Calm Weather"
        save_suffix = "stress" if stress else "nominal"

        data_path = os.path.join(
            DIR_CONFIG["results_trajectory"], "drl_ekf", scenario_file
        )
        if not os.path.exists(data_path):
            print(f"[WARNING] Telemetry data missing at: {data_path}. Skipping.")
            continue

        df = pd.read_csv(data_path)
        time = df["Time(s)"]

        # 1. Đồ thị Performance bám quỹ đạo độ cao thực tế (Ground Truth Tracking)
        plt.figure(figsize=(11, 5))
        plt.plot(time, df["Target_Z(m)"], "k--", label="Target Altitude", linewidth=2)
        plt.plot(
            time,
            df["Base_Z(m)"],
            label="Static EKF (Baseline)",
            color="#E74C3C",
            linestyle=":",
            linewidth=2,
        )
        plt.plot(
            time,
            df["DRL_Z(m)"],
            label="DRL EKF (Proposed)",
            color="#8E44AD",
            linewidth=2.5,
        )
        plt.title(
            f"Ground Truth Trajectory Tracking Performance under Non-linear Drag\nEstimation Framework: DRL EKF | Scenario: {scenario_title}",
            fontsize=12,
            fontweight="bold",
        )
        plt.xlabel("Time (s)", fontweight="bold")
        plt.ylabel("True Altitude Z (m)", fontweight="bold")
        plt.legend(loc="upper right")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.savefig(
            os.path.join(TRACKING_DIR, f"{save_suffix}_tracking.png"),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

        # 2. Đồ thị Hội tụ sai số vị trí thực tế dải thời gian thực
        plt.figure(figsize=(11, 5))
        plt.plot(
            time,
            df["Base_Error(m)"],
            label="Static EKF Error",
            color="#C0392B",
            linestyle=":",
            linewidth=2,
        )
        plt.plot(
            time,
            df["DRL_Error(m)"],
            label="DRL EKF Error",
            color="#F39C12",
            linewidth=2,
        )
        plt.axhline(0, color="black", linestyle="-", alpha=0.4, linewidth=1)
        plt.title(
            f"True State Tracking Error Convergence Profile\nEstimation Framework: DRL EKF | Scenario: {scenario_title}",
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

        # 3. Đồ thị Đánh giá độ bất định của bộ lọc qua vết ma trận hiệp phương sai tr(P)
        plt.figure(figsize=(11, 5))
        plt.plot(
            time,
            df["Base_Trace_P"],
            label="Static EKF tr(P)",
            color="#7F8C8D",
            linestyle="--",
            linewidth=2,
        )
        plt.plot(
            time,
            df["DRL_Trace_P"],
            label="DRL EKF tr(P)",
            color="#27AE60",
            linewidth=2.5,
        )
        plt.title(
            f"Filter Uncertainty Evaluation via Matrix Covariance Trace\nEstimation Framework: DRL EKF | Scenario: {scenario_title}",
            fontsize=12,
            fontweight="bold",
        )
        plt.xlabel("Time (s)", fontweight="bold")
        plt.ylabel("Trace(P) Value", fontweight="bold")
        plt.legend(loc="upper right")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.savefig(
            os.path.join(ANALYSIS_DIR, f"{save_suffix}_covariance_trace.png"),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

        # 4. Đồ thị Cơ chế đồng chỉnh ma trận hiệp phương sai thích nghi online
        plt.figure(figsize=(11, 5))
        plt.plot(
            time,
            df["DRL_Q_Scale"],
            label="Q Matrix Scaling Factor (Process Noise)",
            color="#2980B9",
            linewidth=2,
        )
        plt.plot(
            time,
            df["DRL_R_Scale"],
            label="R Matrix Scaling Factor (Measurement Noise)",
            color="#D35400",
            linewidth=2,
        )
        plt.title(
            f"Meta-Estimator Dynamic Covariance Scaling Adaptation Profile\nEstimation Framework: DRL EKF | Scenario: {scenario_title}",
            fontsize=12,
            fontweight="bold",
        )
        plt.xlabel("Time (s)", fontweight="bold")
        plt.ylabel("Scaling Factor Value", fontweight="bold")
        plt.legend(loc="upper right")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.savefig(
            os.path.join(GAINS_DIR, f"{save_suffix}_gains.png"),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

        # 5. Đồ thị Tiến hóa điểm số QC tức thời từng bước thời gian
        plt.figure(figsize=(11, 5))
        plt.plot(
            time,
            df["Base_QC"],
            label="Static EKF QC Step Reward",
            color="#1ABC9C",
            linestyle=":",
            linewidth=2,
        )
        plt.plot(
            time,
            df["DRL_QC"],
            label="DRL EKF QC Step Reward (Proposed)",
            color="#2ECC71",
            linewidth=2.5,
        )
        plt.title(
            f"Runtime Quality Cost (QC) Optimization Profile\nEstimation Framework: DRL EKF | Scenario: {scenario_title}",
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

    print("[OK] Time-series plots exported.")


def generate_statistical_plots():
    # Khối đồ họa thống kê vĩ mô: Monte Carlo RMSE, Monte Carlo QC, Inference Latency
    print("[*] Generating DRL EKF Statistical Analysis Figures...")

    trajectory_dir = os.path.join(DIR_CONFIG["results_trajectory"], "drl_ekf")
    mc_path = os.path.join(trajectory_dir, "monte_carlo_results.csv")
    latency_path = os.path.join(trajectory_dir, "inference_timings.csv")

    # 1. Đồ thị hộp Boxplot kiểm chứng độ bền vững hình học (RMSE Ground Truth) qua 100 Seeds
    if os.path.exists(mc_path):
        df_mc = pd.read_csv(mc_path)

        plt.figure(figsize=(8, 6))
        df_rmse = df_mc.melt(
            id_vars=["Seed"],
            value_vars=["Base_RMSE", "DRL_Warm_RMSE"],
            var_name="Estimator",
            value_name="RMSE",
        )
        df_rmse["Estimator"] = df_rmse["Estimator"].replace(
            {
                "Base_RMSE": "Static EKF (Baseline)",
                "DRL_Warm_RMSE": "DRL EKF (Proposed)",
            }
        )
        sns.boxplot(
            x="Estimator",
            y="RMSE",
            hue="Estimator",
            data=df_rmse,
            palette=["#A2D9CE", "#F5CBA7"],
            width=0.4,
            legend=False,
        )
        plt.yscale("log")
        plt.title(
            "Monte Carlo Analysis: Ground Truth RMSE Robustness Profile (100 Seeds)\nEstimation Framework: DRL EKF | Target: 10m Altitude Step Request",
            fontsize=11,
            fontweight="bold",
        )
        plt.ylabel("Global RMSE (m) [Log Scale]", fontweight="bold")
        plt.xlabel("Estimation Architecture", fontweight="bold")
        plt.grid(True, which="both", linestyle="--", alpha=0.5)
        save_path = os.path.join(ANALYSIS_DIR, "monte_carlo_boxplot.png")
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"    -> Exported: {save_path}")

        # 2. Đồ thị hộp Boxplot kiểm chứng độ tối ưu điểm thưởng (Cumulative QC) qua 100 Seeds
        plt.figure(figsize=(8, 6))
        df_qc = df_mc.melt(
            id_vars=["Seed"],
            value_vars=["Base_QC", "DRL_Warm_QC"],
            var_name="Estimator",
            value_name="QC",
        )
        df_qc["Estimator"] = df_qc["Estimator"].replace(
            {"Base_QC": "Static EKF (Baseline)", "DRL_Warm_QC": "DRL EKF (Proposed)"}
        )
        sns.boxplot(
            x="Estimator",
            y="QC",
            hue="Estimator",
            data=df_qc,
            palette=["#A2D9CE", "#FCF3CF"],
            width=0.4,
            legend=False,
        )
        plt.title(
            "Monte Carlo Analysis: Optimality Verification via Cumulative QC (100 Seeds)\nEstimation Framework: DRL EKF | Target: 10m Altitude Step Request",
            fontsize=11,
            fontweight="bold",
        )
        plt.ylabel("Cumulative Episode QC Points", fontweight="bold")
        plt.xlabel("Estimation Architecture", fontweight="bold")
        plt.grid(True, linestyle="--", alpha=0.5)
        save_path = os.path.join(ANALYSIS_DIR, "monte_carlo_qc_boxplot.png")
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"    -> Exported: {save_path}")

    # 3. Đồ thị vĩ cầm Violin phân phối xung nhịp thời gian thực của mạng SAC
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
            "Neural Network Inference Latency Distribution\nEstimation Framework: DRL EKF | Core Algorithm: Continuous SAC",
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
    print(" EXECUTING ACADEMIC PLOTTING PIPELINE FOR DRL EKF ")
    print("=" * 70)
    generate_time_series_plots()
    generate_statistical_plots()
    print("[SUCCESS] All structured figures for DRL EKF generated successfully.")


if __name__ == "__main__":
    main()
