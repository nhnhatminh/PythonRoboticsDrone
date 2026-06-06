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
    print("[*] Generating DRL EKF Time-Series Academic Figures...")

    for stress in [False, True]:
        scenario_file = "stress_telemetry.csv" if stress else "nominal_telemetry.csv"
        scenario_title = "Stress Test" if stress else "Nominal Flight"
        save_suffix = "stress" if stress else "nominal"

        data_path = os.path.join(DIR_CONFIG["results_trajectory"], "drl_ekf", scenario_file)
        if not os.path.exists(data_path):
            print(f"[WARNING] Telemetry data missing at: {data_path}. Skipping.")
            continue

        df = pd.read_csv(data_path)
        time = df["Time(s)"]

        # 1. Đồ thị Performance bám quỹ đạo độ cao thực tế (Ground Truth Tracking)
        plt.figure(figsize=(10, 5.5))
        plt.plot(time, df["Target_Z(m)"], "k--", label="Target Z", linewidth=1.5)
        plt.plot(time, df["Base_Z(m)"], label="Static EKF (Baseline)", color="#C0392B", linestyle=":", linewidth=2)
        plt.plot(time, df["DRL_Z(m)"], label="DRL EKF (Proposed)", color="#2980B9", linewidth=2)
        
        plt.title(f"Flight Tracking: {scenario_title}", fontsize=12, fontweight="bold")
        plt.xlabel("Time (s)", fontweight="bold")
        plt.ylabel("True Altitude Z (m)", fontweight="bold")
        plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3)
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.savefig(os.path.join(TRACKING_DIR, f"{save_suffix}_tracking.png"), dpi=300, bbox_inches="tight")
        plt.close()

        # 2. Đồ thị Hội tụ sai số vị trí thực tế dải thời gian thực
        plt.figure(figsize=(10, 4.5))
        plt.plot(time, df["Base_Error(m)"], label="Static EKF Error", color="#C0392B", linestyle=":", alpha=0.7)
        plt.plot(time, df["DRL_Error(m)"], label="DRL EKF Error", color="#8E44AD", linewidth=2)
        plt.axhline(0, color="black", linestyle="-", alpha=0.3, linewidth=1)
        
        plt.title(f"Tracking Error: {scenario_title}", fontsize=12, fontweight="bold")
        plt.xlabel("Time (s)", fontweight="bold")
        plt.ylabel("Error (m)", fontweight="bold")
        plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.savefig(os.path.join(ERROR_DIR, f"{save_suffix}_error.png"), dpi=300, bbox_inches="tight")
        plt.close()

        # 3. Đồ thị Đánh giá độ bất định của bộ lọc qua vết ma trận hiệp phương sai tr(P)
        plt.figure(figsize=(10, 4.5))
        plt.plot(time, df["Base_Trace_P"], label="Static EKF tr(P)", color="#7F8C8D", linestyle="--")
        plt.plot(time, df["DRL_Trace_P"], label="DRL EKF tr(P)", color="#27AE60", linewidth=2)
        
        plt.title(f"Filter Uncertainty Evaluation: {scenario_title}", fontsize=12, fontweight="bold")
        plt.xlabel("Time (s)", fontweight="bold")
        plt.ylabel("Trace(P) Value", fontweight="bold")
        plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.savefig(os.path.join(ANALYSIS_DIR, f"{save_suffix}_covariance_trace.png"), dpi=300, bbox_inches="tight")
        plt.close()

        # 4. Đồ thị Cơ chế đồng chỉnh ma trận hiệp phương sai thích nghi online
        plt.figure(figsize=(10, 5))
        plt.plot(time, df["DRL_Q_Scale"], label="Q Matrix Scaling (Process Noise)", color="#2980B9", linewidth=1.8)
        plt.plot(time, df["DRL_R_Scale"], label="R Matrix Scaling (Measurement Noise)", color="#D35400", linewidth=1.8)
        
        plt.title(f"Adaptive Scales: {scenario_title}", fontsize=12, fontweight="bold")
        plt.xlabel("Time (s)", fontweight="bold")
        plt.ylabel("Adaptive Scaling Factor Value", fontweight="bold")
        plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.savefig(os.path.join(GAINS_DIR, f"{save_suffix}_gains.png"), dpi=300, bbox_inches="tight")
        plt.close()

        # 5. Đồ thị Tiến hóa điểm số QC tức thời từng bước thời gian
        plt.figure(figsize=(10, 4.5))
        plt.plot(time, df["Base_QC"], label="Static EKF QC Score", color="#C0392B", alpha=0.6, linestyle=":")
        plt.plot(time, df["DRL_QC"], label="DRL EKF QC Score (Proposed)", color="#2ECC71", linewidth=2)
        
        plt.title(f"Runtime QC Evolution: {scenario_title}", fontsize=12, fontweight="bold")
        plt.xlabel("Time (s)", fontweight="bold")
        plt.ylabel("Step Reward (QC Score)", fontweight="bold")
        plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.savefig(os.path.join(ANALYSIS_DIR, f"{save_suffix}_qc_evolution.png"), dpi=300, bbox_inches="tight")
        plt.close()

    print("[OK] Time-series plots exported.")


def generate_statistical_plots():
    print("[*] Generating DRL EKF Statistical Analysis Figures...")

    trajectory_dir = os.path.join(DIR_CONFIG["results_trajectory"], "drl_ekf")
    mc_path = os.path.join(trajectory_dir, "monte_carlo_results.csv")
    latency_path = os.path.join(trajectory_dir, "inference_timings.csv")

    if os.path.exists(mc_path):
        df_mc = pd.read_csv(mc_path)

        # 1. Boxplot RMSE
        plt.figure(figsize=(7, 5.5))
        df_rmse = df_mc.melt(id_vars=["Seed"], value_vars=["Base_RMSE", "DRL_Warm_RMSE"], var_name="Estimator", value_name="RMSE")
        df_rmse["Estimator"] = df_rmse["Estimator"].replace({"Base_RMSE": "Static EKF", "DRL_Warm_RMSE": "DRL EKF (Proposed)"})
        sns.boxplot(x="Estimator", y="RMSE", data=df_rmse, palette=["#A2D9CE", "#F5CBA7"], width=0.3)
        plt.yscale("log")
        plt.ylabel("Global RMSE (m) [Log Scale]", fontweight="bold")
        plt.xlabel("Estimation Architecture", fontweight="bold")
        plt.title("Monte Carlo Analysis: Global RMSE (100 Seeds)", fontsize=12, fontweight="bold")
        plt.grid(True, which="both", linestyle="--", alpha=0.3)
        plt.savefig(os.path.join(ANALYSIS_DIR, "monte_carlo_boxplot.png"), dpi=300, bbox_inches="tight")
        plt.close()

        # 2. Boxplot QC
        plt.figure(figsize=(7, 5.5))
        df_qc = df_mc.melt(id_vars=["Seed"], value_vars=["Base_QC", "DRL_Warm_QC"], var_name="Estimator", value_name="QC")
        df_qc["Estimator"] = df_qc["Estimator"].replace({"Base_QC": "Static EKF", "DRL_Warm_QC": "DRL EKF (Proposed)"})
        sns.boxplot(x="Estimator", y="QC", data=df_qc, palette=["#A2D9CE", "#FCF3CF"], width=0.3)
        plt.ylabel("Cumulative Episode QC Points", fontweight="bold")
        plt.xlabel("Estimation Architecture", fontweight="bold")
        plt.title("Monte Carlo Analysis: Cumulative QC (100 Seeds)", fontsize=12, fontweight="bold")
        plt.grid(True, linestyle="--", alpha=0.3)
        plt.savefig(os.path.join(ANALYSIS_DIR, "monte_carlo_qc_boxplot.png"), dpi=300, bbox_inches="tight")
        plt.close()

    # 3. Đồ thị vĩ cầm Violin phân phối xung nhịp thời gian thực của mạng SAC
    if os.path.exists(latency_path):
        df_latency = pd.read_csv(latency_path)
        plt.figure(figsize=(6, 5))
        sns.violinplot(y="Inference_Time_ms", data=df_latency, color="#5DADE2", inner="quartile", cut=0)
        plt.ylabel("Inference Latency Time (ms)", fontweight="bold")
        plt.title("Inference Latency Density Profile (SAC)", fontsize=12, fontweight="bold")
        plt.grid(True, linestyle="--", alpha=0.3)
        plt.savefig(os.path.join(ANALYSIS_DIR, "inference_violin.png"), dpi=300, bbox_inches="tight")
        plt.close()


def main():
    print("=" * 70)
    print(" EXECUTING ACADEMIC PLOTTING PIPELINE FOR DRL EKF ")
    print("=" * 70)
    generate_time_series_plots()
    generate_statistical_plots()
    print("[SUCCESS] All structured figures for DRL EKF generated successfully.")


if __name__ == "__main__":
    main()