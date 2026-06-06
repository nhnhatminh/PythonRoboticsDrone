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
DATA_DIR = os.path.join(DIR_CONFIG["results_trajectory"], "meta_control")


def generate_time_series_plots():
    print("[*] Generating DRL Meta-Control Time-Series Academic Figures...")

    for stress in [False, True]:
        scenario_file = "stress_telemetry.csv" if stress else "nominal_telemetry.csv"
        scenario_title = "Stress Test" if stress else "Nominal Flight"
        save_suffix = "stress" if stress else "nominal"

        data_path = os.path.join(DATA_DIR, scenario_file)
        if not os.path.exists(data_path):
            print(f"[WARNING] Telemetry data missing at: {data_path}. Skipping.")
            continue

        df = pd.read_csv(data_path)
        time = df["Time(s)"]

        # 1. Biểu đồ đáp ứng bám quỹ đạo độ cao thực tế đối chứng 4 bên
        plt.figure(figsize=(10, 5.5))
        plt.plot(time, df["Target_Z(m)"], "k--", label="Target Z", linewidth=1.5)
        plt.plot(time, df["PID_Z(m)"], label="Static PID", color="#E74C3C", linestyle=":", linewidth=1.8)
        plt.plot(time, df["FLC_Z(m)"], label="Static FLC", color="#2ECC71", linestyle="-.", linewidth=1.8)
        plt.plot(time, df["LQR_Z(m)"], label="Static LQR", color="#3498DB", linestyle="--", linewidth=1.5)
        plt.plot(time, df["Meta_Z(m)"], label="DRL Meta-Control (Proposed)", color="#8E44AD", linewidth=2.5)
        
        plt.title(f"Flight Tracking: {scenario_title}", fontsize=12, fontweight="bold")
        plt.xlabel("Time (s)", fontweight="bold")
        plt.ylabel("Altitude Z (m)", fontweight="bold")
        plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3)
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.savefig(os.path.join(TRACKING_DIR, f"{save_suffix}_tracking.png"), dpi=300, bbox_inches="tight")
        plt.close()

        # 2. Biểu đồ hội tụ sai số vị trí thực tế dải thời gian thực đối chứng 4 bên
        plt.figure(figsize=(10, 4.5))
        plt.plot(time, df["PID_Error(m)"], label="Static PID Error", color="#C0392B", linestyle=":", linewidth=1.5)
        plt.plot(time, df["FLC_Error(m)"], label="Static FLC Error", color="#27AE60", linestyle="-.", linewidth=1.5)
        plt.plot(time, df["LQR_Error(m)"], label="Static LQR Error", color="#2980B9", linestyle="--", linewidth=1.2)
        plt.plot(time, df["Meta_Error(m)"], label="DRL Meta-Control Error", color="#FA2A55", linewidth=2)
        plt.axhline(0, color="black", linestyle="-", alpha=0.3, linewidth=1)
        
        plt.title(f"Tracking Error: {scenario_title}", fontsize=12, fontweight="bold")
        plt.xlabel("Time (s)", fontweight="bold")
        plt.ylabel("Error (m)", fontweight="bold")
        plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.savefig(os.path.join(ERROR_DIR, f"{save_suffix}_error.png"), dpi=300, bbox_inches="tight")
        plt.close()

        # 3. Biểu đồ diện tích lũy tiến phân phối tỷ trọng trọng số điều phối giám sát (Meta-Weights)
        plt.figure(figsize=(10, 5))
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
        plt.title(f"Dynamic Blending Allocation: {scenario_title}", fontsize=12, fontweight="bold")
        plt.xlabel("Time (s)", fontweight="bold")
        plt.ylabel("Blending Weight Proportion (\u03c9)", fontweight="bold")
        plt.ylim(0, 1.0)
        plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3)
        plt.grid(True, linestyle="--", alpha=0.3)
        plt.savefig(os.path.join(WEIGHTS_DIR, f"{save_suffix}_weights_blending.png"), dpi=300, bbox_inches="tight")
        plt.close()

    print("[OK] Time-series plots exported successfully.")


def generate_statistical_plots():
    print("[*] Generating DRL Meta-Control Statistical Analysis Figures...")

    trajectory_dir = os.path.join(DIR_CONFIG["results_trajectory"], "meta_control")
    mc_path = os.path.join(trajectory_dir, "monte_carlo_results.csv")
    latency_path = os.path.join(trajectory_dir, "inference_timings.csv")

    if os.path.exists(mc_path):
        df_mc = pd.read_csv(mc_path)

        # 1. Biểu đồ hộp Boxplot kiểm chứng độ bền vững phân phối vị trí hình học (RMSE)
        plt.figure(figsize=(8, 5.5))
        df_rmse = df_mc.melt(id_vars=["Seed"], value_vars=["PID_RMSE", "FLC_RMSE", "LQR_RMSE", "Meta_RMSE"], var_name="Architecture", value_name="RMSE")
        df_rmse["Architecture"] = df_rmse["Architecture"].replace({
            "PID_RMSE": "Static PID", "FLC_RMSE": "Static FLC", "LQR_RMSE": "Static LQR", "Meta_RMSE": "DRL Meta-Control"
        })
        sns.boxplot(x="Architecture", y="RMSE", data=df_rmse, palette=["#F1948A", "#A9DFBF", "#AED6F1", "#D7BDE2"], width=0.3)
        plt.yscale("log")
        plt.ylabel("Global RMSE (m) [Log Scale]", fontweight="bold")
        plt.xlabel("Control Architecture Mode", fontweight="bold")
        plt.title("Monte Carlo Analysis: Global RMSE (100 Seeds)", fontsize=12, fontweight="bold")
        plt.grid(True, which="both", linestyle="--", alpha=0.3)
        plt.savefig(os.path.join(ANALYSIS_DIR, "monte_carlo_boxplot.png"), dpi=300, bbox_inches="tight")
        plt.close()

        # 2. Biểu đồ hộp Boxplot kiểm chứng độ tối ưu hóa tích lũy điểm chất lượng QC
        plt.figure(figsize=(8, 5.5))
        df_qc = df_mc.melt(id_vars=["Seed"], value_vars=["PID_QC", "FLC_QC", "LQR_QC", "Meta_QC"], var_name="Architecture", value_name="QC")
        df_qc["Architecture"] = df_qc["Architecture"].replace({
            "PID_QC": "Static PID", "FLC_QC": "Static FLC", "LQR_QC": "Static LQR", "Meta_QC": "DRL Meta-Control"
        })
        sns.boxplot(x="Architecture", y="QC", data=df_qc, palette=["#F1948A", "#A9DFBF", "#AED6F1", "#FCF3CF"], width=0.3)
        plt.ylabel("Cumulative Episode QC Points", fontweight="bold")
        plt.xlabel("Control Architecture Mode", fontweight="bold")
        plt.title("Monte Carlo Analysis: Cumulative QC (100 Seeds)", fontsize=12, fontweight="bold")
        plt.grid(True, linestyle="--", alpha=0.3)
        plt.savefig(os.path.join(ANALYSIS_DIR, "monte_carlo_qc_boxplot.png"), dpi=300, bbox_inches="tight")
        plt.close()

    # 3. Biểu đồ vĩ cầm Violin phân phối độ trễ tính toán thời gian thực của mạng giám sát SAC
    if os.path.exists(latency_path):
        df_latency = pd.read_csv(latency_path)
        plt.figure(figsize=(6, 5))
        sns.violinplot(y="Inference_Time_ms", data=df_latency, color="#5DADE2", inner="quartile", cut=0)
        plt.ylabel("Inference Time per Step (ms)", fontweight="bold")
        plt.title("Inference Latency Density Profile (SAC)", fontsize=12, fontweight="bold")
        plt.grid(True, linestyle="--", alpha=0.3)
        plt.savefig(os.path.join(ANALYSIS_DIR, "inference_violin.png"), dpi=300, bbox_inches="tight")
        plt.close()


def main():
    print("=" * 70)
    print(" EXECUTING ACADEMIC PLOTTING PIPELINE FOR DRL META-CONTROL ")
    print("=" * 70)
    generate_time_series_plots()
    generate_statistical_plots()
    print("[SUCCESS] All structured figures for DRL Meta-Control generated successfully.")


if __name__ == "__main__":
    main()