import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import ScalarFormatter

# Connect project paths to configuration files
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

from config import DIR_CONFIG

BASE_FIGURES_DIR = os.path.join(DIR_CONFIG["results_figures"], "morl_control")
TRACKING_DIR = os.path.join(BASE_FIGURES_DIR, "tracking")
ANALYSIS_DIR = os.path.join(BASE_FIGURES_DIR, "analysis")

for path in [TRACKING_DIR, ANALYSIS_DIR]:
    os.makedirs(path, exist_ok=True)
DATA_DIR = os.path.join(DIR_CONFIG["results_trajectory"], "morl_control")


def generate_pareto_surface_plot():
    # Khối đồ họa 3D hiển thị không gian nghiệm mặt cong tối ưu Pareto vĩ mô
    print("[*] Plotting 3D Pareto Frontier Surface...")
    data_path = os.path.join(DATA_DIR, "pareto_front_data.csv")
    if not os.path.exists(data_path):
        return

    df = pd.read_csv(data_path)
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    sc = ax.scatter(
        df["RMSE"], df["Energy_Metric"], df["Chattering_Metric"], 
        c=df["Omega_P"], cmap="plasma", s=55, alpha=0.85, edgecolors='w', linewidths=0.5
    )
    
    ax.set_title("3D Pareto Frontier: MODRL", fontsize=12, fontweight="bold")
    ax.set_xlabel("Tracking RMSE (m)", fontweight="bold")
    ax.set_ylabel("Control Effort [Mean(u^2)]", fontweight="bold")
    ax.set_zlabel("Actuator Chattering [Mean(du^2)]", fontweight="bold")
    
    cbar = fig.colorbar(sc, ax=ax, shrink=0.5, pad=0.1)
    cbar.set_label("Tracking Accuracy Weight Preference (\u03c9_P)", fontweight="bold")
    
    plt.savefig(os.path.join(ANALYSIS_DIR, "pareto_front_3d.png"), dpi=300, bbox_inches="tight")
    plt.close()


def generate_preference_conditioned_plots():
    # Khối đồ họa chuỗi thời gian phân rã độc lập từng đường line ưu tiên Pareto
    print("[*] Generating Preference Conditioning Time-Series Figures...")
    
    for stress in [False, True]:
        suffix = "stress" if stress else "nominal"
        scenario_title = "Stress Test" if stress else "Nominal Flight"

        files = {
            f"{suffix}_priority_precision.csv": ("Max Precision Preference", "#8E44AD", "-", "precision"),
            f"{suffix}_priority_energy.csv": ("Max Energy Saving Preference", "#27AE60", "--", "energy"),
            f"{suffix}_priority_smoothness.csv": ("Max Smoothness Preference", "#D35400", "-.", "smoothness"),
            f"{suffix}_balanced.csv": ("Balanced Trade-off Profile", "#2980B9", ":", "balanced")
        }

        for filename, (label, color, linestyle, key) in files.items():
            p_path = os.path.join(DATA_DIR, filename)
            if not os.path.exists(p_path):
                continue
            df = pd.read_csv(p_path)
            time = df["Time(s)"]

            # 1. Tách rời biểu đồ bám quỹ đạo độ cao Z thành từng ảnh riêng biệt
            plt.figure(figsize=(10, 5.5))
            plt.plot(time, df["Target_Z(m)"], "k--", label="Target Z", linewidth=1.5)
            plt.plot(time, df["Z(m)"], label=label, color=color, linestyle=linestyle, linewidth=2)

            plt.title(f"Flight Tracking: {scenario_title} ({key.capitalize()})", fontsize=12, fontweight="bold")
            plt.xlabel("Time (s)", fontweight="bold")
            plt.ylabel("Altitude Z (m)", fontweight="bold")
            
            # Đẩy hộp chú thích xuống đáy trục hoành tránh đè đường line hình học
            plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
            plt.grid(True, linestyle="--", alpha=0.5)
            plt.savefig(os.path.join(TRACKING_DIR, f"{suffix}_tracking_{key}.png"), dpi=300, bbox_inches="tight")
            plt.close()

            # 2. Tách rời biểu đồ hội tụ sai số tuyệt đối thành từng ảnh riêng biệt
            plt.figure(figsize=(10, 4.5))
            plt.plot(time, np.abs(df["Error(m)"]), label=f"{label} Error", color=color, linestyle=linestyle, linewidth=1.8)
            plt.axhline(0, color="black", linestyle="-", alpha=0.3, linewidth=1)
            
            plt.title(f"Absolute Deviation: {scenario_title} ({key.capitalize()})", fontsize=12, fontweight="bold")
            plt.xlabel("Time (s)", fontweight="bold")
            plt.ylabel("Absolute Control Deviation |e_z(t)| (m)", fontweight="bold")
            
            # Đẩy hộp chú thích xuống đáy trục hoành tránh đè đường line hình học
            plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1)
            plt.grid(True, linestyle="--", alpha=0.5)
            plt.savefig(os.path.join(ANALYSIS_DIR, f"{suffix}_deviation_{key}.png"), dpi=300, bbox_inches="tight")
            plt.close()


def generate_statistical_boxplots():
    # Khối đồ họa Boxplot kiểm chứng Monte Carlo 100 Seeds - Đã vá lỗi x10^0
    print("[*] Generating Comprehensive MODRL Statistical Performance Profiles...")
    mc_path = os.path.join(DATA_DIR, "monte_carlo_results.csv")
    if not os.path.exists(mc_path):
        return

    df_mc = pd.read_csv(mc_path)

    # 1. Biểu đồ hộp đối chứng dải sai số vị trí hình học RMSE toàn cục
    plt.figure(figsize=(8, 5.5))
    df_rmse = df_mc.melt(id_vars=["Seed"], value_vars=["PID_RMSE", "FLC_RMSE", "LQR_RMSE", "MORL_BALANCED_RMSE"], var_name="Architecture", value_name="RMSE")
    df_rmse["Architecture"] = df_rmse["Architecture"].replace({
        "PID_RMSE": "Static PID", "FLC_RMSE": "Static FLC", "LQR_RMSE": "Static LQR", "MORL_BALANCED_RMSE": "DRL MODRL (Proposed)"
    })
    sns.boxplot(x="Architecture", y="RMSE", data=df_rmse, palette="Set2", width=0.35)
    plt.yscale("log")
    
    # Ép trục tung quay về hiển thị số thực thập phân phẳng (Scalar) triệt tiêu lỗi x10^0
    plt.gca().yaxis.set_major_formatter(ScalarFormatter())
    plt.gca().ticklabel_format(style='plain', axis='y')
    
    plt.ylabel("Global RMSE (m) [Log Scale]", fontweight="bold")
    plt.xlabel("Control Architecture Mode", fontweight="bold")
    plt.title("Monte Carlo Analysis: Global RMSE (100 Seeds)", fontsize=12, fontweight="bold")
    plt.grid(True, which="both", linestyle="--", alpha=0.3)
    plt.savefig(os.path.join(ANALYSIS_DIR, "monte_carlo_rmse_boxplot.png"), dpi=300, bbox_inches="tight")
    plt.close()

    # 2. Biểu đồ hộp đối chứng dải xung giật cơ khí cơ cấu chấp hành Chattering
    plt.figure(figsize=(8, 5.5))
    df_chat = df_mc.melt(id_vars=["Seed"], value_vars=["PID_Chattering", "FLC_Chattering", "LQR_Chattering", "MORL_BALANCED_Chattering"], var_name="Architecture", value_name="Chattering")
    df_chat["Architecture"] = df_chat["Architecture"].replace({
        "PID_Chattering": "Static PID", "FLC_Chattering": "Static FLC", "LQR_Chattering": "Static LQR", "MORL_BALANCED_Chattering": "DRL MODRL (Proposed)"
    })
    sns.boxplot(x="Architecture", y="Chattering", data=df_chat, palette="Set3", width=0.35)
    plt.yscale("log")
    
    # Ép trục tung quay về hiển thị số thực thập phân phẳng (Scalar) triệt tiêu lỗi x10^0
    plt.gca().yaxis.set_major_formatter(ScalarFormatter())
    plt.gca().ticklabel_format(style='plain', axis='y')
    
    plt.ylabel("Actuator Chattering Index [Log Scale]", fontweight="bold")
    plt.xlabel("Control Architecture Mode", fontweight="bold")
    plt.title("Monte Carlo Analysis: Actuator Smoothness Profile (100 Seeds)", fontsize=12, fontweight="bold")
    plt.grid(True, which="both", linestyle="--", alpha=0.3)
    plt.savefig(os.path.join(ANALYSIS_DIR, "monte_carlo_chattering_boxplot.png"), dpi=300, bbox_inches="tight")
    plt.close()


def generate_inference_violin():
    # Khối đồ họa vĩ cầm phân phối độ trễ tính toán thời gian thực của mạng SAC
    latency_path = os.path.join(DATA_DIR, "inference_timings.csv")
    if not os.path.exists(latency_path):
        return

    df_latency = pd.read_csv(latency_path)
    plt.figure(figsize=(6, 5))
    sns.violinplot(y="Inference_Time_ms", data=df_latency, color="#5DADE2", inner="quartile", cut=0)
    plt.ylabel("Inference Time per Step (ms)", fontweight="bold")
    plt.title("Inference Latency Density Profile (SAC)", fontsize=12, fontweight="bold")
    plt.grid(True, linestyle="--", alpha=0.3)
    plt.savefig(os.path.join(ANALYSIS_DIR, "inference_violin.png"), dpi=300, bbox_inches="tight")
    plt.close()


def main():
    print("=" * 80)
    print(" EXECUTING MULTI-OBJECTIVE ACADEMIC PLOTTING PIPELINE ")
    print("=" * 80)
    generate_pareto_surface_plot()
    generate_preference_conditioned_plots()
    generate_statistical_boxplots()
    generate_inference_violin()
    print("[SUCCESS] All structured figures for Multi-Objective DRL generated successfully.")


if __name__ == "__main__":
    main()