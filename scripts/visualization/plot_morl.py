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

# Khối quy hoạch hạ tầng lưu trữ đồ họa học thuật cho phân hệ đa mục tiêu MORL
BASE_FIGURES_DIR = os.path.join(DIR_CONFIG["results_figures"], "morl_control")
TRACKING_DIR = os.path.join(BASE_FIGURES_DIR, "tracking")
ANALYSIS_DIR = os.path.join(BASE_FIGURES_DIR, "analysis")

for path in [TRACKING_DIR, ANALYSIS_DIR]:
    os.makedirs(path, exist_ok=True)


def generate_pareto_surface_plot():
    # Khối đồ họa 3D hiển thị không gian nghiệm và mặt cong tối ưu Pareto vĩ mô
    print("[*] Plotting 3D Pareto Frontier Surface...")
    data_path = os.path.join(DIR_CONFIG["results_trajectory"], "morl_control", "pareto_front_data.csv")
    if not os.path.exists(data_path):
        print(f"[WARNING] Pareto front data missing at: {data_path}. Skipping.")
        return

    df = pd.read_csv(data_path)
    fig = plt.figure(figsize=(11, 9))
    ax = fig.add_subplot(111, projection='3d')
    
    sc = ax.scatter(
        df["RMSE"], 
        df["Energy_Metric"], 
        df["Chattering_Metric"], 
        c=df["Omega_P"], 
        cmap="plasma", 
        s=55, 
        alpha=0.85,
        edgecolors='w',
        linewidths=0.6
    )
    
    ax.set_title("3D Pareto-Optimal Frontier Surface Representation\nControl Framework: Conditioned Multi-Objective DRL (MODRL)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Tracking RMSE (m)", fontweight="bold")
    ax.set_ylabel("Control Effort Metric [Mean(u^2)]", fontweight="bold")
    ax.set_zlabel("Actuator Chattering Metric [Mean(du^2)]", fontweight="bold")
    
    cbar = fig.colorbar(sc, ax=ax, shrink=0.55, pad=0.1)
    cbar.set_label("Accuracy Preference Weight (\u03c9_P)", fontweight="bold")
    
    save_path = os.path.join(ANALYSIS_DIR, "pareto_front_3d.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"    -> Exported 3D Scatter Frontier: {save_path}")


def generate_preference_trajectory_plots():
    # Khối đồ họa chuỗi thời gian so sánh đáp ứng quỹ đạo và ma trận tỷ trọng điều phối dưới các ưu tiên khác nhau
    print("[*] Generating Preference Conditioning Time-Series Figures...")
    trajectory_dir = os.path.join(DIR_CONFIG["results_trajectory"], "morl_control")
    
    files = {
        "test_priority_precision.csv": ("Max Precision Preference [\u03c9 = (0.8, 0.1, 0.1)]", "#8E44AD", "-"),
        "test_priority_energy.csv": ("Max Energy Saving Preference [\u03c9 = (0.1, 0.8, 0.1)]", "#27AE60", "--"),
        "test_priority_smoothness.csv": ("Max Smoothness Preference [\u03c9 = (0.1, 0.1, 0.8)]", "#D35400", "-."),
        "test_balanced.csv": ("Balanced Trade-off Profile [\u03c9 = (0.33, 0.33, 0.33)]", "#2980B9", ":")
    }
    
    # 1. Vẽ đồ thị so sánh đáp ứng cao độ thực tế phương đứng Z
    plt.figure(figsize=(11, 5))
    target_plotted = False
    
    for filename, (label, color, linestyle) in files.items():
        p_path = os.path.join(trajectory_dir, filename)
        if not os.path.exists(p_path):
            continue
        df = pd.read_csv(p_path)
        time = df["Time(s)"]
        
        if not target_plotted:
            plt.plot(time, df["Target_Z(m)"], "k--", label="Target Altitude Request", linewidth=2)
            target_plotted = True
            
        plt.plot(time, df["Z(m)"], label=label, color=color, linestyle=linestyle, linewidth=2)
        
    plt.title("Preference-Conditioned Trajectory Tracking Response under Extreme Storm\nControl Framework: Multi-Objective DRL (Proposed Method 6)", fontsize=12, fontweight="bold")
    plt.xlabel("Time (s)", fontweight="bold")
    plt.ylabel("True Altitude Z (m)", fontweight="bold")
    plt.legend(loc="lower right")
    plt.grid(True, linestyle="--", alpha=0.6)
    save_tracking_path = os.path.join(TRACKING_DIR, "preference_tracking_comparison.png")
    plt.savefig(save_tracking_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"    -> Exported Preference Trajectories: {save_tracking_path}")

    # 2. Vẽ đồ thị ma trận diện tích 2x2 bóc tách hành vi phân phối trọng số của từng kịch bản ý đồ
    fig, axs = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)
    axs = axs.ravel()
    
    idx = 0
    for filename, (label, _, _) in files.items():
        p_path = os.path.join(trajectory_dir, filename)
        if not os.path.exists(p_path):
            idx += 1
            continue
        df = pd.read_csv(p_path)
        time = df["Time(s)"]
        
        axs[idx].stackplot(time, 
                           df["W_PID"], df["W_FLC"], df["W_LQR"],
                           labels=["Static PID Weight Contribution", "Static FLC Weight Contribution", "Static LQR Weight Contribution"],
                           colors=["#F1948A", "#A9DFBF", "#AED6F1"], alpha=0.85)
        axs[idx].set_title(label, fontsize=10, fontweight="bold")
        axs[idx].grid(True, linestyle="--", alpha=0.4)
        axs[idx].set_ylim(0, 1.0)
        
        if idx in [0, 2]:
            axs[idx].set_ylabel("Weight Blending Proportion (\u03c9)", fontweight="bold")
        if idx in [2, 3]:
            axs[idx].set_xlabel("Time (s)", fontweight="bold")
        if idx == 0:
            axs[idx].legend(loc="lower left", fontsize=8)
        idx += 1
        
    plt.suptitle("Supervisory Weight Blending Morphing Profile Across Preference Nodes\nControl Framework: Conditioned Multi-Objective DRL (Method 6)", fontsize=12, fontweight="bold", y=0.96)
    save_grid_path = os.path.join(TRACKING_DIR, "preference_weights_blending_grid.png")
    plt.savefig(save_grid_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"    -> Exported Dynamic Weights Blending Matrix Grid: {save_grid_path}")


def generate_statistical_plots():
    # Khối đồ họa thống kê vĩ mô đối chứng 4 bên: Monte Carlo RMSE, Energy, Chattering, và Latency
    print("[*] Generating MODRL Statistical Analysis Figures...")
    trajectory_dir = os.path.join(DIR_CONFIG["results_trajectory"], "morl_control")
    mc_path = os.path.join(trajectory_dir, "monte_carlo_results.csv")
    latency_path = os.path.join(trajectory_dir, "inference_timings.csv")
    
    if os.path.exists(mc_path):
        df_mc = pd.read_csv(mc_path)
        
        # 1. Đồ thị hộp Boxplot kiểm định Pareto sòng phẳng cho chỉ số RMSE hình học toàn cục
        plt.figure(figsize=(8.5, 6))
        df_rmse = df_mc.melt(id_vars=["Seed"], value_vars=["PID_RMSE", "FLC_RMSE", "LQR_RMSE", "MORL_BALANCED_RMSE"], var_name="Architecture", value_name="RMSE")
        df_rmse["Architecture"] = df_rmse["Architecture"].replace({
            "PID_RMSE": "Static PID",
            "FLC_RMSE": "Static FLC",
            "LQR_RMSE": "Static LQR",
            "MORL_BALANCED_RMSE": "DRL MORL (Proposed)"
        })
        sns.boxplot(x="Architecture", y="RMSE", hue="Architecture", data=df_rmse, palette=["#F1948A", "#A9DFBF", "#AED6F1", "#FCF3CF"], width=0.4, legend=False)
        plt.yscale("log")
        plt.title("Monte Carlo Analysis: Tracking RMSE Verification (100 Seeds)\nFramework: Multi-Objective DRL | Scenario: Balanced Preference Tier", fontsize=11, fontweight="bold")
        plt.ylabel("Global RMSE (m) [Log Scale]", fontweight="bold")
        plt.xlabel("Control Architecture Mode", fontweight="bold")
        plt.grid(True, which="both", linestyle="--", alpha=0.5)
        plt.savefig(os.path.join(ANALYSIS_DIR, "monte_carlo_rmse_boxplot.png"), dpi=300, bbox_inches="tight")
        plt.close()

        # 2. Đồ thị hộp Boxplot kiểm định Pareto sòng phẳng cho chỉ số Tiêu hao năng lượng cơ cấu Effort
        plt.figure(figsize=(8.5, 6))
        df_energy = df_mc.melt(id_vars=["Seed"], value_vars=["PID_Energy", "FLC_Energy", "LQR_Energy", "MORL_BALANCED_Energy"], var_name="Architecture", value_name="Energy")
        df_energy["Architecture"] = df_energy["Architecture"].replace({
            "PID_Energy": "Static PID",
            "FLC_Energy": "Static FLC",
            "LQR_Energy": "Static LQR",
            "MORL_BALANCED_Energy": "DRL MORL (Proposed)"
        })
        sns.boxplot(x="Architecture", y="Energy", hue="Architecture", data=df_energy, palette=["#F1948A", "#A9DFBF", "#AED6F1", "#FCF3CF"], width=0.4, legend=False)
        plt.title("Monte Carlo Analysis: Control Effort Dissipation Verification (100 Seeds)\nFramework: Multi-Objective DRL | Core Metric: Mean(u^2)", fontsize=11, fontweight="bold")
        plt.ylabel("Mean Control Action effort Dissipation", fontweight="bold")
        plt.xlabel("Control Architecture Mode", fontweight="bold")
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.savefig(os.path.join(ANALYSIS_DIR, "monte_carlo_energy_boxplot.png"), dpi=300, bbox_inches="tight")
        plt.close()

        # 3. Đồ thị hộp Boxplot kiểm định Pareto sòng phẳng cho chỉ số Rung giật chuyển mạch (Actuator Chattering)
        plt.figure(figsize=(8.5, 6))
        df_chat = df_mc.melt(id_vars=["Seed"], value_vars=["PID_Chattering", "FLC_Chattering", "LQR_Chattering", "MORL_BALANCED_Chattering"], var_name="Architecture", value_name="Chattering")
        df_chat["Architecture"] = df_chat["Architecture"].replace({
            "PID_Chattering": "Static PID",
            "FLC_Chattering": "Static FLC",
            "LQR_Chattering": "Static LQR",
            "MORL_BALANCED_Chattering": "DRL MORL (Proposed)"
        })
        sns.boxplot(x="Architecture", y="Chattering", hue="Architecture", data=df_chat, palette=["#F1948A", "#A9DFBF", "#AED6F1", "#FCF3CF"], width=0.4, legend=False)
        plt.yscale("log")
        plt.title("Monte Carlo Analysis: Actuator Chattering Profile (100 Seeds)\nFramework: Multi-Objective DRL | Core Metric: Mean(du^2)", fontsize=11, fontweight="bold")
        plt.ylabel("Actuator Chattering Index [Log Scale]", fontweight="bold")
        plt.xlabel("Control Architecture Mode", fontweight="bold")
        plt.grid(True, which="both", linestyle="--", alpha=0.5)
        plt.savefig(os.path.join(ANALYSIS_DIR, "monte_carlo_chattering_boxplot.png"), dpi=300, bbox_inches="tight")
        plt.close()
        print("    -> All 3 Side-by-Side Validation Boxplots generated.")

    # 4. Đồ thị vĩ cầm Violin phân phối xung nhịp suy luận phần cứng nhúng mở rộng quan sát 14D
    if os.path.exists(latency_path):
        df_latency = pd.read_csv(latency_path)
        plt.figure(figsize=(7, 6))
        sns.violinplot(y="Inference_Time_ms", data=df_latency, color="#5DADE2", inner="quartile", cut=0)
        plt.title("Neural Network Inference Latency Distribution (14D State Space)\nControl Framework: Multi-Objective DRL | Core Algorithm: Conditioned SAC", fontsize=11, fontweight="bold")
        plt.ylabel("Inference Time per Step (ms)", fontweight="bold")
        plt.grid(True, linestyle="--", alpha=0.5)
        save_violin_path = os.path.join(ANALYSIS_DIR, "inference_violin.png")
        plt.savefig(save_violin_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"    -> Exported Hardware Inference Violin: {save_violin_path}")


def main():
    print("=" * 70)
    print(" EXECUTING MULTI-OBJECTIVE ACADEMIC PLOTTING PIPELINE ")
    print("=" * 70)
    generate_pareto_surface_plot()
    generate_preference_trajectory_plots()
    generate_statistical_plots()
    print("[SUCCESS] All structured figures for Multi-Objective DRL generated successfully.")


if __name__ == "__main__":
    main()