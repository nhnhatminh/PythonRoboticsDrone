import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Khối định tuyến hệ thống liên kết đường dẫn quay về thư mục gốc dự án
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

from config import DIR_CONFIG

# Khối quy hoạch hạ tầng lưu trữ đồ họa cho phân hệ Hierarchical DRL
BASE_FIGURES_DIR = os.path.join(DIR_CONFIG["results_figures"], "hrl_control")
TRACKING_DIR = os.path.join(BASE_FIGURES_DIR, "tracking")
ANALYSIS_DIR = os.path.join(BASE_FIGURES_DIR, "analysis")

for path in [TRACKING_DIR, ANALYSIS_DIR]:
    os.makedirs(path, exist_ok=True)


def generate_separate_time_series_plots():
    # Khối đồ họa phân rã độc lập các chuỗi dữ liệu thời gian thực và đẩy chú thích ra ngoài biên phải
    print("[*] Generating Separate Time-Series Figures with Clean External Legends...")

    for stress in [False, True]:
        label = "true" if stress else "false"
        scenario_title = "Extreme Storm Scenario" if stress else "Calm Weather Scenario"
        save_suffix = "stress" if stress else "nominal"

        micro_path = os.path.join(DIR_CONFIG["results_trajectory"], "hrl_control", f"micro_stress_{label}.csv")
        macro_path = os.path.join(DIR_CONFIG["results_trajectory"], "hrl_control", f"macro_stress_{label}.csv")

        if not os.path.exists(micro_path) or not os.path.exists(macro_path):
            print(f"[WARNING] Telemetry dataset missing for [Stress: {label}]. Skipping.")
            continue

        df_micro = pd.read_csv(micro_path)
        df_macro = pd.read_csv(macro_path)

        # 1. BIỂU ĐỒ 1: Đáp ứng quỹ đạo vị trí độ cao thực tế Z phương đứng (Micro - 10 Hz)
        plt.figure(figsize=(11, 4.5))
        plt.plot(df_micro["Time(s)"], df_micro["Target_Z(m)"], "k--", label="Target Altitude", linewidth=2)
        plt.plot(df_micro["Time(s)"], df_micro["PID_Z(m)"], label="Static PID", color="#E74C3C", linestyle=":", linewidth=1.5)
        plt.plot(df_micro["Time(s)"], df_micro["FLC_Z(m)"], label="Static FLC", color="#2ECC71", linestyle="-.", linewidth=1.5)
        plt.plot(df_micro["Time(s)"], df_micro["LQR_Z(m)"], label="Static LQR", color="#3498DB", linestyle="--", linewidth=1.5)
        plt.plot(df_micro["Time(s)"], df_micro["HRL_Z(m)"], label="DRL HRL (Proposed)", color="#8E44AD", linewidth=2.5)
        
        plt.title(f"Multi-rate Hierarchical Position Tracking Response\nScenario: {scenario_title}", fontsize=11, fontweight="bold")
        plt.xlabel("Time (s)", fontweight="bold")
        plt.ylabel("Altitude Z (m)", fontweight="bold")
        plt.grid(True, linestyle="--", alpha=0.5)
        
        # SỬA LỖI TOÁN HỌC: Chuyển đổi sang đối số prop chuẩn của Matplotlib để cấu hình fontfamily
        plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0, prop={"family": "DejaVu Sans"})
        
        save_tracking_path = os.path.join(TRACKING_DIR, f"{save_suffix}_altitude_tracking.png")
        plt.savefig(save_tracking_path, dpi=300, bbox_inches="tight")
        plt.close()

        # 2. BIỂU ĐỒ 2: Chuỗi hành động bậc thang thích nghi siêu tham số vĩ mô (Macro - 2 Hz)
        plt.figure(figsize=(11, 3.5))
        plt.step(df_macro["Time(s)"], df_macro["Q_Scale"], where="post", label="q_scale Action", color="#D35400", linewidth=2)
        plt.step(df_macro["Time(s)"], df_macro["R_Scale"], where="post", label="r_scale Action", color="#2980B9", linewidth=2)
        
        plt.title(f"Macro-Agent Adaptive Riccati Tuning Parameter Scales (2 Hz)\nScenario: {scenario_title}", fontsize=11, fontweight="bold")
        plt.xlabel("Time (s)", fontweight="bold")
        plt.ylabel("Logarithmic Scales", fontweight="bold")
        plt.yscale("log")
        plt.grid(True, which="both", linestyle="--", alpha=0.4)
        plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0)
        
        save_scales_path = os.path.join(TRACKING_DIR, f"{save_suffix}_riccati_scales.png")
        plt.savefig(save_scales_path, dpi=300, bbox_inches="tight")
        plt.close()

        # 3. BIỂU ĐỒ 3: Dải xung lực ngoại lực nhiễu bão khí hậu Dryden (Micro - 10 Hz)
        plt.figure(figsize=(11, 3.0))
        plt.plot(df_micro["Time(s)"], df_micro["Wind_Noise(N)"], color="#7F8C8D", linewidth=1.2, label="Aerodynamic Disturbance")
        
        plt.title(f"Aerodynamic Environmental Wind Disturbance Profile\nScenario: {scenario_title}", fontsize=11, fontweight="bold")
        plt.xlabel("Time (s)", fontweight="bold")
        plt.ylabel("Wind Force (N)", fontweight="bold")
        plt.grid(True, linestyle="--", alpha=0.5)
        plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0)
        
        save_wind_path = os.path.join(TRACKING_DIR, f"{save_suffix}_wind_force.png")
        plt.savefig(save_wind_path, dpi=300, bbox_inches="tight")
        plt.close()

    print("[OK] Separate time-series figures generated with external legends.")


def generate_gust_transient_zoom_plot():
    # Khối đồ họa phóng to (Zoom-in) dải thời gian chịu xung bão giật vuông đột biến
    print("[*] Generating Gust Anomaly Transient Zoom-in Figure...")
    data_path = os.path.join(DIR_CONFIG["results_trajectory"], "hrl_control", "micro_stress_true.csv")
    if not os.path.exists(data_path):
        return

    df = pd.read_csv(data_path)
    df_zoom = df[(df["Time(s)"] >= 4.0) & (df["Time(s)"] <= 8.0)]

    plt.figure(figsize=(11, 4.5))
    plt.plot(df_zoom["Time(s)"], df_zoom["Target_Z(m)"], "k--", label="Target Request", linewidth=2)
    plt.plot(df_zoom["Time(s)"], df_zoom["PID_Z(m)"], label="Static PID", color="#E74C3C", linestyle=":", linewidth=1.5)
    plt.plot(df_zoom["Time(s)"], df_zoom["FLC_Z(m)"], label="Static FLC", color="#2ECC71", linestyle="-.", linewidth=1.5)
    plt.plot(df_zoom["Time(s)"], df_zoom["LQR_Z(m)"], label="Static LQR", color="#3498DB", linestyle="--", linewidth=1.5)
    plt.plot(df_zoom["Time(s)"], df_zoom["HRL_Z(m)"], label="DRL HRL (Proposed)", color="#8E44AD", linewidth=2.5)
    
    plt.axvspan(5.0, 6.0, color="gray", alpha=0.15, label="Square Wind Phase [5s - 6s]")
    plt.title("Transient Recovery Optimization Under Square Wind Anomaly (Zoom-in View)", fontsize=11, fontweight="bold")
    plt.xlabel("Time (s)", fontweight="bold")
    plt.ylabel("Altitude Z (m)", fontweight="bold")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0)
    
    save_path = os.path.join(TRACKING_DIR, "stress_gust_transient_zoom.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"    -> Exported Zoom-in Anomaly Transient Plot: {save_path}")


def generate_statistical_boxplots():
    # Khối đồ họa kiểm chứng độ bền vững thống kê qua 100 Seeds đối chứng 4 bên sòng phẳng
    print("[*] Generating HRL Multi-Objective Verification Boxplots...")
    mc_path = os.path.join(DIR_CONFIG["results_trajectory"], "hrl_control", "monte_carlo_results.csv")
    if not os.path.exists(mc_path):
        print(f"[WARNING] Monte Carlo data missing at: {mc_path}. Skipping.")
        return

    df_mc = pd.read_csv(mc_path)
    metrics_map = {
        "RMSE": ("Global Tracking RMSE (m)", "monte_carlo_rmse_boxplot.png", True),
        "Energy": ("Mean Control Effort Dissipation [Mean(u^2)]", "monte_carlo_energy_boxplot.png", False),
        "Chattering": ("Actuator Chattering Profile [Mean(du^2)]", "monte_carlo_chattering_boxplot.png", True)
    }

    for key, (ylabel, filename, use_log) in metrics_map.items():
        plt.figure(figsize=(8.5, 6))
        
        value_vars = [f"PID_{key}", f"FLC_{key}", f"LQR_{key}", f"HRL_{key}"]
        df_melt = df_mc.melt(id_vars=["Seed"], value_vars=value_vars, var_name="Architecture", value_name="Value")
        
        df_melt["Architecture"] = df_melt["Architecture"].replace({
            f"PID_{key}": "Static PID",
            f"FLC_{key}": "Static FLC",
            f"LQR_{key}": "Static LQR",
            f"HRL_{key}": "DRL HRL (Proposed)"
        })
        
        sns.boxplot(x="Architecture", y="Value", hue="Architecture", data=df_melt, palette=["#F1948A", "#A9DFBF", "#AED6F1", "#D7BDE2"], width=0.4, legend=False)
        
        if use_log:
            plt.yscale("log")
            
        plt.title(f"Monte Carlo Analysis: 100-Seed Robustness Evaluation ({key} Metric)", fontsize=11, fontweight="bold")
        plt.ylabel(ylabel, fontweight="bold")
        plt.xlabel("Control Architecture Mode", fontweight="bold")
        plt.grid(True, which="both", linestyle="--", alpha=0.5)
        
        save_box_path = os.path.join(ANALYSIS_DIR, filename)
        plt.savefig(save_box_path, dpi=300, bbox_inches="tight")
        plt.close()
    print("    -> Successfully exported all 3 side-by-side verification Boxplots.")


def generate_computational_latency_plots():
    # Khối đồ họa vĩ cầm thể hiện độ trễ tính toán thời gian thực phần cứng
    print("[*] Generating HRL Neural Network Inference Latency Violins...")
    latency_path = os.path.join(DIR_CONFIG["results_trajectory"], "hrl_control", "inference_timings.csv")
    if not os.path.exists(latency_path):
        return

    df_latency = pd.read_csv(latency_path)
    plt.figure(figsize=(7, 6))
    sns.violinplot(y="Inference_Time_ms", data=df_latency, color="#5DADE2", inner="quartile", cut=0)
    plt.title("Neural Network Inference Latency Distribution (Macro-Agent)\nControl Framework: Hierarchical DRL | Computing Frequency: 2 Hz", fontsize=11, fontweight="bold")
    plt.ylabel("Inference Time per Step (ms)", fontweight="bold")
    plt.grid(True, linestyle="--", alpha=0.5)
    
    save_violin_path = os.path.join(ANALYSIS_DIR, "inference_violin.png")
    plt.savefig(save_violin_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"    -> Exported Hardware Inference Violin Plot: {save_violin_path}")


def main():
    print("=" * 75)
    print(" EXECUTING ACADEMIC PLOTTING PIPELINE FOR HIERARCHICAL DRL CONTROL ")
    print("=" * 75)
    generate_separate_time_series_plots()
    generate_gust_transient_zoom_plot()
    generate_statistical_boxplots()
    generate_computational_latency_plots()
    print("[SUCCESS] All clean figures with external legends generated successfully.")


if __name__ == "__main__":
    main()