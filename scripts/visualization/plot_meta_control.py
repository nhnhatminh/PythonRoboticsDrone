import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

from config import DIR_CONFIG

BASE_FIGURES_DIR = os.path.join(DIR_CONFIG["results_figures"], "meta_control")
TRACKING_DIR = os.path.join(BASE_FIGURES_DIR, "tracking")
ERROR_DIR = os.path.join(BASE_FIGURES_DIR, "error")
GAINS_DIR = os.path.join(BASE_FIGURES_DIR, "gains")
ANALYSIS_DIR = os.path.join(BASE_FIGURES_DIR, "analysis")

for path in [TRACKING_DIR, ERROR_DIR, GAINS_DIR, ANALYSIS_DIR]:
    os.makedirs(path, exist_ok=True)


def generate_time_series_plots():
    print("[*] Generating Meta-Control Time-Series Academic Figures...")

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

        # 1. Bieu do bam quy dao Z
        plt.figure(figsize=(11, 5))
        plt.plot(time, df["Target_Z(m)"], "k--", label="Target Altitude", linewidth=2)
        plt.plot(
            time,
            df["Z(m)"],
            label="Unified DRL Meta-Control",
            color="#1ABC9C",
            linewidth=2.5,
        )
        plt.title(
            f"Trajectory Tracking Response Profile\nFramework: Unified Meta-Control | Scenario: {scenario_title}",
            fontsize=13,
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

        # 2. Bieu do sai so vi tri
        plt.figure(figsize=(11, 5))
        plt.plot(
            time,
            df["Error(m)"],
            label="Meta-Control Residual Error",
            color="#E67E22",
            linewidth=2,
        )
        plt.axhline(0, color="black", linestyle="-", alpha=0.4, linewidth=1)
        plt.title(
            f"Tracking Error Convergence Profile\nScenario: {scenario_title}",
            fontsize=13,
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

        # 3. BIEU DO CHONG MIEN: Phan bo trong so Meta-Weights (Gains)
        plt.figure(figsize=(11, 5))
        labels = [
            "PID Expert Contribution",
            "FLC Expert Contribution",
            "LQR Expert Contribution",
        ]
        colors = ["#34495E", "#E74C3C", "#2980B9"]

        # Chuyen doi sang ti le phan tram % de do thi truc quan
        y_pid = df["W_PID"] * 100.0
        y_flc = df["W_FLC"] * 100.0
        y_lqr = df["W_LQR"] * 100.0

        plt.stackplot(
            time, y_pid, y_flc, y_lqr, labels=labels, colors=colors, alpha=0.85
        )
        plt.title(
            f"Dynamic Expert Controllers Blending Selection Profile\nScenario: {scenario_title}",
            fontsize=13,
            fontweight="bold",
        )
        plt.xlabel("Time (s)", fontweight="bold")
        plt.ylabel("Policy Allocation Weight (%)", fontweight="bold")
        plt.ylim(0, 100)
        plt.legend(loc="lower left")
        plt.grid(True, linestyle=":", alpha=0.5)
        plt.savefig(
            os.path.join(GAINS_DIR, f"{save_suffix}_expert_blending.png"),
            dpi=300,
            bbox_inches="tight",
        )
        plt.close()

    print("[OK] Time-series plots exported.")


def generate_statistical_plots():
    print("[*] Generating Meta-Control Statistical Analysis Figures...")
    trajectory_dir = os.path.join(DIR_CONFIG["results_trajectory"], "meta_control")
    latency_path = os.path.join(trajectory_dir, "inference_timings.csv")

    if os.path.exists(latency_path):
        df_latency = pd.read_csv(latency_path)
        plt.figure(figsize=(7, 6))
        sns.violinplot(
            y="Inference_Time_ms",
            data=df_latency,
            color="#2ECC71",
            inner="quartile",
            cut=0,
        )
        plt.title(
            "Neural Network Inference Latency Distribution\nUnified Meta-Framework",
            fontsize=12,
            fontweight="bold",
        )
        plt.ylabel("Inference Time (ms)", fontweight="bold")
        plt.grid(True, linestyle="--", alpha=0.5)
        save_path = os.path.join(ANALYSIS_DIR, "inference_violin.png")
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"    -> Exported: {save_path}")


def main():
    print("=" * 65)
    print(" EXECUTING ACADEMIC PLOTTING PIPELINE FOR META-CONTROL ")
    print("=" * 65)
    generate_time_series_plots()
    generate_statistical_plots()
    print("[OK] All individual figures generated and sorted.")


if __name__ == "__main__":
    main()
