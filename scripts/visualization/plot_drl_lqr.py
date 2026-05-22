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

# Quy hoach cac duong dan xuat do hoa hoc thuat
BASE_FIGURES_DIR = os.path.join(DIR_CONFIG["results_figures"], "drl_lqr")
TRACKING_DIR = os.path.join(BASE_FIGURES_DIR, "tracking")
ERROR_DIR = os.path.join(BASE_FIGURES_DIR, "error")
GAINS_DIR = os.path.join(BASE_FIGURES_DIR, "gains")
ANALYSIS_DIR = os.path.join(BASE_FIGURES_DIR, "analysis")

for path in [TRACKING_DIR, ERROR_DIR, GAINS_DIR, ANALYSIS_DIR]:
    os.makedirs(path, exist_ok=True)


def generate_time_series_plots():
    print("[*] Generating DRL-LQR Time-Series Academic Figures...")

    for stress in [False, True]:
        scenario_file = "stress_true.csv" if stress else "stress_false.csv"
        scenario_title = "Extreme Storm" if stress else "Calm Weather"
        save_suffix = "stress" if stress else "nominal"

        data_path = os.path.join(
            DIR_CONFIG["results_trajectory"], "drl_lqr", scenario_file
        )
        if not os.path.exists(data_path):
            print(f"[WARNING] Trajectory data missing at: {data_path}. Skipping.")
            continue

        df = pd.read_csv(data_path)
        time = df["Time(s)"]

        # 1. Bieu do bam quy dao (Tracking)
        plt.figure(figsize=(11, 5))
        plt.plot(time, df["Target_Z(m)"], "k--", label="Target Altitude", linewidth=2)
        plt.plot(
            time,
            df["Base_Z(m)"],
            label="Baseline LQR (Static Bryson)",
            color="#E74C3C",
            linestyle=":",
            linewidth=2,
        )
        plt.plot(
            time,
            df["DRL_Z(m)"],
            label="DRL-LQR (SAC Adaptive)",
            color="#8E44AD",
            linewidth=2.5,
        )
        plt.title(
            f"Trajectory Tracking Performance under Nonlinear Dynamics\nScenario: {scenario_title}",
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

        # 2. Bieu do hoi tu sai so (Error)
        plt.figure(figsize=(11, 5))
        plt.plot(
            time,
            df["Base_Error(m)"],
            label="Baseline Error",
            color="#C0392B",
            linestyle=":",
            linewidth=2,
        )
        plt.plot(
            time,
            df["DRL_Error(m)"],
            label="DRL-LQR Error",
            color="#F39C12",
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

        # 3. Bieu do su bien thien he so phat thich nghi (Gains)
        plt.figure(figsize=(11, 5))
        plt.plot(
            time,
            df["DRL_Q_Scale"],
            label="Q Matrix Diagonal Scaling Factor (Mean)",
            color="#2980B9",
            linewidth=2,
        )
        plt.plot(
            time,
            df["DRL_R_Scale"],
            label="R Matrix Scaling Factor",
            color="#D35400",
            linewidth=2,
        )
        plt.title(
            f"Meta-Agent Dynamic Cost Matrices Adaptation Profile\nScenario: {scenario_title}",
            fontsize=13,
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

    print("[OK] Time-series plots exported.")


def generate_statistical_plots():
    print("[*] Generating DRL-LQR Statistical Analysis Figures...")

    trajectory_dir = os.path.join(DIR_CONFIG["results_trajectory"], "drl_lqr")
    mc_path = os.path.join(trajectory_dir, "monte_carlo_results.csv")
    latency_path = os.path.join(trajectory_dir, "inference_timings.csv")

    # Boxplot kiem chung do ben vung Monte Carlo
    if os.path.exists(mc_path):
        df_mc = pd.read_csv(mc_path)
        plt.figure(figsize=(8, 6))

        df_melted = df_mc.melt(
            id_vars=["Seed"],
            value_vars=["Base_RMSE", "DRL_Warm_RMSE"],
            var_name="Controller",
            value_name="RMSE",
        )
        df_melted["Controller"] = df_melted["Controller"].replace(
            {
                "Base_RMSE": "Static LQR (Baseline)",
                "DRL_Warm_RMSE": "DRL-LQR (Proposed)",
            }
        )

        sns.boxplot(
            x="Controller",
            y="RMSE",
            hue="Controller",
            data=df_melted,
            palette=["#A2D9CE", "#F5CBA7"],
            width=0.5,
            legend=False,
        )
        plt.yscale("log")
        plt.title(
            "Monte Carlo Analysis: RMSE Robustness Profile (100 Seeds)",
            fontsize=12,
            fontweight="bold",
        )
        plt.ylabel("RMSE (m) [Log Scale]", fontweight="bold")
        plt.xlabel("Control Architecture", fontweight="bold")
        plt.grid(True, which="both", linestyle="--", alpha=0.5)

        save_path = os.path.join(ANALYSIS_DIR, "monte_carlo_boxplot.png")
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"    -> Exported: {save_path}")

    # Violin plot mat do tre suy luan mang SAC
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
            "Neural Network Inference Latency Distribution (SAC)",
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
    print(" EXECUTING ACADEMIC PLOTTING PIPELINE FOR DRL-LQR ")
    print("=" * 65)
    generate_time_series_plots()
    generate_statistical_plots()
    print("[OK] All individual figures generated and sorted.")


if __name__ == "__main__":
    main()
