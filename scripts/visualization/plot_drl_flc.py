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

BASE_FIGURES_DIR = os.path.join(DIR_CONFIG["results_figures"], "drl_flc")
TRACKING_DIR = os.path.join(BASE_FIGURES_DIR, "tracking")
ERROR_DIR = os.path.join(BASE_FIGURES_DIR, "error")
GAINS_DIR = os.path.join(BASE_FIGURES_DIR, "gains")
ANALYSIS_DIR = os.path.join(BASE_FIGURES_DIR, "analysis")

for path in [TRACKING_DIR, ERROR_DIR, GAINS_DIR, ANALYSIS_DIR]:
    os.makedirs(path, exist_ok=True)
DATA_DIR = os.path.join(DIR_CONFIG["results_trajectory"], "drl_flc")


def plot_scenarios():
    for stress in [False, True]:
        lbl = "true" if stress else "false"
        s_title = "Extreme Storm" if stress else "Calm Weather"

        df_base = pd.read_csv(os.path.join(DATA_DIR, f"baseline_{lbl}.csv"))
        df_drl = pd.read_csv(os.path.join(DATA_DIR, f"stress_{lbl}.csv"))
        df_abl = pd.read_csv(os.path.join(DATA_DIR, f"ablation_{lbl}.csv"))

        # 1. Tracking Plot
        plt.figure(figsize=(10, 5))
        plt.plot(
            df_drl["Time(s)"], df_drl["Target_Z(m)"], "k--", label="Target Altitude"
        )
        plt.plot(
            df_base["Time(s)"], df_base["Z(m)"], "r:", label="Static FLC (Baseline)"
        )
        plt.plot(df_drl["Time(s)"], df_drl["Z(m)"], "b-", label="DRL-FLC (Proposed)")
        plt.title(f"Trajectory Tracking response - {s_title}", fontweight="bold")
        plt.xlabel("Time (s)"), plt.ylabel("Altitude Z (m)"), plt.legend(), plt.grid(
            True
        )
        plt.savefig(os.path.join(TRACKING_DIR, f"{lbl}_tracking.png"), dpi=300)
        plt.close()

        # 2. Error Plot
        plt.figure(figsize=(10, 4))
        plt.plot(
            df_base["Time(s)"], df_base["Error(m)"], "r:", label="Static FLC Error"
        )
        plt.plot(df_drl["Time(s)"], df_drl["Error(m)"], "g-", label="DRL-FLC Error")
        plt.title(f"Tracking Error Profile - {s_title}", fontweight="bold")
        plt.xlabel("Time (s)"), plt.ylabel("Error (m)"), plt.legend(), plt.grid(True)
        plt.savefig(os.path.join(ERROR_DIR, f"{lbl}_error.png"), dpi=300)
        plt.close()

        # 3. Gains Plot
        plt.figure(figsize=(10, 4.5))
        plt.plot(df_drl["Time(s)"], df_drl["Ke"], label="Ke", color="#2980B9")
        plt.plot(df_drl["Time(s)"], df_drl["Kde"], label="Kde", color="#16A085")
        plt.plot(df_drl["Time(s)"], df_drl["Ku"], label="Ku", color="#D35400")
        plt.title(f"SAC Dynamic Scaling Factors Profile - {s_title}", fontweight="bold")
        plt.xlabel("Time (s)"), plt.ylabel("Scaling Values"), plt.legend(
            ncol=3
        ), plt.grid(True)
        plt.savefig(os.path.join(GAINS_DIR, f"{lbl}_gains.png"), dpi=300)
        plt.close()

        # 4. Ablation Dashboard (Tracking + Thrust Chattering)
        fig, axs = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
        axs[0].plot(df_drl["Time(s)"], df_drl["Target_Z(m)"], "k--")
        axs[0].plot(df_drl["Time(s)"], df_drl["Z(m)"], "b-", label="Full QC DRL-FLC")
        axs[0].plot(
            df_abl["Time(s)"],
            df_abl["Z(m)"],
            linestyle="-",
            label="Ablated FLC (w2=0, w_du=0)",
            color="#E67E22",
        )
        axs[0].set_ylabel("Altitude Z (m)"), axs[0].legend(), axs[0].grid(True)

        axs[1].plot(
            df_drl["Time(s)"],
            df_drl["Thrust(N)"],
            "g-",
            label="Full QC Controlled Thrust",
        )
        axs[1].plot(
            df_abl["Time(s)"],
            df_abl["Thrust(N)"],
            "r-",
            label="Ablated Destructive Thrust (Chattering)",
            alpha=0.6,
        )
        axs[1].set_xlabel("Time (s)"), axs[1].set_ylabel("Thrust (N)"), axs[
            1
        ].legend(), axs[1].grid(True)
        plt.savefig(
            os.path.join(ANALYSIS_DIR, f"ablation_comparison_{lbl}.png"), dpi=300
        )
        plt.close()


def plot_stats():
    mc_path = os.path.join(DATA_DIR, "monte_carlo_results.csv")
    if os.path.exists(mc_path):
        df = pd.read_csv(mc_path)

        # Boxplot RMSE (Trục Log)
        plt.figure(figsize=(8, 5))
        df_rmse = df.melt(
            value_vars=["Base_RMSE", "DRL_Warm_RMSE", "Ablated_RMSE"],
            var_name="Model",
            value_name="RMSE",
        )
        df_rmse["Model"] = df_rmse["Model"].map(
            {
                "Base_RMSE": "Static FLC",
                "DRL_Warm_RMSE": "Full DRL-FLC",
                "Ablated_RMSE": "Ablated Agent",
            }
        )
        sns.boxplot(x="Model", y="RMSE", data=df_rmse, palette="Set2", width=0.4)
        plt.yscale("log"), plt.ylabel("RMSE (m) [Log Scale]"), plt.grid(
            True, which="both"
        )
        plt.savefig(os.path.join(ANALYSIS_DIR, "monte_carlo_boxplot.png"), dpi=300)
        plt.close()

        # Boxplot QC (Trục Tuyến tính)
        plt.figure(figsize=(8, 5))
        df_qc = df.melt(
            value_vars=["Base_QC", "DRL_Warm_QC", "Ablated_QC"],
            var_name="Model",
            value_name="QC",
        )
        df_qc["Model"] = df_qc["Model"].map(
            {
                "Base_QC": "Static FLC",
                "DRL_Warm_QC": "Full DRL-FLC",
                "Ablated_QC": "Ablated Agent",
            }
        )
        sns.boxplot(x="Model", y="QC", data=df_qc, palette="Set3", width=0.4)
        plt.ylabel("Cumulative QC Score"), plt.grid(True)
        plt.savefig(os.path.join(ANALYSIS_DIR, "monte_carlo_qc_boxplot.png"), dpi=300)
        plt.close()


def main():
    plot_scenarios()
    plot_stats()
    print("[OK] DRL FLC figures exported successfully.")


if __name__ == "__main__":
    main()
