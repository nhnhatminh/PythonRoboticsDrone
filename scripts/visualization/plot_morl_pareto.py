import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

from config import DIR_CONFIG

SAVE_DIR = os.path.join(DIR_CONFIG["results_figures"], "morl_control")
os.makedirs(SAVE_DIR, exist_ok=True)


def plot_preference_trajectories_comparison():
    print("[*] Generating MORL Trajectory Tracking Comparison Figure...")
    data_dir = os.path.join(DIR_CONFIG["results_trajectory"], "morl_control")

    files = {
        "Priority Precision": "test_priority_precision.csv",
        "Priority Energy": "test_priority_energy.csv",
        "Priority Smoothness": "test_priority_smoothness.csv",
        "Balanced Pareto": "test_balanced.csv",
    }

    colors = {
        "Priority Precision": "#9B59B6",
        "Priority Energy": "#2ECC71",
        "Priority Smoothness": "#E67E22",
        "Balanced Pareto": "#1ABC9C",
    }

    plt.figure(figsize=(11, 5))
    first = True

    for label, filename in files.items():
        path = os.path.join(data_dir, filename)
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path)

        if first:
            plt.plot(
                df["Time(s)"], df["Target_Z(m)"], "k--", label="Target", linewidth=2
            )
            first = False

        plt.plot(
            df["Time(s)"], df["Z(m)"], label=label, color=colors[label], linewidth=2
        )

    plt.title(
        "MORL Trajectory Adaptive Tracking Profiles across Diverse Preference Vectors",
        fontsize=12,
        fontweight="bold",
    )
    plt.xlabel("Time (s)", fontweight="bold")
    plt.ylabel("True Altitude Z (m)", fontweight="bold")
    plt.legend(loc="lower right")
    plt.grid(True, linestyle="--", alpha=0.5)

    save_path = os.path.join(SAVE_DIR, "morl_preference_tracking.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"    -> Exported Trajectory Comparison Plot: {save_path}")


def plot_pareto_front_scatter():
    print("[*] Generating Academic Pareto Front Analysis Figure...")
    data_path = os.path.join(
        DIR_CONFIG["results_trajectory"], "morl_control", "pareto_front_data.csv"
    )

    if not os.path.exists(data_path):
        print(f"[WARNING] Pareto front data missing at {data_path}")
        return

    df = pd.read_csv(data_path)

    plt.figure(figsize=(9, 6))
    # Ve bieu do phan tan trang thai, mau sac bieu thi do uu tien Smoothness (Omega_S)
    sc = plt.scatter(
        df["RMSE"],
        df["Energy_Metric"],
        c=df["Omega_S"],
        cmap="plasma",
        s=45,
        alpha=0.85,
        edgecolors="none",
    )
    cb = plt.colorbar(sc)
    cb.set_label("Preference Weight for Smoothness ($\omega_s$)", fontweight="bold")

    plt.title(
        "Empirical Pareto Front Optimization Profiles\nTrade-off: Tracking Precision (RMSE) vs Control Effort (Energy)",
        fontsize=12,
        fontweight="bold",
    )
    plt.xlabel(
        "Tracking Residual Error - RMSE (m) [Lower is Better]", fontweight="bold"
    )
    plt.ylabel("Control Effort Cost - Mean $u^2$ [Lower is Better]", fontweight="bold")
    plt.grid(True, linestyle=":", alpha=0.6)

    save_path = os.path.join(SAVE_DIR, "pareto_front_analysis.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"    -> Exported Pareto Front Boundary Graph: {save_path}")


def main():
    print("=" * 65)
    print(" EXECUTING MULTI-OBJECTIVE VISUALIZATION PIPELINE ")
    print("=" * 65)
    plot_preference_trajectories_comparison()
    plot_pareto_front_scatter()
    print("[OK] MORL individual academic figures successfully generated.")


if __name__ == "__main__":
    main()
