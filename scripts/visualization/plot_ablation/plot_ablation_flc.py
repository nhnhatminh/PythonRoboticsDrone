import os
import sys
import pandas as pd
import matplotlib.pyplot as plt

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

from config import DIR_CONFIG

SAVE_DIR = os.path.join(DIR_CONFIG["results_figures"], "drl_flc", "analysis")
os.makedirs(SAVE_DIR, exist_ok=True)


def plot_ablation_comparison(stress_test=True):
    scenario_label = "true" if stress_test else "false"
    title_env = "Extreme Storm" if stress_test else "Calm Weather"

    full_qc_file = os.path.join(
        DIR_CONFIG["results_trajectory"], "drl_flc", f"stress_{scenario_label}.csv"
    )
    ablated_file = os.path.join(
        DIR_CONFIG["results_trajectory"], "drl_flc", f"ablation_{scenario_label}.csv"
    )

    if not os.path.exists(full_qc_file) or not os.path.exists(ablated_file):
        print(f"[WARNING] Missing telemetry files for scenario: {scenario_label}")
        return

    df_full = pd.read_csv(full_qc_file)
    df_ablation = pd.read_csv(ablated_file)

    fig, axs = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
    fig.suptitle(
        f"Ablation Analysis: Full Quality-Cost vs Ablated Architecture\nScenario: {title_env}",
        fontsize=15,
        fontweight="bold",
        y=0.96,
    )

    # 1. Trực quan hóa đáp ứng quỹ đạo bay
    axs[0].plot(
        df_full["Time(s)"],
        df_full["Target_Z(m)"],
        "k--",
        label="Target Altitude",
        linewidth=2,
    )
    axs[0].plot(
        df_full["Time(s)"],
        df_full["DRL_Z(m)"],
        label="Full QC DRL-FLC",
        color="#8E44AD",
        linewidth=2.5,
    )
    axs[0].plot(
        df_ablation["Time(s)"],
        df_ablation["Z(m)"],
        label="Ablated DRL-FLC (No Penalties)",
        color="#E67E22",
        linewidth=2.5,
        alpha=0.8,
    )
    axs[0].set_ylabel("Altitude Z (m)", fontweight="bold")
    axs[0].legend(loc="upper right")
    axs[0].grid(True, linestyle="--", alpha=0.6)
    axs[0].set_title(
        "Trajectory Tracking Response Profiles", fontsize=12, fontweight="bold"
    )

    # 2. Trực quan hóa nỗ lực co giãn hệ số mờ Ku
    axs[1].plot(
        df_full["Time(s)"],
        df_full["DRL_Ku"],
        label="Full QC (Ku)",
        color="#8E44AD",
        linewidth=2,
    )
    axs[1].plot(
        df_ablation["Time(s)"],
        df_ablation["Ku"],
        label="Ablated (Ku)",
        color="#E67E22",
        linewidth=2,
        alpha=0.8,
    )
    axs[1].set_xlabel("Time (s)", fontweight="bold")
    axs[1].set_ylabel("Output Scaling Factor Ku", fontweight="bold")
    axs[1].legend(loc="upper right")
    axs[1].grid(True, linestyle="--", alpha=0.6)
    axs[1].set_title(
        "Dynamic Scaling Factor Actuation Effort", fontsize=12, fontweight="bold"
    )

    plt.tight_layout()
    save_path = os.path.join(SAVE_DIR, f"ablation_comparison_{scenario_label}.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[+] Exported Ablation Graph: {save_path}")


def main():
    print("=" * 65)
    print(" GENERATING ABLATION COMPARISON FIGURES ")
    print("=" * 65)
    plot_ablation_comparison(stress_test=False)
    plot_ablation_comparison(stress_test=True)


if __name__ == "__main__":
    main()
