import os
import sys
import pandas as pd
import matplotlib.pyplot as plt

# Lùi 2 cấp về project gốc
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def generate_lqr_dashboard(stress_test=False):
    scenario = "Extreme Storm (Nonlinear)" if stress_test else "Calm Weather"
    file_name = "stress_true.csv" if stress_test else "stress_false.csv"

    data_path = os.path.join(
        project_root, "results", "trajectory_data", "drl_lqr", file_name
    )
    save_dir = os.path.join(project_root, "results", "figures", "drl_lqr")
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"lqr_dashboard_stress_{stress_test}.png")

    if not os.path.exists(data_path):
        print(f"[ERROR] Data not found: {data_path}. Run evaluate script first.")
        return

    df = pd.read_csv(data_path)
    time = df["Time(s)"]

    fig, axs = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
    fig.suptitle(
        f"Adaptive DRL-LQR Meta-Control Dashboard\nScenario: {scenario}",
        fontsize=18,
        fontweight="bold",
        y=0.96,
    )

    # Subplot 1: Altitude Tracking (Baseline vs DRL)
    axs[0].plot(
        time,
        df["Target_Z(m)"],
        label="Target Altitude",
        color="#27AE60",
        linestyle="--",
        linewidth=2,
    )
    axs[0].plot(
        time,
        df["Base_Z(m)"],
        label="Baseline LQR (Static Bryson)",
        color="#E74C3C",
        linestyle=":",
        linewidth=2,
    )
    axs[0].plot(
        time, df["DRL_Z(m)"], label="Adaptive DRL-LQR", color="#2C3E50", linewidth=2.5
    )
    axs[0].set_ylabel("Altitude (m)", fontweight="bold")
    axs[0].legend(loc="upper right")
    axs[0].grid(True, linestyle="--", alpha=0.7)
    axs[0].set_title("1. Trajectory Tracking Performance", fontsize=14, loc="left")

    # Subplot 2: Error Comparison
    axs[1].plot(
        time,
        df["Base_Error(m)"],
        label="Baseline Error",
        color="#C0392B",
        linestyle=":",
        linewidth=2,
    )
    axs[1].plot(
        time, df["DRL_Error(m)"], label="DRL-LQR Error", color="#E67E22", linewidth=2
    )
    axs[1].set_ylabel("Error (m)", fontweight="bold")
    axs[1].legend(loc="upper right")
    axs[1].grid(True, linestyle="--", alpha=0.7)
    axs[1].set_title("2. Tracking Error Over Time", fontsize=14, loc="left")

    # Subplot 3: Meta-Agent Dynamic Matrices (Q vs R)
    axs[2].plot(
        time,
        df["DRL_Q_Scale"],
        label="Q Matrix Scale (Error Penalty)",
        color="#2980B9",
        linewidth=2,
    )
    axs[2].plot(
        time,
        df["DRL_R_Scale"],
        label="R Matrix Scale (Energy Penalty)",
        color="#8E44AD",
        linewidth=2,
    )
    axs[2].set_ylabel("Scaling Factor (x)", fontweight="bold")
    axs[2].set_xlabel("Time (s)", fontsize=12, fontweight="bold")
    axs[2].legend(loc="upper right", ncol=2)
    axs[2].grid(True, linestyle="--", alpha=0.7)
    axs[2].set_title(
        "3. Meta-Agent Dynamic Weight Balancing (Bryson's Rule Tuning)",
        fontsize=14,
        loc="left",
    )

    plt.tight_layout()
    fig.subplots_adjust(top=0.88)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"[+] Dashboard exported: {save_path}")

    # Hiển thị trực quan ngay khi chạy script
    plt.show()


def main():
    generate_lqr_dashboard(stress_test=False)
    generate_lqr_dashboard(stress_test=True)


if __name__ == "__main__":
    main()
