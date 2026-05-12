import os
import sys
import pandas as pd
import matplotlib.pyplot as plt

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def generate_pid_dashboard(stress_test=False):
    scenario = "Extreme Storm (Nonlinear)" if stress_test else "Calm Weather"
    file_name = "stress_true.csv" if stress_test else "stress_false.csv"

    data_path = os.path.join(
        project_root, "results", "trajectory_data", "drl_pid", file_name
    )
    save_dir = os.path.join(project_root, "results", "figures", "drl_pid")
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"pid_dashboard_stress_{stress_test}.png")

    if not os.path.exists(data_path):
        print(f"[ERROR] Không tìm thấy dữ liệu: {data_path}. Hãy chạy evaluate trước.")
        return

    df = pd.read_csv(data_path)
    time = df["Time(s)"]

    fig, axs = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
    fig.suptitle(
        f"DRL-PID Adaptive Control Dashboard\nScenario: {scenario}",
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
        label="Baseline PID (Static)",
        color="#E74C3C",
        linestyle=":",
        linewidth=2,
    )
    axs[0].plot(
        time, df["DRL_Z(m)"], label="DRL-PID (Adaptive)", color="#2980B9", linewidth=2.5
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
        time, df["DRL_Error(m)"], label="DRL-PID Error", color="#8E44AD", linewidth=2
    )
    axs[1].set_ylabel("Error (m)", fontweight="bold")
    axs[1].legend(loc="upper right")
    axs[1].grid(True, linestyle="--", alpha=0.7)
    axs[1].set_title("2. Tracking Error Over Time", fontsize=14, loc="left")

    # Subplot 3: DRL Dynamic Actions (Kp, Ki, Kd)
    axs[2].plot(
        time, df["DRL_Kp"], label="Kp (Proportional)", color="#D35400", linewidth=1.8
    )
    axs[2].plot(
        time, df["DRL_Ki"], label="Ki (Integral)", color="#F39C12", linewidth=1.8
    )
    axs[2].plot(
        time, df["DRL_Kd"], label="Kd (Derivative)", color="#16A085", linewidth=1.8
    )
    axs[2].set_ylabel("Gain Value", fontweight="bold")
    axs[2].set_xlabel("Time (s)", fontsize=12, fontweight="bold")
    axs[2].legend(loc="upper right", ncol=3)
    axs[2].grid(True, linestyle="--", alpha=0.7)
    axs[2].set_title("3. Meta-Agent Adaptive Gains", fontsize=14, loc="left")

    plt.tight_layout()
    fig.subplots_adjust(top=0.88)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"[+] Dashboard exported: {save_path}")
    plt.show()


def main():
    generate_pid_dashboard(stress_test=False)
    generate_pid_dashboard(stress_test=True)


if __name__ == "__main__":
    main()
