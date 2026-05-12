import os
import sys
import pandas as pd
import matplotlib.pyplot as plt

# Lùi 2 cấp về project gốc
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def generate_meta_dashboard(stress_test=False):
    scenario = "Extreme Storm (Nonlinear)" if stress_test else "Calm Weather"
    file_name = "stress_true.csv" if stress_test else "stress_false.csv"

    data_path = os.path.join(
        project_root, "results", "trajectory_data", "meta_control", file_name
    )
    save_dir = os.path.join(project_root, "results", "figures", "meta_control")
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"meta_dashboard_stress_{stress_test}.png")

    if not os.path.exists(data_path):
        print(f"[ERROR] Data not found: {data_path}. Run evaluate script first.")
        return

    df = pd.read_csv(data_path)
    time = df["Time(s)"]

    # Dashboard 4 tầng cho Meta-Control
    fig, axs = plt.subplots(4, 1, figsize=(16, 16), sharex=True)
    fig.suptitle(
        f"Unified DRL Meta-Control Dashboard (Soft-MoE)\nScenario: {scenario}",
        fontsize=20,
        fontweight="bold",
        y=0.97,
    )

    # Subplot 1: Altitude Tracking
    axs[0].plot(
        time,
        df["Target_Z(m)"],
        label="Target Altitude",
        color="#27AE60",
        linestyle="--",
        linewidth=2,
    )
    axs[0].plot(
        time, df["Z(m)"], label="Meta-Control Altitude", color="#2C3E50", linewidth=2.5
    )
    axs[0].set_ylabel("Altitude (m)", fontweight="bold")
    axs[0].legend(loc="upper right")
    axs[0].grid(True, linestyle="--", alpha=0.7)
    axs[0].set_title("1. Trajectory Tracking Performance", fontsize=14, loc="left")

    # Subplot 2: Error
    axs[1].plot(
        time, df["Error(m)"], label="Tracking Error", color="#E74C3C", linewidth=2
    )
    axs[1].axhline(0, color="black", linewidth=1, linestyle="-")
    axs[1].set_ylabel("Error (m)", fontweight="bold")
    axs[1].legend(loc="upper right")
    axs[1].grid(True, linestyle="--", alpha=0.7)
    axs[1].set_title("2. Tracking Error Over Time", fontsize=14, loc="left")

    # Subplot 3: Lực đẩy đề xuất từ chuyên gia (Proposals) vs Lực đẩy tổng hợp (Total)
    axs[2].plot(
        time,
        df["U_PID(N)"],
        label="PID Proposal",
        color="#3498DB",
        linestyle=":",
        alpha=0.6,
    )
    axs[2].plot(
        time,
        df["U_FLC(N)"],
        label="FLC Proposal",
        color="#9B59B6",
        linestyle=":",
        alpha=0.6,
    )
    axs[2].plot(
        time,
        df["U_LQR(N)"],
        label="LQR Proposal",
        color="#E67E22",
        linestyle=":",
        alpha=0.6,
    )
    axs[2].plot(
        time, df["U_TOTAL(N)"], label="Blended U_Total", color="#2ECC71", linewidth=2.5
    )
    axs[2].set_ylabel("Thrust (N)", fontweight="bold")
    axs[2].legend(loc="upper right", ncol=4)
    axs[2].grid(True, linestyle="--", alpha=0.7)
    axs[2].set_title(
        "3. Expert Proposals vs. Blended Control Effort", fontsize=14, loc="left"
    )

    # Subplot 4: Phân phối trọng số (Stacked Area Chart)
    axs[3].stackplot(
        time,
        df["W_PID(%)"],
        df["W_FLC(%)"],
        df["W_LQR(%)"],
        labels=["Weight PID", "Weight FLC", "Weight LQR"],
        colors=["#3498DB", "#9B59B6", "#E67E22"],
        alpha=0.8,
    )
    axs[3].set_ylabel("Confidence Weight", fontweight="bold")
    axs[3].set_xlabel("Time (s)", fontsize=12, fontweight="bold")
    axs[3].set_ylim(0, 1)
    axs[3].legend(loc="upper right", ncol=3)
    axs[3].grid(True, linestyle="--", alpha=0.5)
    axs[3].set_title(
        "4. Meta-Agent Softmax Weight Distribution (Soft-MoE)", fontsize=14, loc="left"
    )

    # Tinh chỉnh layout và xuất file
    plt.tight_layout()
    fig.subplots_adjust(top=0.93)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"[+] Dashboard exported: {save_path}")

    plt.show()


def main():
    generate_meta_dashboard(stress_test=False)
    generate_meta_dashboard(stress_test=True)


if __name__ == "__main__":
    main()
