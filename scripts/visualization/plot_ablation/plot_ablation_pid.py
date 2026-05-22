import os
import sys
import pandas as pd
import matplotlib.pyplot as plt

# Kết nối định tuyến
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

from config import DIR_CONFIG

# Lưu vào thư mục phân tích chuyên sâu
SAVE_DIR = os.path.join(DIR_CONFIG["results_figures"], "drl_pid", "analysis")
os.makedirs(SAVE_DIR, exist_ok=True)


def plot_ablation_comparison(stress_test=True):
    scenario = "stress" if stress_test else "nominal"
    title_env = "Extreme Storm" if stress_test else "Calm Weather"

    full_qc_file = os.path.join(
        DIR_CONFIG["results_trajectory"], "drl_pid", f"{scenario}_drl.csv"
    )
    ablated_file = os.path.join(
        DIR_CONFIG["results_trajectory"], "drl_pid", f"{scenario}_ablation.csv"
    )

    if not os.path.exists(full_qc_file) or not os.path.exists(ablated_file):
        print(
            f"[!] Thiếu dữ liệu cho kịch bản {scenario}. Vui lòng chạy các tệp evaluate trước."
        )
        return

    df_full = pd.read_csv(full_qc_file)
    df_ablated = pd.read_csv(ablated_file)

    fig, axs = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
    fig.suptitle(
        f"Ablation Study: Full QC vs Ablated (No Energy Penalty)\nScenario: {title_env}",
        fontsize=16,
        fontweight="bold",
        y=0.95,
    )

    # 1. Trực quan hóa Quỹ đạo (Tracking)
    axs[0].plot(
        df_full["Time(s)"],
        df_full["Target_Z(m)"],
        "k--",
        label="Target Altitude",
        linewidth=2,
    )
    axs[0].plot(
        df_full["Time(s)"],
        df_full["Z(m)"],
        label="Full QC (DRL-PID)",
        color="#2980B9",
        linewidth=2.5,
    )
    axs[0].plot(
        df_ablated["Time(s)"],
        df_ablated["Z(m)"],
        label="Ablated (No Penalties)",
        color="#E74C3C",
        linewidth=2.5,
        alpha=0.8,
    )

    axs[0].set_ylabel("Altitude Z (m)", fontweight="bold")
    axs[0].legend(loc="upper right")
    axs[0].grid(True, linestyle="--", alpha=0.6)
    axs[0].set_title("Trajectory Tracking: Accuracy vs Stability", fontsize=13)

    # 2. Trực quan hóa Xung lực điều khiển (Kp)
    axs[1].plot(
        df_full["Time(s)"],
        df_full["Kp"],
        label="Full QC (Kp)",
        color="#2980B9",
        linewidth=2,
    )
    axs[1].plot(
        df_ablated["Time(s)"],
        df_ablated["Kp"],
        label="Ablated (Kp)",
        color="#E74C3C",
        linewidth=2,
        alpha=0.8,
    )

    axs[1].set_xlabel("Time (s)", fontweight="bold")
    axs[1].set_ylabel("Proportional Gain (Kp)", fontweight="bold")
    axs[1].legend(loc="upper right")
    axs[1].grid(True, linestyle="--", alpha=0.6)
    axs[1].set_title("Control Effort: Strategic vs Reckless Action", fontsize=13)

    plt.tight_layout()
    save_path = os.path.join(SAVE_DIR, f"ablation_{scenario}.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[+] Đã xuất biểu đồ Ablation: {save_path}")


def main():
    print("=" * 65)
    print(" GENERATING ABLATION STUDY PLOTS ")
    print("=" * 65)
    plot_ablation_comparison(stress_test=False)
    plot_ablation_comparison(stress_test=True)
    print("[OK] Hoàn tất.")


if __name__ == "__main__":
    main()
