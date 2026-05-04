import os
import sys
import pandas as pd
import matplotlib.pyplot as plt

# Cấu hình đường dẫn project
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def generate_ekf_dashboard(stress_test=False):
    scenario_name = "Extreme Storm (Nonlinear)" if stress_test else "Calm Weather"
    file_name = "stress_true.csv" if stress_test else "stress_false.csv"

    # Cấu hình đường dẫn I/O
    data_path = os.path.join(
        project_root, "results", "trajectory_data", "task4_ekf", file_name
    )
    save_dir = os.path.join(project_root, "results", "thesis_plots", "task4_ekf")
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"ekf_dashboard_stress_{stress_test}.png")

    if not os.path.exists(data_path):
        print(f"[ERROR] Không tìm thấy file dữ liệu tại: {data_path}")
        print(
            "Hãy chạy 'python scripts/evaluate/eval_task4_ekf.py' trước để sinh dữ liệu."
        )
        return

    # 1. Đọc dữ liệu CSV
    df = pd.read_csv(data_path)
    time = df["Time(s)"]

    # 2. Khởi tạo giao diện Dashboard (4x1)
    fig, axs = plt.subplots(4, 1, figsize=(14, 14), sharex=True)
    fig.suptitle(
        f"Task 4: DRL-EKF Meta-Estimator Dashboard\nScenario: {scenario_name}",
        fontsize=18,
        fontweight="bold",
        y=0.98,
    )

    # --- Subplot 1: Trajectory Tracking ---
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
        df["True_Z(m)"],
        label="True Altitude (Ground Truth)",
        color="#2C3E50",
        linewidth=2.5,
    )
    axs[0].plot(
        time,
        df["Est_Z(m)"],
        label="Estimated Altitude (EKF)",
        color="#E74C3C",
        linestyle=":",
        linewidth=2.5,
    )
    axs[0].set_ylabel("Altitude (m)", fontsize=12, fontweight="bold")
    axs[0].legend(loc="upper right", fontsize=10)
    axs[0].grid(True, linestyle="--", alpha=0.7)
    axs[0].set_title("1. Trajectory & Estimation Tracking", fontsize=14, loc="left")

    # --- Subplot 2: Error Analysis ---
    axs[1].plot(
        time,
        df["Error_True(m)"],
        label="True Error (Target - True)",
        color="#8E44AD",
        linewidth=2,
    )
    axs[1].plot(
        time,
        df["Error_Est(m)"],
        label="Estimated Error (Target - Est)",
        color="#F39C12",
        linestyle="--",
        linewidth=2,
    )
    axs[1].set_ylabel("Error (m)", fontsize=12, fontweight="bold")
    axs[1].legend(loc="upper right", fontsize=10)
    axs[1].grid(True, linestyle="--", alpha=0.7)
    axs[1].set_title("2. True Error vs. Estimated Error", fontsize=14, loc="left")

    # --- Subplot 3: EKF Uncertainty (Trace of Covariance P) ---
    axs[2].plot(
        time,
        df["Trace_P"],
        label="Trace(P) - Uncertainty Level",
        color="#D35400",
        linewidth=2,
    )
    axs[2].set_ylabel("Trace(P)", fontsize=12, fontweight="bold")
    axs[2].legend(loc="upper right", fontsize=10)
    axs[2].grid(True, linestyle="--", alpha=0.7)
    axs[2].set_title(
        "3. EKF Internal Uncertainty (Trace of Covariance Matrix P)",
        fontsize=14,
        loc="left",
    )

    # --- Subplot 4: Meta-Agent Control Actions (Q and R Scaling) ---
    axs[3].plot(
        time, df["Q_Scale_Z"], label="Q Scale (Z Model)", color="#C0392B", linewidth=1.5
    )
    axs[3].plot(
        time,
        df["Q_Scale_Vz"],
        label="Q Scale (Vz Model)",
        color="#E67E22",
        linewidth=1.5,
    )
    axs[3].plot(
        time,
        df["R_Scale_Z"],
        label="R Scale (Altimeter)",
        color="#2980B9",
        linewidth=1.5,
    )
    axs[3].plot(
        time,
        df["R_Scale_Acc"],
        label="R Scale (Accelerometer)",
        color="#16A085",
        linewidth=1.5,
    )
    axs[3].set_ylabel("Scaling Factor", fontsize=12, fontweight="bold")
    axs[3].set_xlabel("Time (s)", fontsize=14, fontweight="bold")
    axs[3].legend(loc="upper right", ncol=2, fontsize=10)
    axs[3].grid(True, linestyle="--", alpha=0.7)
    axs[3].set_title(
        "4. Meta-Agent Dynamic Actions (Q and R Covariance Scaling)",
        fontsize=14,
        loc="left",
    )

    # 3. Căn chỉnh layout và lưu biểu đồ
    plt.tight_layout()
    fig.subplots_adjust(top=0.92)  # Dịch tiêu đề tổng lên

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print("-" * 65)
    print(f"[+] Đã xuất thành công bản đồ họa: {save_path}")
    print("-" * 65)
    plt.show()


def main():
    # Chọn kịch bản: True (Nhiễu động), False (Tĩnh lặng)
    STRESS_TEST = True

    generate_ekf_dashboard(stress_test=STRESS_TEST)


if __name__ == "__main__":
    main()
