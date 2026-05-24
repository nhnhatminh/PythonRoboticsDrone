import os
import sys
import pandas as pd
import matplotlib.pyplot as plt

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

from config import DIR_CONFIG

SAVE_DIR = os.path.join(DIR_CONFIG["results_figures"], "hrl_control")
os.makedirs(SAVE_DIR, exist_ok=True)


def plot_single_metric(
    time, data, ylabel, title, filename, is_step=False, is_log=False, color="#2980B9"
):
    # Ham bo tro dung de tao va cau hinh mot bieu do don le tieu chuan 300 DPI
    plt.figure(figsize=(11, 4.5))

    if is_step:
        plt.step(
            time,
            data,
            where="post",
            color=color,
            linewidth=2.5,
            alpha=0.9,
            label=ylabel,
        )
    else:
        plt.plot(time, data, color=color, linewidth=2, alpha=0.9, label=ylabel)

    if is_log:
        plt.yscale("log")

    plt.title(title, fontsize=12, fontweight="bold")
    plt.xlabel("Time (s)", fontweight="bold")
    plt.ylabel(ylabel, fontweight="bold")
    plt.grid(True, linestyle="--", alpha=0.5)

    if is_step:
        plt.legend(loc="upper right")

    save_path = os.path.join(SAVE_DIR, filename)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"    -> Exported Figure: {save_path}")


def generate_all_hrl_plots():
    print("[*] Loading high-resolution trajectory logs for discrete plotting...")
    data_path = os.path.join(
        DIR_CONFIG["results_trajectory"], "hrl_control", "hrl_high_res_timeline.csv"
    )

    if not os.path.exists(data_path):
        print(f"[ERROR] High resolution time history missing at: {data_path}")
        return

    df = pd.read_csv(data_path)
    time = df["Time(s)"]

    # 1. Bieu do thoi gian cua Nhieu dong gio giat (Environmental Disturbance)
    plot_single_metric(
        time,
        df["Wind_Disturbance"],
        "Wind Force (N)",
        "Environmental Disturbance Profile: Non-linear Wind & Gusts Dynamics",
        "hrl_wind_disturbance.png",
        color="#E74C3C",
    )

    # 2. Bieu do hanh dong Ma tran Q cua Meta-Agent (Step Plot - 2Hz)
    plot_single_metric(
        time,
        df["Meta_Q_Scale"],
        "Q Scaling Factor",
        "High-Level Meta-Agent Decision: Time-Variant Q Matrix Adaptability (2Hz)",
        "hrl_meta_q_scale.png",
        is_step=True,
        color="#8E44AD",
    )

    # 3. Bieu do hanh dong Ma tran R cua Meta-Agent (Step Plot - Log Scale - 2Hz)
    plot_single_metric(
        time,
        df["Meta_R_Scale"],
        "R Scaling Factor (Log)",
        "High-Level Meta-Agent Decision: Time-Variant R Matrix Adaptability (2Hz)",
        "hrl_meta_r_scale.png",
        is_step=True,
        is_log=True,
        color="#2980B9",
    )

    # 4. Bieu do phan hoi luc day Motor cua Base-Agent (10Hz Control Loop)
    plot_single_metric(
        time,
        df["Base_Thrust(N)"],
        "Total Thrust Output (N)",
        "Low-Level Base-Agent Actuation Response under Dynamic Q/R Constraints (10Hz)",
        "hrl_base_thrust.png",
        color="#27AE60",
    )

    # 5. Bieu do hoi tu sai so bám quy dao cao do Z
    plot_single_metric(
        time,
        df["Z_Error(m)"],
        "Altitude Error (m)",
        "Hierarchical Closed-Loop System Response: Trajectory Tracking Error Convergence",
        "hrl_tracking_error.png",
        color="#D35400",
    )


def main():
    print("=" * 65)
    # Kich hoat kịch ban phan ra do hoa hoc thuat doc lap
    print(" RUNNING ACADEMIC INDEPENDENT PLOTTING PIPELINE ")
    print("=" * 65)
    generate_all_hrl_plots()
    print("[OK] All 5 individual HRL figures successfully generated.")


if __name__ == "__main__":
    main()
