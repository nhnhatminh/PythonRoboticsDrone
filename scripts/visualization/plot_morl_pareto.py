import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Thiết lập đường dẫn hệ thống
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(project_root)


def main():
    print("=" * 80)
    print(" GENERATING PARETO FRONT VISUALIZATION FOR MULTI-OBJECTIVE DRL ")
    print("=" * 80)

    # 1. Tải dữ liệu Pareto đã được trích xuất
    data_path = os.path.join(
        project_root,
        "results",
        "trajectory_data",
        "morl_control",
        "pareto_front_data.csv",
    )

    if not os.path.exists(data_path):
        print(f"[ERROR] Pareto data file not found at: {data_path}")
        print("Please run 'evaluate_morl.py' first to generate the dataset.")
        return

    df = pd.DataFrame(pd.read_csv(data_path))

    # Đảo dấu các hàm phạt (Energy và Smoothness) để dễ dàng trực quan hóa dưới dạng hàm chi phí (Cost/Loss)
    # Trong toán học tối ưu, chúng ta muốn cực tiểu hóa Chi phí.
    df["Cost_Energy"] = -df["obj_energy"]
    df["Cost_Smoothness"] = -df["obj_smoothness"]
    # Hàm Precision ban đầu là giá trị dương cần tối đa hóa, ta dùng RMSE làm đại diện cho Cost_Precision
    df["Cost_Precision"] = df["RMSE"]

    # 2. Thiết lập khung đồ họa (Canvas)
    fig = plt.figure(figsize=(18, 6))
    fig.suptitle(
        "Multi-Objective DRL: Pareto Front Analysis (Conditioned-SAC)",
        fontsize=16,
        fontweight="bold",
    )

    # Biểu đồ 1: Không gian 3D (3D Pareto Manifold)
    ax1 = fig.add_subplot(131, projection="3d")
    scatter1 = ax1.scatter(
        df["Cost_Precision"],
        df["Cost_Energy"],
        df["Cost_Smoothness"],
        c=df["w_pre"],  # Cường độ màu biểu thị trọng số ưu tiên cho độ chính xác
        cmap="viridis",
        marker="o",
        s=50,
        alpha=0.8,
        edgecolor="k",
    )
    ax1.set_title("3D Pareto Front Manifold")
    ax1.set_xlabel("RMSE (m) [Minimize]")
    ax1.set_ylabel("Energy Cost ($u^2$) [Minimize]")
    ax1.set_zlabel("Smoothness Cost ($\Delta u^2$) [Minimize]")

    cbar1 = fig.colorbar(scatter1, ax=ax1, shrink=0.5, aspect=10)
    cbar1.set_label("Preference Weight: $\omega_{Precision}$")

    # Biểu đồ 2: Hình chiếu 2D (Độ chính xác vs. Năng lượng)
    ax2 = fig.add_subplot(132)
    scatter2 = ax2.scatter(
        df["Cost_Precision"],
        df["Cost_Energy"],
        c=df["w_ene"],  # Cường độ màu biểu thị trọng số ưu tiên cho năng lượng
        cmap="plasma",
        marker="o",
        s=60,
        alpha=0.7,
        edgecolor="k",
    )
    ax2.set_title("Trade-off: Precision vs. Energy")
    ax2.set_xlabel("RMSE (m) [Minimize]")
    ax2.set_ylabel("Energy Cost ($u^2$) [Minimize]")
    ax2.grid(True, linestyle="--", alpha=0.6)

    cbar2 = fig.colorbar(scatter2, ax=ax2)
    cbar2.set_label("Preference Weight: $\omega_{Energy}$")

    # Biểu đồ 3: Hình chiếu 2D (Năng lượng vs. Độ trơn)
    ax3 = fig.add_subplot(133)
    scatter3 = ax3.scatter(
        df["Cost_Energy"],
        df["Cost_Smoothness"],
        c=df["w_smo"],  # Cường độ màu biểu thị trọng số ưu tiên cho độ trơn
        cmap="coolwarm",
        marker="o",
        s=60,
        alpha=0.7,
        edgecolor="k",
    )
    ax3.set_title("Trade-off: Energy vs. Control Smoothness")
    ax3.set_xlabel("Energy Cost ($u^2$) [Minimize]")
    ax3.set_ylabel("Smoothness Cost ($\Delta u^2$) [Minimize]")
    ax3.grid(True, linestyle="--", alpha=0.6)

    cbar3 = fig.colorbar(scatter3, ax=ax3)
    cbar3.set_label("Preference Weight: $\omega_{Smoothness}$")

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])

    # 3. Lưu kết quả
    save_dir = os.path.join(project_root, "results", "figures", "morl_control")
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, "pareto_front_analysis.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")

    print(f"[*] Successfully plotted Pareto Front.")
    print(f"[*] Figure saved to: {save_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
