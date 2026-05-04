import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO, SAC

# Lùi 2 cấp thư mục về project gốc
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(project_root)

from envs.drl_pid_env import DronePIDEnv
from envs.drl_flc_env import DroneFLCEnv
from envs.drl_lqr_env import DroneLQREnv  # Tích hợp Task 3


def run_simulation(env, model=None, static_action=None):
    """Hàm chạy mô phỏng 1 vòng đời và trả về mảng lưu trữ tọa độ Z"""
    obs, info = env.reset()
    done = False
    z_history = [obs[3]]

    while not done:
        if model is not None:
            # Deterministic = True để lấy nghiệm tối ưu nhất, tắt nhiễu Entropy
            action, _states = model.predict(obs, deterministic=True)
        else:
            action = static_action

        obs, reward, terminated, truncated, info = env.step(action)
        z_history.append(obs[3])
        done = terminated or truncated

    return z_history


def generate_comparison_plot(stress_test=False):
    """Hàm tự động giả lập và vẽ biểu đồ cho kịch bản cụ thể"""
    scenario_name = "Extreme Sine Wind Disturbance" if stress_test else "Calm Weather"
    print("=" * 70)
    print(f" GENERATING ULTIMATE COMPARISON - SCENARIO: {scenario_name.upper()} ")
    print("=" * 70)

    # 1. Khởi tạo môi trường độc lập cho từng hệ
    env_pid = DronePIDEnv(render_mode=None, stress_test=stress_test)
    env_flc = DroneFLCEnv(render_mode=None, stress_test=stress_test)
    env_lqr = DroneLQREnv(render_mode=None, stress_test=stress_test)

    # 2. Cấu hình đường dẫn Models
    model_pid_path = os.path.join(
        project_root, "models", "drl_pid", "ppo_optimized.zip"
    )
    model_flc_path = os.path.join(
        project_root, "models", "drl_flc", "sac_optimized.zip"
    )
    model_lqr_path = os.path.join(
        project_root, "models", "drl_lqr", "sac_optimized.zip"
    )

    # 3. Tải Models (Bỏ qua nếu chưa train)
    drl_pid_model = PPO.load(model_pid_path) if os.path.exists(model_pid_path) else None
    drl_flc_model = SAC.load(model_flc_path) if os.path.exists(model_flc_path) else None
    drl_lqr_model = SAC.load(model_lqr_path) if os.path.exists(model_lqr_path) else None

    # 4. Chạy mô phỏng
    # Giả định action tĩnh cho Baseline PID
    static_pid_action = np.array([0.0, 0.0, 0.0], dtype=np.float32)

    print("[*] Running Baseline PID (Static)...")
    z_baseline_pid = run_simulation(
        env_pid, model=None, static_action=static_pid_action
    )

    print("[*] Running DRL-PID (Task 1)...")
    z_drl_pid = run_simulation(env_pid, model=drl_pid_model) if drl_pid_model else []

    print("[*] Running DRL-FLC (Task 2)...")
    z_drl_flc = run_simulation(env_flc, model=drl_flc_model) if drl_flc_model else []

    print("[*] Running Adaptive DRL-LQR (Task 3)...")
    z_drl_lqr = run_simulation(env_lqr, model=drl_lqr_model) if drl_lqr_model else []

    # 5. Vẽ biểu đồ
    max_steps = max(len(z_baseline_pid), len(z_drl_pid), len(z_drl_flc), len(z_drl_lqr))
    steps_axis = np.arange(max_steps)
    target_z = np.full(max_steps, 10.0)

    plt.figure(figsize=(14, 7))

    # Plot Baseline PID
    if len(z_baseline_pid) > 0:
        plt.plot(
            np.arange(len(z_baseline_pid)),
            z_baseline_pid,
            label="Baseline PID (Static)",
            color="#E74C3C",
            linestyle="--",
            linewidth=2,
        )

    # Plot Task 1
    if len(z_drl_pid) > 0:
        plt.plot(
            np.arange(len(z_drl_pid)),
            z_drl_pid,
            label="DRL-PID (Task 1)",
            color="#3498DB",
            linewidth=2.5,
        )

    # Plot Task 2
    if len(z_drl_flc) > 0:
        plt.plot(
            np.arange(len(z_drl_flc)),
            z_drl_flc,
            label="DRL-FLC (Task 2)",
            color="#9B59B6",
            linewidth=2.5,
        )

    # Plot Task 3
    if len(z_drl_lqr) > 0:
        plt.plot(
            np.arange(len(z_drl_lqr)),
            z_drl_lqr,
            label="Adaptive DRL-LQR (Task 3)",
            color="#F39C12",
            linewidth=3,
        )

    # Plot Target Line
    plt.plot(
        steps_axis,
        target_z,
        label="Target Altitude (10m)",
        color="#27AE60",
        linestyle=":",
        linewidth=2,
    )

    # Định dạng đồ thị
    plt.title(
        f"Performance Comparison: {scenario_name}", fontsize=16, fontweight="bold"
    )
    plt.xlabel("Time Steps (0.1s/step)", fontsize=13)
    plt.ylabel("Altitude Z (m)", fontsize=13)
    plt.ylim(0, 16)
    plt.legend(loc="lower right", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.7)

    # Lưu ảnh vào file
    filename = (
        "compare_with_stress_true.png"
        if stress_test
        else "compare_with_stress_false.png"
    )
    save_path = os.path.join(project_root, "logs", filename)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"[+] Plot saved successfully to: {save_path}")
    plt.show()


def main():
    # =======================================================
    # BẬT/TẮT STRESS TEST THỦ CÔNG TẠI ĐÂY
    # =======================================================
    STRESS_TEST = False  # Đổi thành True nếu muốn vẽ biểu đồ bão

    generate_comparison_plot(stress_test=STRESS_TEST)


if __name__ == "__main__":
    main()
