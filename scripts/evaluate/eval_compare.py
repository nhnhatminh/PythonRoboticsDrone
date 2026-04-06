import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO

# Đường dẫn
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(project_root)

from envs.drl_pid_env import DronePIDEnv


def run_simulation(env, model=None, static_action=None):
    """Hàm chạy mô phỏng 1 vòng đời và trả về mảng lưu trữ tọa độ Z"""
    obs, info = env.reset()
    done = False

    z_history = [obs[3]]

    while not done:
        if model is not None:
            action, _states = model.predict(obs, deterministic=True)
        else:
            action = static_action

        obs, reward, terminated, truncated, info = env.step(action)
        z_history.append(obs[3])
        done = terminated or truncated

    return z_history


def main():
    # Thay đổi trạng thái STRESS TEST
    STRESS_TEST = True

    print("=" * 65)
    print(f" GENERATING COMPARATIVE VISUALIZATION (STRESS TEST: {STRESS_TEST}) ")
    print("=" * 65)

    env = DronePIDEnv(render_mode=None, stress_test=STRESS_TEST)

    # 1. Chạy Baseline PID
    static_kp, static_ki, static_kd = 5.65, 0.074, 2.95
    a_0 = (static_kp / 5.0) - 1.0
    a_1 = (static_ki / 0.05) - 1.0
    a_2 = (static_kd / 2.5) - 1.0
    static_action = np.array([a_0, a_1, a_2], dtype=np.float32)

    print("[1/2] Simulating Baseline PID...")
    z_baseline = run_simulation(env, static_action=static_action)

    # 2. Chạy DRL-PID
    model_path = os.path.join(project_root, "models", "drl_pid", "ppo_optimized")
    model = PPO.load(model_path, env=env)

    print("[2/2] Simulating DRL-PID...")
    z_drl = run_simulation(env, model=model)

    # 3. VẼ BIỂU ĐỒ (MATPLOTLIB)
    print("\n=> Generating Plot...")

    # Tạo trục X riêng biệt cho từng đồ thị dựa vào độ dài thực tế của chúng
    steps_baseline = np.arange(len(z_baseline))
    steps_drl = np.arange(len(z_drl))

    # Tính toán trục X dài nhất để vẽ đường mục tiêu Target Z
    max_steps = max(len(z_baseline), len(z_drl))
    steps_target = np.arange(max_steps)
    target_z = np.full(max_steps, 10.0)

    plt.figure(figsize=(10, 6))

    # Đường Baseline (Màu đỏ, nét đứt)
    plt.plot(
        steps_baseline,
        z_baseline,
        label="Baseline PID (Static)",
        color="#E74C3C",
        linestyle="--",
        linewidth=2,
    )

    # Đường AI (Màu xanh dương, nét liền)
    # Nếu AI chết sớm, đường này sẽ tự động đứt quãng trên biểu đồ
    plt.plot(
        steps_drl, z_drl, label="DRL-PID (Adaptive)", color="#2980B9", linewidth=2.5
    )

    # Mốc mục tiêu (Màu xanh lá, nét chấm)
    plt.plot(
        steps_target,
        target_z,
        label="Target Altitude (10m)",
        color="#27AE60",
        linestyle=":",
        linewidth=2,
    )

    # Trang trí biểu đồ
    title = (
        "Altitude Trajectory Comparison: Extreme Sine Wind Disturbance"
        if STRESS_TEST
        else "Altitude Trajectory Comparison: Normal Wind"
    )
    plt.title(title, fontsize=14, fontweight="bold", pad=15)
    plt.xlabel("Time Steps", fontsize=12)
    plt.ylabel("Altitude - Z (m)", fontsize=12)
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(True, linestyle="--", alpha=0.7)

    plt.tight_layout()

    # Lưu file ảnh
    plot_dir = os.path.join(project_root, "logs", "drl_pid")
    plot_path = os.path.join(
        plot_dir, f"plot_comparison_{'stress' if STRESS_TEST else 'normal'}.png"
    )
    plt.savefig(plot_path, dpi=300)
    print(f"[OK] Plot saved successfully to: {plot_path}")

    plt.show()


if __name__ == "__main__":
    main()
