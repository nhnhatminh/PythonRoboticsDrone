import os
import sys
import shutil
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor

# Thết lập đường dẫn gốc của dự án
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

from envs.drl_pid_env import DronePIDEnv


def main():
    print("=" * 70)
    print(" INITIATING TWO-STAGE CURRICULUM LEARNING PIPELINE FOR DRL-PID ")
    print("=" * 70)

    # Kho khởi tạo hệ thống thư mục lưu trữ logs và models
    log_dir = os.path.join(project_root, "logs", "drl_pid")
    save_path = os.path.join(project_root, "models", "drl_pid")
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(save_path, exist_ok=True)

    print("\n>>> PHASE 1: Tracking and Hovering in Calm Weather Condition")
    print("-" * 70)

    # Cấu hình môi trường và bộ callback kiểm định cho Phase 1
    env_p1 = Monitor(DronePIDEnv(render_mode=None, stress_test=False), log_dir)
    eval_env_p1 = Monitor(DronePIDEnv(render_mode=None, stress_test=False))

    eval_callback_p1 = EvalCallback(
        eval_env_p1,
        best_model_save_path=os.path.join(save_path, "phase1"),
        log_path=log_dir,
        eval_freq=5000,
        deterministic=True,
        render=False,
        verbose=1,
    )

    # Khởi tạo mô hình PPO Agent với các siêu tham số hệ thống
    model = PPO(
        policy="MlpPolicy",
        env=env_p1,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        verbose=1,
        tensorboard_log=log_dir,
        seed=42,
    )

    print("=> Training Phase 1...")
    model.learn(
        total_timesteps=200000,
        callback=eval_callback_p1,
        tb_log_name="ppo_pid_phase1",
    )

    print("\n>>> PHASE 2: Robust Fine-Tuning under Nonlinear Extreme Storm")
    print("-" * 70)

    # Nạp trọng số đã hội tụ từ Phase 1 sang môi trường bão của Phase 2
    best_p1_path = os.path.join(save_path, "phase1", "best_model.zip")
    if os.path.exists(best_p1_path):
        model = PPO.load(best_p1_path, env=None)
        print("[OK] Successfully transferred pre-trained weights from Phase 1!")

    # Cấu hình môi trường bão và bộ callback kiểm định cho Phase 2
    env_p2 = Monitor(DronePIDEnv(render_mode=None, stress_test=True), log_dir)
    eval_env_p2 = Monitor(DronePIDEnv(render_mode=None, stress_test=True))
    model.set_env(env_p2)

    eval_callback_p2 = EvalCallback(
        eval_env_p2,
        best_model_save_path=save_path,
        log_path=log_dir,
        eval_freq=5000,
        deterministic=True,
        render=False,
        verbose=1,
    )

    print("=> Training Phase 2...")
    model.learn(
        total_timesteps=300000,
        callback=eval_callback_p2,
        tb_log_name="ppo_pid_phase2",
    )

    # Đóng gói và chuẩn hóa tên file mô hình tối ưu cuối cùng
    best_model_default = os.path.join(save_path, "best_model.zip")
    optimized_model = os.path.join(save_path, "ppo_optimized.zip")
    if os.path.exists(best_model_default):
        shutil.move(best_model_default, optimized_model)

    print("=" * 70)
    print(f"[SUCCESS] DRL-PID PIPELINE COMPLETE! Model: {optimized_model}")
    print("=" * 70)


if __name__ == "__main__":
    main()
