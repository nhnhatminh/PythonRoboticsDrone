import os
import sys
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

# Đường dẫn
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(project_root)

from envs.drl_pid_env import DronePIDEnv


def train():
    # 1. Khởi tạo môi trường
    env = DronePIDEnv()

    # Kiểm tra xem môi trường đã đạt chuẩn Gymnasium chưa
    print("Checking environment...")
    check_env(env)

    # Khởi tạo tự động các thư mục chứa Logs và Models nếu chưa tồn tại
    log_dir = os.path.join(project_root, "logs", "drl_pid")
    model_dir = os.path.join(project_root, "models", "drl_pid")
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    # 2. Khởi tạo Agent PPO
    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        verbose=1,
        tensorboard_log=log_dir,
    )

    # 3. Bắt đầu huấn luyện
    print("Starting training DRL-PID (Task 1)...")
    model.learn(total_timesteps=100000, tb_log_name="run_1")

    # 4. Lưu Model sau khi tối ưu
    model_path = os.path.join(model_dir, "ppo_optimized")
    model.save(model_path)
    print(f"Training complete. Model saved to: {model_path}")


if __name__ == "__main__":
    train()
