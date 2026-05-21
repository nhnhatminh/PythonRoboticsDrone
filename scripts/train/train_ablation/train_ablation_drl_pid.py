import os
import sys
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

# Thiết lập đường dẫn gốc của dự án
project_root = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)
sys.path.append(project_root)

from config import DIR_CONFIG, TRAIN_CONFIG
from envs.drl_pid_env import DronePIDEnv


def train_ablation():
    # 1. Khởi tạo môi trường nguyên bản
    env = DronePIDEnv()

    # 2. Can thiệp ngoại tuyến (Zero-Touch): Tắt hình phạt năng lượng và biến thiên
    print("[*] Activating Ablation Mode (Zero-Touch)...")
    env.unwrapped.w_2 = 0.0
    env.unwrapped.w_du = 0.0
    print(f" -> Overridden penalty w_2 = {env.unwrapped.w_2}")
    print(f" -> Overridden penalty w_du = {env.unwrapped.w_du}")

    # Kiểm tra chuẩn tương thích Gymnasium
    print("Checking environment...")
    check_env(env)

    # 3. Khởi tạo thư mục Logs & Models hoàn toàn độc lập để không ghi đè model gốc
    log_dir = os.path.join(DIR_CONFIG["logs"], "drl_pid_ablation")
    model_dir = os.path.join(DIR_CONFIG["models"], "drl_pid_ablation")
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    # 4. Cấu hình mạng PPO với các siêu tham số từ config.py
    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=TRAIN_CONFIG["learning_rate"],
        n_steps=TRAIN_CONFIG["n_steps"],
        batch_size=TRAIN_CONFIG["batch_size"],
        n_epochs=TRAIN_CONFIG["n_epochs"],
        gamma=TRAIN_CONFIG["gamma"],
        ent_coef=TRAIN_CONFIG["ent_coef"],
        verbose=1,
        tensorboard_log=log_dir,
    )

    # 5. Huấn luyện tác tử DRL khuyết tật (Ablated Agent)
    print("Starting training DRL-PID (Ablation Study)...")
    model.learn(total_timesteps=100000, tb_log_name="run_ablation")

    # 6. Lưu trữ tệp trọng số độc lập
    model_path = os.path.join(model_dir, "ppo_ablated")
    model.save(model_path)
    print(f"[OK] Training complete. Ablated model saved to: {model_path}")


if __name__ == "__main__":
    train_ablation()
