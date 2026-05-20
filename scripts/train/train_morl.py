import os
import sys
import shutil
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor

# Thiết lập đường dẫn dự án
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(project_root)

from envs.morl_control_env import MORLControlEnv


def main():
    print("=" * 75)
    print(" INITIATING MULTI-OBJECTIVE DRL TRAINING (TASK 6 - CONDITIONED SAC) ")
    print("=" * 75)

    # Khởi tạo cây thư mục lưu trữ cho MORL
    log_dir = os.path.join(project_root, "logs", "morl_control")
    os.makedirs(log_dir, exist_ok=True)
    save_path = os.path.join(project_root, "models", "morl_control")
    os.makedirs(save_path, exist_ok=True)

    # =================================================================
    # PHASE 1: PRE-TRAINING (Học cách nhận diện Vector ưu tiên trong điều kiện tĩnh)
    # =================================================================
    print("\n>>> PHASE 1: Pre-training Conditioned Meta-Agent (stress_test=False)")

    # Khởi tạo môi trường đa mục tiêu
    env_p1 = Monitor(MORLControlEnv(render_mode=None, stress_test=False), log_dir)
    eval_env_p1 = Monitor(MORLControlEnv(render_mode=None, stress_test=False))

    # Tăng n_eval_episodes lên 10 để đánh giá được nhiều vector omega khác nhau
    eval_callback_p1 = EvalCallback(
        eval_env_p1,
        best_model_save_path=os.path.join(save_path, "phase1"),
        log_path=log_dir,
        eval_freq=5000,
        n_eval_episodes=10,
        deterministic=True,
        render=False,
        verbose=0,
    )

    # Cấu hình SAC với Buffer lớn hơn để lưu trữ đa dạng trải nghiệm Dirichlet
    model = SAC(
        "MlpPolicy",
        env_p1,
        learning_rate=3e-4,
        buffer_size=500000,  # Mở rộng không gian lưu trữ cho S'_t (13 chiều)
        batch_size=256,
        ent_coef="auto",
        gamma=0.99,
        tau=0.005,
        tensorboard_log=log_dir,
        verbose=1,
        seed=42,
    )

    # Thời gian huấn luyện cần kéo dài hơn Task 5 để quét mặt Pareto
    model.learn(
        total_timesteps=300000, callback=eval_callback_p1, tb_log_name="sac_morl_phase1"
    )

    # =================================================================
    # PHASE 2: FINE-TUNING (Thích nghi đa mục tiêu trong siêu bão)
    # =================================================================
    print(
        "\n>>> PHASE 2: Fine-tuning Conditioned Meta-Agent in Extreme Storm (stress_test=True)"
    )

    # Tải trọng số mạng Vectorized Critic tốt nhất từ Phase 1
    best_p1_model_path = os.path.join(save_path, "phase1", "best_model.zip")
    if os.path.exists(best_p1_model_path):
        model = SAC.load(best_p1_model_path, env=None)
        print("=> Successfully loaded Phase 1 pre-trained Conditioned Meta-Agent!")

    # Chuyển đổi sang môi trường nhiễu động phi tuyến
    env_p2 = Monitor(MORLControlEnv(render_mode=None, stress_test=True), log_dir)
    eval_env_p2 = Monitor(MORLControlEnv(render_mode=None, stress_test=True))
    model.set_env(env_p2)

    eval_callback_p2 = EvalCallback(
        eval_env_p2,
        best_model_save_path=save_path,
        log_path=log_dir,
        eval_freq=5000,
        n_eval_episodes=10,
        deterministic=True,
        render=False,
        verbose=1,
    )

    # Khởi chạy Fine-tuning kháng nhiễu
    model.learn(
        total_timesteps=300000, callback=eval_callback_p2, tb_log_name="sac_morl_phase2"
    )

    # Đổi tên file để đồng bộ với cấu trúc MLOps
    best_model_default = os.path.join(save_path, "best_model.zip")
    optimized_model = os.path.join(save_path, "sac_morl_optimized.zip")
    if os.path.exists(best_model_default):
        shutil.move(best_model_default, optimized_model)

    print("=" * 75)
    print(f" MORL CURRICULUM TRAINING COMPLETE! Model saved to: {optimized_model}")
    print("=" * 75)


if __name__ == "__main__":
    main()
