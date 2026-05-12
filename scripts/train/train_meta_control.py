import os
import sys
import shutil
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor

# Thiết lập đường dẫn dự án
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(project_root)

# Import môi trường Meta-Control (Sẽ được thiết kế ở bước tiếp theo)
from envs.meta_control_env import MetaControlEnv


def main():
    print("=" * 75)
    print(" INITIATING CURRICULUM LEARNING FOR META-CONTROL (TASK 5) ")
    print("=" * 75)

    # Khởi tạo cây thư mục lưu trữ
    log_dir = os.path.join(project_root, "logs", "meta_control")
    os.makedirs(log_dir, exist_ok=True)
    save_path = os.path.join(project_root, "models", "meta_control")
    os.makedirs(save_path, exist_ok=True)

    # =================================================================
    # PHASE 1: PRE-TRAINING (Học cách điều phối trọng số trong thời tiết tĩnh)
    # =================================================================
    print("\n>>> PHASE 1: Pre-training Meta-Agent in calm weather (stress_test=False)")

    # Bọc môi trường bằng Monitor để Stable-Baselines3 ghi nhận log
    env_p1 = Monitor(MetaControlEnv(render_mode=None, stress_test=False), log_dir)
    eval_env_p1 = Monitor(MetaControlEnv(render_mode=None, stress_test=False))

    eval_callback_p1 = EvalCallback(
        eval_env_p1,
        best_model_save_path=os.path.join(save_path, "phase1"),
        log_path=log_dir,
        eval_freq=5000,
        deterministic=True,
        render=False,
        verbose=0,
    )

    # Khởi tạo SAC với bộ siêu tham số (Hyperparameters) thiết kế riêng cho Meta-Learning
    model = SAC(
        "MlpPolicy",
        env_p1,
        learning_rate=3e-4,
        buffer_size=200000,  # Không gian trạng thái lớn hơn -> Cần Replay Buffer lớn hơn
        batch_size=256,
        ent_coef="auto",  # Tự động điều chỉnh Entropy để ép khám phá cả 3 chuyên gia
        gamma=0.99,
        tau=0.005,
        tensorboard_log=log_dir,
        verbose=1,
        seed=42,
    )

    # Tăng số lượng timestep so với các Task trước do bài toán phân bổ phức tạp hơn
    model.learn(
        total_timesteps=150000, callback=eval_callback_p1, tb_log_name="sac_meta_phase1"
    )

    # =================================================================
    # PHASE 2: FINE-TUNING (Thích nghi với siêu bão phi tuyến)
    # =================================================================
    print("\n>>> PHASE 2: Fine-tuning Meta-Agent in extreme storm (stress_test=True)")

    # Tải trọng số mạng nơ-ron tốt nhất từ Phase 1
    best_p1_model_path = os.path.join(save_path, "phase1", "best_model.zip")
    if os.path.exists(best_p1_model_path):
        model = SAC.load(best_p1_model_path, env=None)
        print("=> Successfully loaded Phase 1 pre-trained Meta-Agent!")

    # Chuyển đổi sang môi trường nhiễu động (Stress Test)
    env_p2 = Monitor(MetaControlEnv(render_mode=None, stress_test=True), log_dir)
    eval_env_p2 = Monitor(MetaControlEnv(render_mode=None, stress_test=True))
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

    # Khởi chạy Fine-tuning
    model.learn(
        total_timesteps=200000, callback=eval_callback_p2, tb_log_name="sac_meta_phase2"
    )

    # Đổi tên file cho chuẩn mực
    best_model_default = os.path.join(save_path, "best_model.zip")
    optimized_model = os.path.join(save_path, "sac_optimized.zip")
    if os.path.exists(best_model_default):
        shutil.move(best_model_default, optimized_model)

    print("=" * 75)
    print(f" CURRICULUM TRAINING COMPLETE! Meta-Agent saved to: {optimized_model}")
    print("=" * 75)


if __name__ == "__main__":
    main()
