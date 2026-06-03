import os
import sys
import shutil
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor

# Cấu hình định tuyến hệ thống để kết nối với thư mục gốc của dự án
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

from config import DIR_CONFIG
from envs.drl_ekf_env import DroneEKFEnv


def main():
    print("=" * 75)
    print(" INITIATING CURRICULUM LEARNING FOR DRL EKF (META-ESTIMATOR) ")
    print("=" * 75)

    # Khởi tạo và đồng bộ hóa hệ thống thư mục lưu trữ logs và models cho DRL EKF
    log_dir = os.path.join(DIR_CONFIG["logs"], "drl_ekf")
    save_path = os.path.join(DIR_CONFIG["models"], "drl_ekf")
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(save_path, exist_ok=True)

    print(
        "\n>>> PHASE 1: Tuning Optimal Q, R matrices in calm weather (stress_test=False)"
    )
    print("-" * 75)

    # Khối cấu hình môi trường bay lặng gió và bộ callback kiểm định tự động đóng băng checkpoint cho Phase 1
    env_p1 = Monitor(DroneEKFEnv(render_mode=None, stress_test=False), log_dir)
    eval_env_p1 = Monitor(DroneEKFEnv(render_mode=None, stress_test=False))

    eval_callback_p1 = EvalCallback(
        eval_env_p1,
        best_model_save_path=os.path.join(save_path, "phase1"),
        log_path=log_dir,
        eval_freq=5000,
        deterministic=True,
        render=False,
        verbose=0,
    )

    # Khối khởi tạo cấu trúc thuật toán SAC thích nghi chỉnh định tham số hiệp phương sai cho DRL EKF
    model = SAC(
        "MlpPolicy",
        env_p1,
        learning_rate=3e-4,
        buffer_size=100000,
        batch_size=256,
        ent_coef="auto",
        gamma=0.99,
        tau=0.005,
        tensorboard_log=log_dir,
        verbose=1,
        seed=42,
    )

    print("=> Training Phase 1...")
    model.learn(
        total_timesteps=100000, callback=eval_callback_p1, tb_log_name="sac_ekf_phase1"
    )

    print("\n>>> PHASE 2: Adaptive EKF Fine-tuning in extreme storm (stress_test=True)")
    print("-" * 75)

    # Khối nạp chuyển tiếp trọng số mạng nơ-ron đã hội tụ từ Phase 1 sang môi trường bão phi tuyến nâng cao
    best_p1_model_path = os.path.join(save_path, "phase1", "best_model.zip")
    if os.path.exists(best_p1_model_path):
        model = SAC.load(best_p1_model_path, env=None)
        print("=> Successfully loaded Phase 1 pre-trained model for DRL EKF!")

    # Khối cấu hình môi trường bão gió giật Dryden và bộ callback kiểm định cho chu kỳ 450.000 timesteps mở rộng
    env_p2 = Monitor(DroneEKFEnv(render_mode=None, stress_test=True), log_dir)
    eval_env_p2 = Monitor(DroneEKFEnv(render_mode=None, stress_test=True))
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
        total_timesteps=450000, callback=eval_callback_p2, tb_log_name="sac_ekf_phase2"
    )

    # Khối đóng gói và đổi tên file trọng số mô hình tối ưu cuối cùng phục vụ hạ tầng đánh giá độc lập
    best_model_default = os.path.join(save_path, "best_model.zip")
    optimized_model = os.path.join(save_path, "sac_optimized.zip")
    if os.path.exists(best_model_default):
        shutil.move(best_model_default, optimized_model)

    print("=" * 75)
    print(f" CURRICULUM TRAINING COMPLETE! Model saved to: {optimized_model}")
    print("=" * 75)


if __name__ == "__main__":
    main()
