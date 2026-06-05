import os
import sys
import shutil
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor

# Cấu hình định tuyến hệ thống quay ngược về thư mục gốc dự án
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

from config import DIR_CONFIG
from envs.hrl_control_env import HRLControlEnv


def main():
    print("=" * 75)
    print(" INITIATING HIERARCHICAL DRL (HRL) CURRICULUM TRAINING ")
    print("=" * 75)

    # Khởi tạo hạ tầng cấu trúc danh mục lưu trữ logs và models cho phân hệ HRL
    log_dir = os.path.join(DIR_CONFIG["logs"], "hrl_control")
    save_path = os.path.join(DIR_CONFIG["models"], "hrl_control")
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(save_path, exist_ok=True)

    print("\n>>> PHASE 1: Pre-training Meta-Agent in calm weather (stress_test=False)")
    print("-" * 75)

    env_p1 = Monitor(HRLControlEnv(render_mode=None, stress_test=False), log_dir)
    eval_env_p1 = Monitor(HRLControlEnv(render_mode=None, stress_test=False))

    eval_callback_p1 = EvalCallback(
        eval_env_p1,
        best_model_save_path=os.path.join(save_path, "phase1"),
        log_path=log_dir,
        eval_freq=2000,
        deterministic=True,
        render=False,
        verbose=0,
    )

    # Cấu hình tác tử SAC tối ưu hóa riêng cho dải hành động Macro-steps tần số 2 Hz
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
        total_timesteps=100000, callback=eval_callback_p1, tb_log_name="sac_hrl_phase1"
    )

    print("\n>>> PHASE 2: Fine-tuning Meta-Agent in Extreme Storm (stress_test=True)")
    print("-" * 75)

    # Kế thừa tệp trọng số tối ưu từ môi trường lặng gió chuyển tiếp sang bài toán kháng bão phi tuyến
    best_p1_model_path = os.path.join(save_path, "phase1", "best_model.zip")
    if os.path.exists(best_p1_model_path):
        model = SAC.load(best_p1_model_path, env=None)
        print("=> Successfully loaded Phase 1 pre-trained Meta-Agent!")

    env_p2 = Monitor(HRLControlEnv(render_mode=None, stress_test=True), log_dir)
    eval_env_p2 = Monitor(HRLControlEnv(render_mode=None, stress_test=True))
    model.set_env(env_p2)

    eval_callback_p2 = EvalCallback(
        eval_env_p2,
        best_model_save_path=save_path,
        log_path=log_dir,
        eval_freq=2000,
        deterministic=True,
        render=False,
        verbose=1,
    )

    # TỐI ƯU CỐT LÕI: Mở rộng quy mô Phase 2 lên 300.000 steps bảo chứng bao phủ trọn vẹn không gian Macro
    print("=> Training Phase 2...")
    model.learn(
        total_timesteps=300000, callback=eval_callback_p2, tb_log_name="sac_hrl_phase2"
    )

    # Đóng gói và chuyển đổi tên file mô hình tối ưu cuối cùng phục vụ hạ tầng đánh giá vĩ mô
    best_model_default = os.path.join(save_path, "best_model.zip")
    optimized_model = os.path.join(save_path, "sac_hrl_optimized.zip")
    if os.path.exists(best_model_default):
        shutil.move(best_model_default, optimized_model)

    print("=" * 75)
    print(f" HRL CURRICULUM TRAINING COMPLETE! Model saved to: {optimized_model}")
    print("=" * 75)


if __name__ == "__main__":
    main()