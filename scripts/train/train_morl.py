import os
import sys
import shutil
import gymnasium as gym
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor

# Khối định tuyến hệ thống về thư mục gốc của dự án
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

from config import DIR_CONFIG
from envs.morl_control_env import MORLControlEnv


class FixedPreferenceEvalWrapper(gym.Wrapper):
    # Lớp vỏ bọc kiểm định cưỡng bức lưới vector ưu tiên cố định nhằm triệt tiêu nhiễu Checkpoint
    def __init__(self, env):
        super().__init__(env)
        self.eval_preferences = [
            [1.0, 0.0, 0.0],  # 1. Tối ưu tuyệt đối độ chính xác hình học
            [0.0, 1.0, 0.0],  # 2. Tối ưu tuyệt đối chi phí năng lượng
            [0.0, 0.0, 1.0],  # 3. Tối ưu tuyệt đối độ mượt cơ cấu
            [0.5, 0.5, 0.0],  # 4. Cân bằng song mục tiêu: Sức bền - Năng lượng
            [0.5, 0.0, 0.5],  # 5. Cân bằng song mục tiêu: Sức bền - Độ mượt
            [0.0, 0.5, 0.5],  # 6. Cân bằng song mục tiêu: Năng lượng - Độ mượt
            [0.333, 0.333, 0.334],  # 7. Trạng thái cân bằng tổng hòa lý tưởng
            [0.6, 0.2, 0.2],  # 8. Trọng tâm đẩy mạnh chất lượng quỹ đạo
            [0.2, 0.6, 0.2],  # 9. Trọng tâm kéo giảm tiêu hao pin nguồn
            [0.2, 0.2, 0.6],  # 10. Trọng tâm bảo vệ tuổi thọ cơ khí Drone
        ]
        self.episode_index = 0

    def reset(self, **kwargs):
        selected_omega = self.eval_preferences[
            self.episode_index % len(self.eval_preferences)
        ]
        self.episode_index += 1

        if "options" not in kwargs or kwargs["options"] is None:
            kwargs["options"] = {}
        kwargs["options"]["omega"] = selected_omega

        return self.env.reset(**kwargs)


def main():
    print("=" * 75)
    print(" INITIATING CONDITIONED MULTI-OBJECTIVE DRL TRAINING PIPELINE ")
    print("=" * 75)

    # Khối quy hoạch và đồng bộ hạ tầng thư mục lưu trữ cho cấu trúc MORL đề xuất
    log_dir = os.path.join(DIR_CONFIG["logs"], "morl_control")
    save_path = os.path.join(DIR_CONFIG["models"], "morl_control")
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(save_path, exist_ok=True)

    print("\n>>> PHASE 1: Pre-training Conditioned Meta-Agent in calm weather")
    print("-" * 75)

    # Khối cấu hình môi trường tĩnh và tích hợp lớp vỏ bọc Fixed-Preference Grid cho khâu Eval Phase 1
    env_p1 = Monitor(MORLControlEnv(render_mode=None, stress_test=False), log_dir)
    raw_eval_env_p1 = MORLControlEnv(render_mode=None, stress_test=False)
    wrapped_eval_env_p1 = FixedPreferenceEvalWrapper(raw_eval_env_p1)
    eval_env_p1 = Monitor(wrapped_eval_env_p1, log_dir)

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

    # Khởi tạo tác tử đa mục tiêu SAC sở hữu Replay Buffer quy mô cực đại toàn hệ thống
    model = SAC(
        "MlpPolicy",
        env_p1,
        learning_rate=3e-4,
        buffer_size=500000,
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
        total_timesteps=300000, callback=eval_callback_p1, tb_log_name="sac_morl_phase1"
    )

    print("\n>>> PHASE 2: Fine-tuning Conditioned Meta-Agent under Extreme Storm")
    print("-" * 75)

    # Khối nạp chuyển tiếp trọng số nền tảng đã hội tụ từ Phase 1 sang bài toán kháng bão phi tuyến
    best_p1_model_path = os.path.join(save_path, "phase1", "best_model.zip")
    if os.path.exists(best_p1_model_path):
        model = SAC.load(best_p1_model_path, env=None)
        print("=> Successfully loaded Phase 1 pre-trained Conditioned Meta-Agent!")

    # Khối cấu hình môi trường bão giật phi tuyến và kích hoạt chu kỳ 450.000 steps mở rộng cho Phase 2
    env_p2 = Monitor(MORLControlEnv(render_mode=None, stress_test=True), log_dir)
    raw_eval_env_p2 = MORLControlEnv(render_mode=None, stress_test=True)
    wrapped_eval_env_p2 = FixedPreferenceEvalWrapper(raw_eval_env_p2)
    eval_env_p2 = Monitor(wrapped_eval_env_p2, log_dir)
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

    print("=> Training Phase 2...")
    model.learn(
        total_timesteps=450000, callback=eval_callback_p2, tb_log_name="sac_morl_phase2"
    )

    # Khối xuất bản và đổi tên file trọng số tối ưu cuối cùng phục vụ hạ tầng đánh giá đa chiều
    best_model_default = os.path.join(save_path, "best_model.zip")
    optimized_model = os.path.join(save_path, "sac_morl_optimized.zip")
    if os.path.exists(best_model_default):
        shutil.move(best_model_default, optimized_model)

    print("=" * 75)
    print(f" MORL CURRICULUM TRAINING COMPLETE! Model saved to: {optimized_model}")
    print("=" * 75)


if __name__ == "__main__":
    main()
