import os
import sys
import shutil
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(project_root)

from envs.drl_lqr_env import DroneLQREnv


def main():
    print("=" * 65)
    print(" INITIATING CURRICULUM LEARNING FOR DRL-LQR (META-AGENT) ")
    print("=" * 65)

    log_dir = os.path.join(project_root, "logs", "drl_lqr")
    os.makedirs(log_dir, exist_ok=True)
    save_path = os.path.join(project_root, "models", "drl_lqr")
    os.makedirs(save_path, exist_ok=True)

    # =================================================================
    # PHASE 1: PRE-TRAINING (Học định tuyến ma trận Q, R môi trường tĩnh)
    # =================================================================
    print(
        "\n>>> PHASE 1: Tuning Optimal Q, R matrices in calm weather (stress_test=False)"
    )
    env_p1 = Monitor(DroneLQREnv(render_mode=None, stress_test=False), log_dir)
    eval_env_p1 = Monitor(DroneLQREnv(render_mode=None, stress_test=False))

    eval_callback_p1 = EvalCallback(
        eval_env_p1,
        best_model_save_path=os.path.join(save_path, "phase1"),
        log_path=log_dir,
        eval_freq=5000,
        deterministic=True,
        render=False,
        verbose=0,
    )

    model = SAC(
        "MlpPolicy",
        env_p1,
        learning_rate=3e-4,
        buffer_size=100000,
        batch_size=256,
        ent_coef="auto",  # Tự động tinh chỉnh Entropy
        gamma=0.99,
        tau=0.005,
        tensorboard_log=log_dir,
        verbose=1,
        seed=42,
    )

    model.learn(
        total_timesteps=100000, callback=eval_callback_p1, tb_log_name="sac_lqr_phase1"
    )

    # =================================================================
    # PHASE 2: FINE-TUNING (Adaptive LQR kháng bão phi tuyến)
    # =================================================================
    print("\n>>> PHASE 2: Adaptive LQR Fine-tuning in extreme storm (stress_test=True)")

    best_p1_model_path = os.path.join(save_path, "phase1", "best_model.zip")
    if os.path.exists(best_p1_model_path):
        model = SAC.load(best_p1_model_path, env=None)
        print("=> Successfully loaded Phase 1 pre-trained Meta-Agent!")

    # Chuyển sang môi trường nhiễu động
    env_p2 = Monitor(DroneLQREnv(render_mode=None, stress_test=True), log_dir)
    eval_env_p2 = Monitor(DroneLQREnv(render_mode=None, stress_test=True))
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

    model.learn(
        total_timesteps=150000, callback=eval_callback_p2, tb_log_name="sac_lqr_phase2"
    )

    best_model_default = os.path.join(save_path, "best_model.zip")
    optimized_model = os.path.join(save_path, "sac_optimized.zip")
    if os.path.exists(best_model_default):
        shutil.move(best_model_default, optimized_model)

    print("=" * 65)
    print(f" CURRICULUM TRAINING COMPLETE! Meta-Agent saved to: {optimized_model}")
    print("=" * 65)


if __name__ == "__main__":
    main()
