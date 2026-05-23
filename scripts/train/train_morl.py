import os
import sys
import shutil
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

from config import DIR_CONFIG
from envs.morl_control_env import MORLControlEnv


def main():
    print("=" * 75)
    print(" INITIATING CONDITIONED MULTI-OBJECTIVE DRL TRAINING ")
    print("=" * 75)

    log_dir = os.path.join(DIR_CONFIG["logs"], "morl_control")
    os.makedirs(log_dir, exist_ok=True)
    save_path = os.path.join(DIR_CONFIG["models"], "morl_control")
    os.makedirs(save_path, exist_ok=True)

    # =================================================================
    # PHASE 1: PRE-TRAINING
    # =================================================================
    print("\n>>> PHASE 1: Pre-training Conditioned Meta-Agent (stress_test=False)")

    env_p1 = Monitor(MORLControlEnv(render_mode=None, stress_test=False), log_dir)
    eval_env_p1 = Monitor(MORLControlEnv(render_mode=None, stress_test=False))

    # Tang n_eval_episodes de danh gia phan phoi Dirichlet trung binh tren nhieu diem khao sat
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

    # Replay buffer duoc scale lon nhat he thong de nam giu khong gian nghiem Pareto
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

    model.learn(
        total_timesteps=300000, callback=eval_callback_p1, tb_log_name="sac_morl_phase1"
    )

    # =================================================================
    # PHASE 2: FINE-TUNING
    # =================================================================
    print(
        "\n>>> PHASE 2: Fine-tuning Conditioned Meta-Agent in Extreme Storm (stress_test=True)"
    )

    best_p1_model_path = os.path.join(save_path, "phase1", "best_model.zip")
    if os.path.exists(best_p1_model_path):
        model = SAC.load(best_p1_model_path, env=None)
        print("=> Successfully loaded Phase 1 pre-trained Conditioned Meta-Agent!")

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

    model.learn(
        total_timesteps=300000, callback=eval_callback_p2, tb_log_name="sac_morl_phase2"
    )

    best_model_default = os.path.join(save_path, "best_model.zip")
    optimized_model = os.path.join(save_path, "sac_morl_optimized.zip")
    if os.path.exists(best_model_default):
        shutil.move(best_model_default, optimized_model)

    print("=" * 75)
    print(f" MORL CURRICULUM TRAINING COMPLETE! Model saved to: {optimized_model}")
    print("=" * 75)


if __name__ == "__main__":
    main()
