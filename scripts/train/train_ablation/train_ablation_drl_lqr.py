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
from envs.drl_lqr_env import DroneLQREnv


def train_ablation_lqr():
    print("=" * 65)
    print(" INITIATING ABLATION TRAINING FOR DRL-LQR (ZERO-TOUCH) ")
    print("=" * 65)

    log_dir = os.path.join(DIR_CONFIG["logs"], "drl_lqr_ablation")
    save_path = os.path.join(DIR_CONFIG["models"], "drl_lqr_ablation")
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(save_path, exist_ok=True)

    # Khoi tao moi truong Phase 1 voi zero penalties
    env_p1 = DroneLQREnv(render_mode=None, stress_test=False)
    env_p1.unwrapped.w_2 = 0.0
    env_p1.unwrapped.w_du = 0.0
    env_p1_mon = Monitor(env_p1, log_dir)

    eval_env_p1 = Monitor(DroneLQREnv(render_mode=None, stress_test=False))
    eval_env_p1.env.unwrapped.w_2 = 0.0
    eval_env_p1.env.unwrapped.w_du = 0.0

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
        env_p1_mon,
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

    print("\n>>> PHASE 1: Training Ablated LQR Meta-Agent in Calm Weather...")
    model.learn(
        total_timesteps=100000,
        callback=eval_callback_p1,
        tb_log_name="sac_lqr_ablation_p1",
    )

    print("\n>>> PHASE 2: Fine-tuning Ablated LQR Meta-Agent in Extreme Storm...")
    best_p1_model_path = os.path.join(save_path, "phase1", "best_model.zip")
    if os.path.exists(best_p1_model_path):
        model = SAC.load(best_p1_model_path, env=None)

    env_p2 = DroneLQREnv(render_mode=None, stress_test=True)
    env_p2.unwrapped.w_2 = 0.0
    env_p2.unwrapped.w_du = 0.0
    env_p2_mon = Monitor(env_p2, log_dir)

    eval_env_p2 = Monitor(DroneLQREnv(render_mode=None, stress_test=True))
    eval_env_p2.env.unwrapped.w_2 = 0.0
    eval_env_p2.env.unwrapped.w_du = 0.0

    model.set_env(env_p2_mon)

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
        total_timesteps=150000,
        callback=eval_callback_p2,
        tb_log_name="sac_lqr_ablation_p2",
    )

    best_model_default = os.path.join(save_path, "best_model.zip")
    optimized_model = os.path.join(save_path, "sac_ablated.zip")
    if os.path.exists(best_model_default):
        shutil.move(best_model_default, optimized_model)

    print("=" * 65)
    print(f"[OK] Ablation Training Complete. Saved to: {optimized_model}")
    print("=" * 65)


if __name__ == "__main__":
    train_ablation_lqr()
