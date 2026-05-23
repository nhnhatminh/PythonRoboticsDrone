import os
import sys
import shutil
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor

# Dinh tuyen he thong
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

from config import DIR_CONFIG
from envs.meta_control_env import MetaControlEnv


def main():
    print("=" * 75)
    print(" INITIATING CURRICULUM LEARNING FOR META-CONTROL ")
    print("=" * 75)

    # Dinh tuyen thu muc tap trung tu config
    log_dir = os.path.join(DIR_CONFIG["logs"], "meta_control")
    os.makedirs(log_dir, exist_ok=True)

    save_path = os.path.join(DIR_CONFIG["models"], "meta_control")
    os.makedirs(save_path, exist_ok=True)

    # =================================================================
    # PHASE 1: PRE-TRAINING
    # =================================================================
    print("\n>>> PHASE 1: Pre-training Meta-Agent in calm weather (stress_test=False)")

    # Boc moi truong bang Monitor de Stable-Baselines3 ghi nhan log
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

    # Khoi tao SAC voi bo sieu tham so cho Meta-Learning
    model = SAC(
        "MlpPolicy",
        env_p1,
        learning_rate=3e-4,
        buffer_size=200000,  # Khong gian trang thai 11D rong hon nen can Replay Buffer lon hon
        batch_size=256,
        ent_coef="auto",  # Tu dong dieu chinh Entropy de ep kham pha ca 3 chuyen gia
        gamma=0.99,
        tau=0.005,
        tensorboard_log=log_dir,
        verbose=1,
        seed=42,
    )

    model.learn(
        total_timesteps=150000, callback=eval_callback_p1, tb_log_name="sac_meta_phase1"
    )

    # =================================================================
    # PHASE 2: FINE-TUNING
    # =================================================================
    print("\n>>> PHASE 2: Fine-tuning Meta-Agent in extreme storm (stress_test=True)")

    # Tai trong so mang no-ron tot nhat tu Phase 1
    best_p1_model_path = os.path.join(save_path, "phase1", "best_model.zip")
    if os.path.exists(best_p1_model_path):
        model = SAC.load(best_p1_model_path, env=None)
        print("=> Successfully loaded Phase 1 pre-trained Meta-Agent!")

    # Chuyen sang moi truong nhieu dong (Stress Test)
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

    # Khoi chay Fine-tuning
    model.learn(
        total_timesteps=200000, callback=eval_callback_p2, tb_log_name="sac_meta_phase2"
    )

    # Doi ten file mo hinh theo chuan muc du an
    best_model_default = os.path.join(save_path, "best_model.zip")
    optimized_model = os.path.join(save_path, "sac_optimized.zip")
    if os.path.exists(best_model_default):
        shutil.move(best_model_default, optimized_model)

    print("=" * 75)
    print(f" CURRICULUM TRAINING COMPLETE! Meta-Agent saved to: {optimized_model}")
    print("=" * 75)


if __name__ == "__main__":
    main()
