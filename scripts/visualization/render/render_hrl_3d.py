import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import SAC

# Dinh tuyen thong suot he thong tu thu muc con lui 3 cap ve goc thu muc du an
project_root = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)
if project_root not in sys.path:
    sys.path.append(project_root)

from config import DIR_CONFIG
from envs.hrl_control_env import HRLControlEnv


def run_3d_hierarchical_simulation(stress_test=False):
    scenario = "Extreme Storm" if stress_test else "Calm Weather"
    print("=" * 110)
    print(f" EVALUATING TRAINED HIERARCHICAL AGENT (HRL) 3D | {scenario} ")
    print("=" * 110)

    # Khoi tao moi truong phan cap voi render_mode="human" de kich hoat Quadrotor mo phong hinh anh
    env = HRLControlEnv(render_mode="human", stress_test=stress_test)
    model_path = os.path.join(DIR_CONFIG["models"], "hrl_control", "sac_hrl_optimized")

    if not os.path.exists(model_path + ".zip"):
        print(f"[ERROR] Trained HRL model weights not found at {model_path}.zip")
        return

    # Tai mo hinh Meta-Agent SAC cap cao da duoc toi uu hoa
    model = SAC.load(model_path, env=env)
    print("[OK] High-Level Meta-Agent loaded successfully.")

    obs, info = env.reset()
    done = False
    cumulative_meta_reward = 0.0

    print(f"=> Starting 3D Multi-rate Flight Simulation (Press Ctrl+C to stop)...")
    print("-" * 110)

    try:
        while not done:
            # Meta-Agent dua ra quyet dinh chien thuat o tan so thap 2Hz (moi 0.5s)
            action, _ = model.predict(obs, deterministic=True)

            # Thuc thi buoc nhay thoi gian cap cao (Meta-step)
            obs, meta_reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            cumulative_meta_reward += meta_reward

            unwrapped = env.unwrapped
            meta_step = unwrapped.meta_steps

            # Trich xuat mang dong bo da tan so phan giai cao (10Hz) tu inner loop phan cung
            q_scale = info.get("q_scale", 1.0)
            r_scale = info.get("r_scale", 1.0)
            inner_wind = info.get("inner_wind", [])
            inner_thrust = info.get("inner_thrust", [])
            inner_error = info.get("inner_error", [])

            # In viem trac dong bo lam noi bat hanh vi phan cap nhan qua giua hai tang dieu khien
            print(
                f"[META] Step: {meta_step:02d} | Strategic Allocations -> Q_Scale: {q_scale:5.2f} | R_Scale: {r_scale:5.1f} | Chunk Reward: {meta_reward:7.2f}"
            )

            for i in range(len(inner_wind)):
                current_base_step = (meta_step - 1) * unwrapped.inner_steps + (i + 1)
                time_s = current_base_step * unwrapped.dt_base

                print(
                    f"  └─> [BASE] Step: {current_base_step:03d} | Time: {time_s:4.1f}s | "
                    f"Wind: {inner_wind[i]:6.3f}N | Thrust: {inner_thrust[i]:5.2f}N | "
                    f"Z_Err: {inner_error[i]:6.3f}m"
                )

                # Duy tri nhip render thoi gian thuc muot ma cho Canvas hien thi va mo phong do hoa 3D
                plt.pause(unwrapped.dt_base)
            print("-" * 110)

    except KeyboardInterrupt:
        print("\n[!] Simulation interrupted by user.")
    finally:
        print("=" * 110)
        print("HIERARCHICAL DRL (HRL) 3D SIMULATION FINISHED!")
        print(f"Total Meta Steps      : {env.unwrapped.meta_steps}")
        print(f"Total Base Steps      : {env.unwrapped.total_base_steps}")
        print(f"Max Flight Overshoot  : {env.unwrapped.max_overshoot:.3f} m")
        print(f"Cumulative Meta Reward: {cumulative_meta_reward:.2f}")
        print("=" * 110)
        plt.close("all")


def main():
    # Chay mo phong tuan tu ca hai kich ban thuong va sieu bao gio giat de doi chung truc quan
    run_3d_hierarchical_simulation(stress_test=False)
    run_3d_hierarchical_simulation(stress_test=True)


if __name__ == "__main__":
    main()
