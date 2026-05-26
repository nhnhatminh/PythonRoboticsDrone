import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import SAC

project_root = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)
if project_root not in sys.path:
    sys.path.append(project_root)

from config import DIR_CONFIG
from envs.hrl_control_env import HRLControlEnv


def run_3d_hierarchical_simulation(stress_test=True):
    scenario = "Extreme Storm" if stress_test else "Calm Weather"
    print("=" * 110)
    print(f" EVALUATING ACADEMIC HIERARCHICAL AGENT (HRL) 3D | {scenario} ")
    print("=" * 110)

    env = HRLControlEnv(render_mode="human", stress_test=stress_test)
    model_path = os.path.join(DIR_CONFIG["models"], "hrl_control", "sac_hrl_optimized")

    if not os.path.exists(model_path + ".zip"):
        print(f"[ERROR] Model weights missing at {model_path}.zip")
        return

    model = SAC.load(model_path, env=env)
    print("[OK] Hierarchical Meta-Agent vectors successfully synchronized.")

    obs, _ = env.reset()
    done = False
    cumulative_meta_reward = 0.0

    print(f"=> Injecting real-time continuous flight thread...")
    print("-" * 110)

    try:
        while not done:
            # 1. TÍNH TOÁN VÀ IN LOG THEO KHỐI (2Hz)
            action, _ = model.predict(obs, deterministic=True)
            obs, meta_reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            cumulative_meta_reward += meta_reward

            unwrapped = env.unwrapped
            meta_step = unwrapped.meta_steps

            q_scale = info.get("q_scale", 1.0)
            r_scale = info.get("r_scale", 1.0)
            inner_wind = info.get("inner_wind", [])
            inner_thrust = info.get("inner_thrust", [])
            inner_error = info.get("inner_error", [])
            inner_z = info.get("inner_z", [])

            print(
                f"[META] Step: {meta_step:02d} | Policy -> Q_Scale: {q_scale:5.2f} | R_Scale: {r_scale:5.2f} | Chunk Reward: {meta_reward:6.2f}"
            )
            for i in range(len(inner_wind)):
                current_base_step = (meta_step - 1) * unwrapped.inner_steps + (i + 1)
                time_s = current_base_step * unwrapped.dt_base
                print(
                    f"  └─> [BASE] Step: {current_base_step:03d} | Time: {time_s:4.1f}s | "
                    f"Wind: {inner_wind[i]:6.3f}N | Thrust: {inner_thrust[i]:5.2f}N | "
                    f"Z_Err: {inner_error[i]:6.3f}m"
                )
            print("-" * 110)

            for i in range(len(inner_z)):
                unwrapped.drone.update_pose(0.0, 0.0, inner_z[i], 0.0, 0.0, 0.0)
                plt.pause(unwrapped.dt_base)

    except KeyboardInterrupt:
        print("\n[!] Disconnected by user.")
    finally:
        print("=" * 110)
        print("HIERARCHICAL DRL CONTROL EXPERIMENTAL PERFORMANCE COMPLETE")
        print(f"Total Meta Steps      : {env.unwrapped.meta_steps}")
        print(f"Total Base Steps      : {env.unwrapped.total_base_steps}")
        print(f"Max Flight Overshoot  : {env.unwrapped.max_overshoot:.3f} m")
        print(f"Cumulative Meta Reward: {cumulative_meta_reward:.2f}")
        print("=" * 110)
        plt.close("all")


def main():
    run_3d_hierarchical_simulation(stress_test=False)


if __name__ == "__main__":
    main()
