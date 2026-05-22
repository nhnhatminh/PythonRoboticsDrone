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
from envs.drl_flc_env import DroneFLCEnv


def run_3d_simulation(stress_test=False):
    scenario = "Extreme Storm" if stress_test else "Calm Weather"
    print("=" * 85)
    print(f" EVALUATING TRAINED AGENT (DRL-FLC) 3D | {scenario} ")
    print("=" * 85)

    env = DroneFLCEnv(render_mode="human", stress_test=stress_test)
    model_path = os.path.join(DIR_CONFIG["models"], "drl_flc", "sac_optimized")

    if not os.path.exists(model_path + ".zip"):
        print(f"[ERROR] Model not found at {model_path}.zip")
        return

    model = SAC.load(model_path, env=env)
    print("[OK] Agent loaded successfully.")

    obs, info = env.reset()
    done = False
    cumulative_qc = 0.0

    print(
        f"=> Starting 3D flight simulation (Stress Test: {stress_test}) (Press Ctrl+C to stop)..."
    )

    try:
        while not done:
            action, _ = model.predict(obs, deterministic=True)

            # Decode Scaling Factors
            ke = np.interp(action[0], [-1, 1], [0.01, 1.0])
            kde = np.interp(action[1], [-1, 1], [0.01, 1.0])
            ku = np.interp(action[2], [-1, 1], [0.1, 10.0])

            obs, step_qc, terminated, truncated, info = env.step(action)
            cumulative_qc += step_qc
            done = terminated or truncated

            unwrapped_env = env.unwrapped
            step_count = unwrapped_env.steps
            time_s = step_count * unwrapped_env.dt
            z_error = unwrapped_env.error_z

            actual_thrust = unwrapped_env.actual_thrust

            print(
                f"Step: {step_count:03d} | Time: {time_s:4.1f}s | Z: {unwrapped_env.current_z:5.2f}m | "
                f"Z_Error: {z_error:6.3f}m | Ke: {ke:5.3f}, Kde: {kde:5.3f}, Ku: {ku:5.2f} | "
                f"Thrust: {actual_thrust:6.2f}N | QC: {step_qc:7.2f}"
            )

            plt.pause(0.01)

    except KeyboardInterrupt:
        print("\n[!] Simulation stopped by user.")
    finally:
        print("-" * 85)
        print("DRL-FLC 3D SIMULATION FINISHED!")
        print(f"Total Steps        : {env.unwrapped.steps}")
        print(f"Max Overshoot (OS) : {env.unwrapped.max_overshoot:.3f} m")
        print(f"Cumulative QC      : {cumulative_qc:.2f}")
        print("=" * 85)
        plt.close("all")


def main():
    run_3d_simulation(stress_test=False)
    run_3d_simulation(stress_test=True)


if __name__ == "__main__":
    main()
