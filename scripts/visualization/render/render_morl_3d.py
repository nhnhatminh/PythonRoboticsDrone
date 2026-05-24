import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import SAC

# Dinh tuyen he thong lui ve goc
project_root = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)
if project_root not in sys.path:
    sys.path.append(project_root)

from config import DIR_CONFIG
from envs.morl_control_env import MORLControlEnv


def get_user_omega():
    # Yeu cau nguoi dung nhap vector uu tien omega tu ban phim de tuong tac truc tiep
    print("\n" + "=" * 85)
    print(" CHOOSE PREFERENCE VECTOR OMEGA (Precision, Energy, Smoothness) ")
    print("=" * 85)
    print("Example edge cases for Pareto Front:")
    print(" - Precision Priority : 1.0 0.0 0.0 (Fast tracking, aggressive thrust)")
    print(" - Energy Priority    : 0.0 1.0 0.0 (Slow tracking, minimal thrust)")
    print(" - Smoothness Priority: 0.0 0.0 1.0 (Very smooth and gradual control)")
    print(" - Balanced           : 0.33 0.33 0.34 (Optimal trade-off)")

    while True:
        try:
            user_input = input(
                "\nEnter 3 values separated by space (e.g., 1.0 0.0 0.0): "
            )
            values = [float(x) for x in user_input.strip().split()]

            if len(values) != 3:
                print("[!] Please enter exactly 3 numbers.")
                continue

            omega = np.array(values, dtype=np.float32)

            # Chuan hoa vector de tong bang 1 (Don hinh chuan Simplex)
            if np.sum(omega) == 0:
                print("[!] Sum of weights cannot be zero. Try again.")
                continue

            omega = omega / np.sum(omega)
            print(
                f"[OK] Normalized Omega Vector: [{omega[0]:.3f}, {omega[1]:.3f}, {omega[2]:.3f}]"
            )
            return omega

        except ValueError:
            print("[!] Invalid input. Please enter numbers only.")


def run_3d_simulation_morl(omega, stress_test=True):
    scenario = "Extreme Storm" if stress_test else "Calm Weather"
    print("\n" + "=" * 110)
    print(f" EVALUATING MULTI-OBJECTIVE AGENT 3D | {scenario} ")
    print("=" * 110)

    # Khoi tao moi truong voi che do hien thi 3D
    env = MORLControlEnv(render_mode="human", stress_test=stress_test)
    model_path = os.path.join(
        DIR_CONFIG["models"], "morl_control", "sac_morl_optimized"
    )

    if not os.path.exists(model_path + ".zip"):
        print(f"[ERROR] Model not found at {model_path}.zip")
        return

    # Tai mang No-ron da muc tieu Conditioned-SAC
    model = SAC.load(model_path, env=env)
    print("[OK] MORL C-SAC Agent loaded successfully.")

    # Tiem vector uu tien omega vao moi truong thong qua tham so options
    obs, info = env.reset(options={"omega": omega})
    done = False
    cumulative_scalar_reward = 0.0

    print(
        f"=> Starting 3D flight simulation (Stress Test: {stress_test}) (Press Ctrl+C to stop)..."
    )

    try:
        while not done:
            # Tac tu C-SAC dua ra hanh dong dua tren trang thai dong hoc va omega hien tai
            action, _ = model.predict(obs, deterministic=True)

            # Cap nhat moi truong vat ly
            obs, step_reward, terminated, truncated, info = env.step(action)
            cumulative_scalar_reward += step_reward
            done = terminated or truncated

            # Trich xuat du lieu chi tiet tu moi truong thuc
            unwrapped = env.unwrapped
            step_count = unwrapped.steps
            z_error = unwrapped.error_z
            actual_thrust = unwrapped.actual_thrust

            # Chuyen doi trong so phan bo sang % de hien thi telemetry
            pct_pid = unwrapped.w_pid * 100.0
            pct_flc = unwrapped.w_flc * 100.0
            pct_lqr = unwrapped.w_lqr * 100.0

            # Trich xuat vector phan thuong thanh phan
            vector_r = info["vector_reward"]

            # In log dong bo hien thi ro su tuong tac giua phan bo chuyen gia va da muc tieu
            print(
                f"Step:{step_count:03d} | Z_Err:{z_error:6.3f}m | "
                f"PID:{pct_pid:4.1f}% FLC:{pct_flc:4.1f}% LQR:{pct_lqr:4.1f}% | "
                f"Thr:{actual_thrust:5.2f}N | "
                f"R_Vec:[{vector_r[0]:5.2f}, {vector_r[1]:6.2f}, {vector_r[2]:6.2f}] | "
                f"R_Sca:{step_reward:7.2f}"
            )

            # Giu nhip Render 3D khop voi Frame Rate (Chong nghen CPU)
            plt.pause(0.01)

    except KeyboardInterrupt:
        print("\n[!] Simulation stopped by user.")
    finally:
        print("-" * 110)
        print("MORL 3D SIMULATION FINISHED!")
        print(f"Total Steps        : {env.unwrapped.steps}")
        print(f"Max Overshoot (OS) : {env.unwrapped.max_overshoot:.3f} m")
        print(f"Cumulative Reward  : {cumulative_scalar_reward:.2f}")
        print("=" * 110)
        plt.close("all")


def main():
    # Lay vector uu tien tu nguoi dung
    omega = get_user_omega()

    # Khoi chay mo phong 3D trong dieu kien Sieu bao de thay ro su danh doi Pareto
    run_3d_simulation_morl(omega, stress_test=True)


if __name__ == "__main__":
    main()
