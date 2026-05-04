import os
import sys
import time
import numpy as np
import scipy.linalg as la

# Lùi 2 cấp thư mục về project gốc
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.append(project_root)

# Đường dẫn tới thư viện vật lý
python_robotics_path = os.path.join(
    project_root,
    "external_libs",
    "PythonRobotics",
    "AerialNavigation",
    "drone_3d_trajectory_following",
)
sys.path.append(python_robotics_path)

from Quadrotor import Quadrotor


def main():
    print("=" * 75)
    print(" EVALUATING BASELINE LQR (STATIC BRYSON WEIGHTS) ")
    print("=" * 75)

    # 1. Cấu hình Vật lý và LQR tĩnh
    m, g, dt = 0.2, 9.81, 0.1
    target_z = 10.0
    current_z = 5.0
    v_z = 0.0
    error_z = target_z - current_z
    dot_error_z = 0.0
    integral_error = 0.0
    prev_u = 0.0

    drone = Quadrotor(
        x=0, y=0, z=current_z, roll=0, pitch=0, yaw=0, size=1, show_animation=True
    )

    # Ma trận Không gian trạng thái
    A = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    B = np.array([[0.0], [-1.0 / m], [0.0]], dtype=np.float32)

    # Quy tắc Bryson tĩnh
    Q_base = np.diag([0.0044, 0.04, 0.0025])
    R_base = np.array([[0.0044]])

    # LQR Tĩnh: Giải CARE một lần duy nhất
    S = la.solve_continuous_are(A, B, Q_base, R_base)
    K_static = np.linalg.inv(R_base) @ B.T @ S

    print(f"=> Fixed LQR Gain Matrix K: {np.round(K_static[0], 3)}")
    print("=> Starting flight simulation (Stress Test: True) (Press Ctrl+C to stop)...")

    # 2. Vòng lặp mô phỏng
    step_count = 0
    cumulative_qc = 0.0
    k_e, w_2, w_du = 0.5, 0.05, 0.01

    while step_count < 200:
        step_count += 1

        # Lấy trạng thái hiện tại
        X_state = np.array([[error_z], [dot_error_z], [integral_error]])

        # Điều khiển LQR
        delta_u = -(K_static @ X_state)[0, 0]
        u_t = delta_u / m
        u_t = np.clip(u_t, -15.0, 15.0)

        # Tính lực đẩy và cộng gió bão
        thrust = m * (g + u_t)
        time_t = step_count * dt
        wind_noise = 2.0 * np.sin(time_t) + np.random.normal(0, 0.5)
        thrust += wind_noise

        # Cập nhật động học
        acc_z = (thrust / m) - g
        v_z += acc_z * dt
        current_z += v_z * dt
        drone.update_pose(0, 0, current_z, 0, 0, 0)

        # Cập nhật trạng thái
        prev_error = error_z
        error_z = target_z - current_z
        dot_error_z = (error_z - prev_error) / dt
        integral_error = np.clip(integral_error + error_z * dt, -20.0, 20.0)

        # Đánh giá QC
        diff_u = u_t - prev_u
        prev_u = u_t
        step_qc = np.exp(-k_e * abs(error_z)) - (w_2 * (u_t**2)) - (w_du * (diff_u**2))
        if abs(error_z) < 2.0:
            step_qc += 2.0

        cumulative_qc += step_qc

        # In log
        print(
            f"Step: {step_count:03d} | Z_Error: {error_z:6.3f}m | "
            f"u_t: {u_t:6.2f} | Step QC: {step_qc:7.2f}"
        )

        # Dừng sớm nếu rơi tự do (Tự sát)
        if abs(error_z) > 15.0:
            print(f">>> DRONE CRASHED at Step {step_count}! Z_Error exceeded 15m.")
            break

        time.sleep(0.05)

    print("-" * 75)
    print("BASELINE LQR SIMULATION FINISHED!")
    print(f"Total Steps        : {step_count}")
    print(f"Cumulative QC      : {cumulative_qc:.2f}")
    print("=" * 75)


if __name__ == "__main__":
    main()
