import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))

PYTHON_ROBOTICS_PATH = os.path.join(
    PROJECT_ROOT,
    "external_libs",
    "PythonRobotics",
    "AerialNavigation",
    "drone_3d_trajectory_following",
)

# Tự động nạp thư viện ngoài vào sys.path để toàn dự án có thể gọi Quadrotor
if PYTHON_ROBOTICS_PATH not in sys.path:
    sys.path.append(PYTHON_ROBOTICS_PATH)

# Đồng bộ 100% với thông số gốc từ thư viện PythonRobotics và thiết kế của bạn
PHYSICS_CONFIG = {
    "mass": 0.2,
    "gravity": 9.81,
    "ixx": 1.0,
    "iyy": 1.0,
    "izz": 1.0,
    "dt": 0.1,
    "max_thrust": 15.0,
    "min_thrust": -15.0,
}

# Lưu trữ trọng số Quality Cost gốc phục vụ cho kịch bản Ablation Study sau này
QC_CONFIG = {"k_e": 0.5, "w_2": 0.05, "w_du": 0.1, "w_3": 5.0, "w_4": 0.01}

# Cấu hình siêu tham số huấn luyện mạng PPO
TRAIN_CONFIG = {
    "learning_rate": 3e-4,
    "batch_size": 256,  # Tăng batch_size để ổn định Gradient
    "n_steps": 2048,
    "n_epochs": 10,
    "gamma": 0.99,
    "ent_coef": 0.0,  # Tắt khám phá cưỡng bức vì trick 5.0m của bạn đã xử lý hoàn hảo
}

# Hạ tầng quản lý thư mục tập trung
DIR_CONFIG = {
    "logs": os.path.join(PROJECT_ROOT, "logs"),
    "models": os.path.join(PROJECT_ROOT, "models"),
    "results_figures": os.path.join(PROJECT_ROOT, "results", "figures"),
    "results_trajectory": os.path.join(PROJECT_ROOT, "results", "trajectory_data"),
    "results_analysis": os.path.join(PROJECT_ROOT, "results", "analysis"),
}


def init_project_dirs():
    for path in DIR_CONFIG.values():
        os.makedirs(path, exist_ok=True)


init_project_dirs()
