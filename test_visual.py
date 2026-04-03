import sys
import os

print("=" * 50)
print("SIMULATION VISUALIZATION TEST - PYTHONROBOTICS")
print("=" * 50)

# 1. Trỏ đường dẫn vào thư mục PythonRobotics
project_root = os.path.dirname(os.path.abspath(__file__))
python_robotics_path = os.path.join(project_root, "external_libs", "PythonRobotics")
sys.path.append(python_robotics_path)

try:
    # 2. Import module mô phỏng drone 3D
    from AerialNavigation.drone_3d_trajectory_following import (
        drone_3d_trajectory_following as drone_sim,
    )

    print("[OK] Successfully connected to the physics simulation library.")
    print(
        "=> Initializing Matplotlib... Please wait for the 3D graphics window to appear."
    )
    print(
        "=> Note: The original simulation script may take a few seconds to calculate the trajectory before rendering."
    )

    # 3. Chạy hàm main() của thư viện để kích hoạt visualization
    drone_sim.main()

except ModuleNotFoundError as e:
    print(f"\n[PATH ERROR] Module not found: {e}")
    print(
        "Please verify that the 'PythonRobotics' folder is correctly placed inside 'external_libs'."
    )
except Exception as e:
    print(f"\n[SIMULATION ERROR] An error occurred during execution: {e}")
