import sys

print("=" * 50)
print("KIỂM TRA MÔI TRƯỜNG DRL - LUẬN ÁN TỐI ƯU QC")
print("=" * 50)
print(f"Python version: {sys.version.split(' ')[0]}\n")

try:
    # Kiểm tra tính toán ma trận
    import numpy as np

    print(f"[OK] Numpy version: {np.__version__}")

    # Kiểm tra công cụ vẽ đồ thị (phục vụ vẽ quỹ đạo Drone)
    import matplotlib

    print(f"[OK] Matplotlib version: {matplotlib.__version__}")

    # Kiểm tra Framework môi trường
    import gymnasium as gym

    print(f"[OK] Gymnasium version: {gym.__version__}")

    # Kiểm tra Framework thuật toán DRL
    import stable_baselines3 as sb3

    print(f"[OK] Stable-Baselines3 version: {sb3.__version__}")

    # Kiểm tra load core module của PPO và SAC
    from stable_baselines3 import PPO, SAC

    print("[OK] Modules PPO và SAC đã sẵn sàng!")

    print("\n=> TẤT CẢ CÁC THƯ VIỆN ĐÃ ĐƯỢC CÀI ĐẶT HOÀN HẢO.")
    print("=> Môi trường sẵn sàng để bắt đầu code Task 1.")

except ImportError as e:
    print(f"\n[LỖI] Thiếu thư viện: {e}")
    print(
        "Vui lòng kiểm tra lại quá trình pip install hoặc xem bạn đã activate Virtual Environment chưa."
    )
