from stable_baselines3 import PPO
from envs.drone_pid_env import DronePIDEnv

env = DronePIDEnv()

# Khởi tạo mô hình PPO với policy MLP (Mạng thần kinh đa lớp)
model = PPO("MlpPolicy", env, verbose=1, tensorboard_log="./ppo_drone_logs/")

print("Start training Task 1...")
model.learn(total_timesteps=100000)

# Lưu model sau khi tối ưu QC
model.save("ppo_drone_pid_optimized")
