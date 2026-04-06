import os
import sys
import gymnasium as gym
import numpy as np
from gymnasium import spaces

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
python_robotics_path = os.path.join(
    project_root,
    "external_libs",
    "PythonRobotics",
    "AerialNavigation",
    "drone_3d_trajectory_following",
)
sys.path.append(python_robotics_path)

from Quadrotor import Quadrotor


class DronePIDEnv(gym.Env):
    def __init__(self):
        super(DronePIDEnv, self).__init__()

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(3,), dtype=np.float32
        )

        self.m = 0.2
        self.g = 9.81
        self.dt = 0.1
        self.target_z = 10.0
        self.w_e, self.w_u, self.w_os, self.w_ts = 1.0, 0.1, 5.0, 0.01

        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.drone = Quadrotor(
            x=0, y=0, z=5.0, roll=0, pitch=0, yaw=0, size=1, show_animation=False
        )

        self.current_z = 5.0
        self.v_z = 0.0
        self.error_z = self.target_z - self.current_z
        self.integral_error = 0.0
        self.prev_error = self.error_z

        self.steps = 0
        self.max_overshoot = 0.0

        return self._get_obs(), {}

    def _get_obs(self):
        return np.array([self.error_z, self.v_z, self.integral_error], dtype=np.float32)

    def step(self, action):
        self.steps += 1

        kp = (action[0] + 1.0) * 5.0
        ki = (action[1] + 1.0) * 0.05
        kd = (action[2] + 1.0) * 2.5

        self.error_z = self.target_z - self.current_z
        self.integral_error += self.error_z * self.dt
        derivative = (self.error_z - self.prev_error) / self.dt

        thrust = self.m * (
            self.g + kp * self.error_z + ki * self.integral_error + kd * derivative
        )

        wind_noise = np.random.normal(0, 0.1)
        thrust += wind_noise

        acc_z = (thrust / self.m) - self.g
        self.v_z += acc_z * self.dt
        self.current_z += self.v_z * self.dt

        self.drone.update_pose(0, 0, self.current_z, 0, 0, 0)

        reward = -(self.w_e * abs(self.error_z) + self.w_u * np.sum(action**2))

        overshoot = self.current_z - self.target_z
        self.max_overshoot = max(self.max_overshoot, overshoot)

        self.prev_error = self.error_z
        terminated = bool(self.steps >= 200 or abs(self.error_z) > 15.0)

        if terminated:
            reward -= self.w_os * max(0, self.max_overshoot) + self.w_ts * self.steps

        return self._get_obs(), float(reward), terminated, False, {}

    def render(self):
        pass
