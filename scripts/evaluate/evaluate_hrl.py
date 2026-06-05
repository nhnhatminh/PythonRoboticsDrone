import os
import sys
import time
import numpy as np
import pandas as pd
from stable_baselines3 import SAC

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if project_root not in sys.path:
    sys.path.append(project_root)

from config import DIR_CONFIG
from envs.hrl_control_env import HRLControlEnv

DATA_SAVE_DIR = os.path.join(DIR_CONFIG["results_trajectory"], "hrl_control")
os.makedirs(DATA_SAVE_DIR, exist_ok=True)


class FuzzyEngineLocal:
    # Bộ động cơ logic mờ cục bộ phục vụ trích xuất dữ liệu đối chứng cho chuyên gia Static FLC
    def __init__(self):
        self.mfs = {
            "NB": [-1.0, -1.0, -0.7, -0.4],
            "NS": [-0.6, -0.3, 0.0],
            "ZE": [-0.2, 0.0, 0.2],
            "PS": [0.0, 0.3, 0.6],
            "PB": [0.4, 0.7, 1.0, 1.0],
        }
        self.labels = ["NB", "NS", "ZE", "PS", "PB"]
        self.rules = np.array(
            [
                ["NB", "NB", "NB", "NS", "ZE"],
                ["NB", "NB", "NS", "ZE", "PS"],
                ["NB", "NS", "ZE", "PS", "PB"],
                ["NS", "ZE", "PS", "PB", "PB"],
                ["ZE", "PS", "PB", "PB", "PB"],
            ]
        )

    def _evaluate_mf(self, x, label):
        p = self.mfs[label]
        eps = 1e-9
        if len(p) == 3:
            return max(0.0, min((x - p[0]) / (p[1] - p[0] + eps), (p[2] - x) / (p[2] - p[1] + eps)))
        else:
            return max(0.0, min((x - p[0]) / (p[1] - p[0] + eps), 1.0, (p[3] - x) / (p[3] - p[2] + eps)))

    def inference(self, e, de):
        f_e = [self._evaluate_mf(e, l) for l in self.labels]
        f_de = [self._evaluate_mf(de, l) for l in self.labels]
        out_act = {l: 0.0 for l in self.labels}
        for i in range(5):
            for j in range(5):
                out_act[self.rules[i, j]] = max(out_act[self.rules[i, j]], min(f_e[i], f_de[j]))
        samples = np.linspace(-1.0, 1.0, 21)
        num, den = 0.0, 1e-9
        for x in samples:
            mu = max([min(self._evaluate_mf(x, l), out_act[l]) for l in self.labels])
            num += x * mu
            den += mu
        return num / den


def run_hrl_framework_episode(env, model=None, mode="hrl"):
    # Khối thực thi mô phỏng và bóc tách dữ liệu đa tần số (2 Hz và 10 Hz) từ cấu trúc HRL đề xuất
    obs, _ = env.reset()
    done = False
    
    micro_records = []
    macro_records = []
    macro_step = 0

    lqr_static_action = np.array([0.0, 0.0], dtype=np.float32)

    while not done:
        if mode == "hrl":
            action, _ = model.predict(obs, deterministic=True)
        else:
            action = lqr_static_action

        obs, meta_reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        macro_step += 1

        macro_records.append({
            "Macro_Step": macro_step,
            "Time(s)": macro_step * 0.5,
            "Q_Scale": info["q_scale"],
            "R_Scale": info["r_scale"],
            "Wind_Estimate": env.unwrapped.wind_estimate,
            "Meta_Reward": meta_reward
        })

        inner_z = info["inner_z"]
        inner_error = info["inner_error"]
        inner_thrust = info["inner_thrust"]
        inner_wind = info["inner_wind"]
        inner_u = info.get("inner_u", np.zeros(len(inner_z)))

        for j in range(len(inner_z)):
            global_base_step = (macro_step - 1) * 5 + j + 1
            micro_records.append({
                "Time(s)": global_base_step * 0.1,
                "Target_Z(m)": env.unwrapped.target_z,
                "Z(m)": inner_z[j],
                "Error(m)": inner_error[j],
                "U_TOTAL": inner_u[j],
                "Actual_Thrust": inner_thrust[j],
                "Wind_Noise": inner_wind[j]
            })

    return pd.DataFrame(micro_records), pd.DataFrame(macro_records)


def run_pure_standalone_baseline(seed, stress_test, mode="pid"):
    m, g, dt_base, tau, c_d = 0.2, 9.81, 0.1, 0.05, 0.05
    target_z, min_thrust, max_thrust = 10.0, 0.0, 15.0
    
    np.random.seed(seed)
    current_z, v_z = 5.0, 0.0
    error_z, dot_error_z, integral_error = 5.0, 0.0, 0.0
    prev_u, actual_thrust = m * g, m * g
    
    fuzzy_eng = FuzzyEngineLocal() if mode == "flc" else None
    records = []

    for step in range(1, 201):
        if mode == "pid":
            u_total = (5.65 * error_z) + (0.074 * integral_error) + (2.95 * dot_error_z)
        elif mode == "flc":
            e_norm = np.clip(error_z * 0.1, -1.0, 1.0)
            de_norm = np.clip(dot_error_z * 0.2, -1.0, 1.0)
            u_total = prev_u + (fuzzy_eng.inference(e_norm, de_norm) * 5.0)

        u_total = np.clip(u_total, -15.0, 15.0)
        target_thrust = m * (g + u_total)

        time_t = step * dt_base
        if stress_test:
            wind_noise = 1.0 * np.sin(time_t) + np.random.normal(0.0, 0.05)
            if (5.0 < time_t < 6.0) or (13.0 < time_t < 14.0):
                wind_noise += 1.5 * np.sign(np.sin(time_t))
        else:
            wind_noise = np.random.normal(0.0, 0.02)

        target_thrust += wind_noise
        actual_thrust += (target_thrust - actual_thrust) * (dt_base / tau)
        actual_thrust = np.clip(actual_thrust, min_thrust, max_thrust)

        drag_force = -c_d * np.abs(v_z) * v_z
        net_force = actual_thrust + drag_force - (m * g)
        acc_z = net_force / m

        v_z += acc_z * dt_base
        current_z += v_z * dt_base

        prev_error = error_z
        error_z = target_z - current_z
        dot_error_z = (error_z - prev_error) / dt_base
        integral_error = np.clip(integral_error + error_z * dt_base, -10.0, 10.0)
        
        prev_u = u_total

        records.append({
            "Time(s)": time_t,
            "Z(m)": current_z,
            "Error(m)": error_z,
            "U_TOTAL": u_total,
            "Actual_Thrust": actual_thrust,
            "Wind_Noise": wind_noise
        })
        
        if abs(error_z) > 15.0:
            break

    return pd.DataFrame(records)


def execute_trajectory_assessment(model_path):
    print("[*] Running Trajectory Dynamic Assessment for Multi-rate HRL Framework...")
    model = SAC.load(model_path)

    for stress in [False, True]:
        label = "true" if stress else "false"
        env = HRLControlEnv(render_mode=None, stress_test=stress)

        df_hrl_micro, df_hrl_macro = run_hrl_framework_episode(env, model=model, mode="hrl")
        df_lqr_micro, _ = run_hrl_framework_episode(env, mode="lqr")
        
        df_pid_micro = run_pure_standalone_baseline(seed=42, stress_test=stress, mode="pid")
        df_flc_micro = run_pure_standalone_baseline(seed=42, stress_test=stress, mode="flc")

        max_len = max(len(df_pid_micro), len(df_flc_micro), len(df_lqr_micro), len(df_hrl_micro))
        master_time = np.arange(max_len) * 0.1

        df_merged_micro = pd.DataFrame({
            "Time(s)": master_time,
            "Target_Z(m)": env.unwrapped.target_z,
            "PID_Z(m)": pd.Series(df_pid_micro["Z(m)"]),
            "FLC_Z(m)": pd.Series(df_flc_micro["Z(m)"]),
            "LQR_Z(m)": pd.Series(df_lqr_micro["Z(m)"]),
            "HRL_Z(m)": pd.Series(df_hrl_micro["Z(m)"]),
            "PID_Error(m)": pd.Series(df_pid_micro["Error(m)"]),
            "FLC_Error(m)": pd.Series(df_flc_micro["Error(m)"]),
            "LQR_Error(m)": pd.Series(df_lqr_micro["Error(m)"]),
            "HRL_Error(m)": pd.Series(df_hrl_micro["Error(m)"]),
            "PID_U_TOTAL": pd.Series(df_pid_micro["U_TOTAL"]),
            "FLC_U_TOTAL": pd.Series(df_flc_micro["U_TOTAL"]),
            "LQR_U_TOTAL": pd.Series(df_lqr_micro["U_TOTAL"]),
            "HRL_U_TOTAL": pd.Series(df_hrl_micro["U_TOTAL"]),
            "HRL_Thrust(N)": pd.Series(df_hrl_micro["Actual_Thrust"]),
            "Wind_Noise(N)": pd.Series(df_hrl_micro["Wind_Noise"])
        })

        df_merged_micro.to_csv(os.path.join(DATA_SAVE_DIR, f"micro_stress_{label}.csv"), index=False)
        df_hrl_macro.to_csv(os.path.join(DATA_SAVE_DIR, f"macro_stress_{label}.csv"), index=False)
        print(f"    -> Successfully Exported Micro & Macro Telemetry Suite for Scenario [Stress: {label}]")


def execute_monte_carlo_robustness(model_path, num_seeds=100):
    print(f"[*] Running Comprehensive Monte Carlo Robustness Test ({num_seeds} Seeds)...")
    model = SAC.load(model_path)
    env = HRLControlEnv(render_mode=None, stress_test=True)
    results = []

    for idx in range(num_seeds):
        seed = int(2026 + idx)
        record = {"Seed": seed}

        df_hrl, _ = run_hrl_framework_episode(env, model=model, mode="hrl")
        record["HRL_RMSE"] = np.sqrt(np.mean(np.square(df_hrl["Error(m)"])))
        record["HRL_Energy"] = np.mean(np.square(df_hrl["U_TOTAL"]))
        record["HRL_Chattering"] = np.mean(np.square(np.diff(df_hrl["U_TOTAL"])))

        df_lqr, _ = run_hrl_framework_episode(env, mode="lqr")
        record["LQR_RMSE"] = np.sqrt(np.mean(np.square(df_lqr["Error(m)"])))
        record["LQR_Energy"] = np.mean(np.square(df_lqr["U_TOTAL"]))
        record["LQR_Chattering"] = np.mean(np.square(np.diff(df_lqr["U_TOTAL"])))

        df_pid = run_pure_standalone_baseline(seed=seed, stress_test=True, mode="pid")
        record["PID_RMSE"] = np.sqrt(np.mean(np.square(df_pid["Error(m)"])))
        record["PID_Energy"] = np.mean(np.square(df_pid["U_TOTAL"]))
        record["PID_Chattering"] = np.mean(np.square(np.diff(df_pid["U_TOTAL"])))

        df_flc = run_pure_standalone_baseline(seed=seed, stress_test=True, mode="flc")
        record["FLC_RMSE"] = np.sqrt(np.mean(np.square(df_flc["Error(m)"])))
        record["FLC_Energy"] = np.mean(np.square(df_flc["U_TOTAL"]))
        record["FLC_Chattering"] = np.mean(np.square(np.diff(df_flc["U_TOTAL"])))

        results.append(record)

    df_mc = pd.DataFrame(results)
    save_path = os.path.join(DATA_SAVE_DIR, "monte_carlo_results.csv")
    df_mc.to_csv(save_path, index=False)
    print(f"    -> Exported Complete 4-Way Multi-Objective Monte Carlo Metrics: {save_path}")


def execute_latency_profiling(model_path, samples=1000):
    print(f"[*] Profiling HRL Macro-Agent Inference Latency Over {samples} Samples...")
    env = HRLControlEnv(render_mode=None, stress_test=False)
    model = SAC.load(model_path)

    obs, _ = env.reset()
    timings = []

    for _ in range(10):
        _ = model.predict(obs, deterministic=True)

    for _ in range(samples):
        start_time = time.perf_counter()
        _, _ = model.predict(obs, deterministic=True)
        end_time = time.perf_counter()
        timings.append((end_time - start_time) * 1000.0)

    df_latency = pd.DataFrame({"Inference_Time_ms": timings})
    save_path = os.path.join(DATA_SAVE_DIR, "inference_timings.csv")
    df_latency.to_csv(save_path, index=False)
    print(f"    -> Exported Hardware Telemetry Profile for 2Hz Supervisor: {save_path}")


def main():
    print("=" * 75)
    print(" UNIFIED MULTI-TIER EVALUATION PIPELINE FOR HIERARCHICAL DRL CONTROL ")
    print("=" * 75)

    model_path = os.path.join(DIR_CONFIG["models"], "hrl_control", "sac_hrl_optimized.zip")
    if not os.path.exists(model_path):
        print(f"[ERROR] Optimized SAC model weights missing for HRL Control. Execution aborted.")
        return

    execute_trajectory_assessment(model_path)
    execute_monte_carlo_robustness(model_path, num_seeds=100)
    execute_latency_profiling(model_path, samples=1000)
    print("[SUCCESS] Multi-tier evaluation for Hierarchical DRL completed.")


if __name__ == "__main__":
    main()