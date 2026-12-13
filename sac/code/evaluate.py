"""Evaluate PPO or SAC against PID on identical deterministic flight scenarios."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from stable_baselines3 import PPO, SAC

from drone_env import DronePayloadEnv
from gym_pybullet_drones.utils.utils import sync
from PID_delta_CoG import (
    PayloadPIDControl,
    DroneModel,
    get_trajectory_point,
    get_trajectory_velocity,
    compute_benchmark_metrics,
)


def plot_flight(df, destination, controller, trajectory):
    fig = plt.figure(figsize=(12, 7))
    ax = fig.add_subplot(2, 2, 1, projection="3d")
    ax.plot(df.target_x, df.target_y, df.target_z, "g--", label="Reference")
    ax.plot(df.x, df.y, df.z, "b-", label=controller.upper())
    ax.set(xlabel="X [m]", ylabel="Y [m]", zlabel="Z [m]")
    ax.legend()
    for index, axis in enumerate(["x", "y", "z"], start=2):
        ax = fig.add_subplot(2, 2, index)
        ax.plot(df.time, df["target_" + axis], "g--", label="Reference")
        ax.plot(df.time, df[axis], "b-", label=controller.upper())
        if df.shift_time.notna().any():
            ax.axvline(df.shift_time.dropna().iloc[0], color="orange", linestyle=":")
        ax.set(xlabel="Time [s]", ylabel=axis.upper() + " [m]")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(controller.upper() + " — " + trajectory)
    fig.tight_layout()
    fig.savefig(destination / "flight.png", dpi=150)
    plt.show()
    plt.close(fig)


def evaluate(
    model_path,
    output,
    trajectory="all",
    duration=14,
    shift=True,
    gui=False,
    payload_mass=0.0065,
    seed=10000,
    plots=False,
    algorithm="ppo",
):
    torch.set_num_threads(1)
    if algorithm not in ("ppo", "sac"):
        raise ValueError("algorithm must be ppo or sac")
    algorithm_class = PPO if algorithm == "ppo" else SAC
    model = algorithm_class.load(model_path, device="cpu")
    tasks = ["hover", "line", "figure8"] if trajectory == "all" else [trajectory]
    summaries = []
    for task in tasks:
        for name in [algorithm, "pid"]:
            env = DronePayloadEnv(
                trajectory=task,
                duration=duration,
                shift=shift,
                payload_mass=payload_mass,
                render_mode="human" if gui else None,
            )
            rows = []
            try:
                obs, info = env.reset(seed=seed)
                pid = PayloadPIDControl(drone_model=DroneModel.CF2X)
                pid.GRAVITY = env.plant.total_mass * env.plant.G
                start_time = time.time()
                while True:
                    t = env.steps * env.dt
                    if name == algorithm:
                        action, _ = model.predict(obs, deterministic=True)
                    else:
                        target, _ = get_trajectory_point(task, t)
                        rpm, _, _ = pid.computeControlFromState(
                            env.dt,
                            env.state,
                            target_pos=target,
                            target_vel=get_trajectory_velocity(task, t),
                        )
                        action = env.rpm_to_action(rpm)
                    rpm = env.action_to_rpm(action)
                    obs, reward, terminated, truncated, info = env.step(action)
                    s = info["state"]
                    target = info["target"]
                    rows.append(
                        dict(
                            time=info["time"],
                            x=s[0],
                            y=s[1],
                            z=s[2],
                            target_x=target[0],
                            target_y=target[1],
                            target_z=target[2],
                            vx=s[10],
                            vy=s[11],
                            vz=s[12],
                            roll=s[7],
                            pitch=s[8],
                            yaw=s[9],
                            rpm_0=rpm[0],
                            rpm_1=rpm[1],
                            rpm_2=rpm[2],
                            rpm_3=rpm[3],
                            payload_mass=env.plant.payload_mass,
                            total_mass=env.plant.total_mass,
                            cog_x=env.plant.local_cog[0],
                            cog_y=env.plant.local_cog[1],
                            cog_z=env.plant.local_cog[2],
                            arms_broken=info["arms_broken"],
                            shift_time=env.shift_time if info["arms_broken"] else None,
                            controller=name,
                            reward=reward,
                        )
                    )
                    if gui:
                        sync(env.steps - 1, start_time, env.dt)
                    if terminated or truncated:
                        break
            finally:
                env.close()
            df = pd.DataFrame(rows)
            error = np.linalg.norm(
                df[["x", "y", "z"]].values
                - df[["target_x", "target_y", "target_z"]].values,
                axis=1,
            )
            speed = np.linalg.norm(df[["vx", "vy", "vz"]].values, axis=1)
            dwell = int(0.5 * 120) + 1
            path_finished = bool(get_trajectory_point(task, float(df.time.iloc[-1]))[1])
            settled = (
                not info["failed"]
                and path_finished
                and len(df) >= dwell
                and bool(
                    np.all(error[-dwell:] < 0.05) and np.all(speed[-dwell:] < 0.05)
                )
            )
            summary = dict(
                controller=name,
                trajectory=task,
                seed=seed,
                shift=shift,
                payload_mass_kg=payload_mass,
                duration_s=float(df.time.iloc[-1]),
                failed=info["failed"],
                final_settled=settled,
                final_error_m=float(error[-1]),
                **compute_benchmark_metrics(df),
            )
            summary = {
                k: None if isinstance(v, float) and not np.isfinite(v) else v
                for k, v in summary.items()
            }
            destination = Path(output) / name / task
            destination.mkdir(parents=True, exist_ok=True)
            df.to_csv(destination / "flight.csv", index=False)
            with (destination / "summary.json").open("w") as file:
                json.dump(summary, file, indent=2)
            summaries.append(summary)
            print(json.dumps(summary), flush=True)
            if plots:
                plot_flight(df, destination, name, task)
    pd.DataFrame(summaries).to_csv(Path(output) / "comparison.csv", index=False)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=["ppo", "sac"], default="ppo")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--trajectory", choices=["all", "hover", "line", "figure8"], default="all"
    )
    parser.add_argument("--duration", type=float, default=14)
    parser.add_argument("--no-shift", action="store_true")
    parser.add_argument("--payload-mass", type=float, default=0.0065)
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args()
    evaluate(
        model_path=args.model,
        output=args.output or f"results/{args.algorithm}_comparison",
        trajectory=args.trajectory,
        algorithm=args.algorithm,
        duration=args.duration,
        shift=not args.no_shift,
        gui=args.gui,
        payload_mass=args.payload_mass,
        seed=args.seed,
        plots=args.plots,
    )


if __name__ == "__main__":
    main()
