import os
import time
import argparse
import numpy as np
import pandas as pd
import pybullet as p
import matplotlib.pyplot as plt

from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.utils.enums import DroneModel, Physics
from gym_pybullet_drones.utils.utils import sync


def get_trajectory_point(traj_type: str, t: float, total_duration: float):
    """
    Returns (target_pos, target_vel, target_rpy) at simulation time t.
    Includes a 2.0s takeoff/stabilization phase at [0, 0, 1.0] for moving trajectories.
    """
    target_rpy = np.zeros(3)
    hover_alt = 1.0
    takeoff_time = 2.0

    if traj_type == "hover":
        # Step response test: climb to 1.0m and hold steady
        target_pos = np.array([0.0, 0.0, hover_alt])
        target_vel = np.zeros(3)
        return target_pos, target_vel, target_rpy

    # Takeoff & stabilize at [0, 0, 1.0] before starting dynamic trajectories
    if t < takeoff_time:
        target_pos = np.array([0.0, 0.0, hover_alt])
        target_vel = np.zeros(3)
        return target_pos, target_vel, target_rpy

    tau = t - takeoff_time
    flight_duration = max(total_duration - takeoff_time, 1e-6)

    if traj_type == "line":
        # Fly linearly from [0, 0, 1.0] to [2.0, 1.0, 1.5]
        start_pos = np.array([0.0, 0.0, hover_alt])
        end_pos = np.array([2.0, 1.0, 1.5])
        alpha = np.clip(tau / flight_duration, 0.0, 1.0)

        target_pos = start_pos + alpha * (end_pos - start_pos)
        target_vel = (end_pos - start_pos) / flight_duration if alpha < 1.0 else np.zeros(3)
        return target_pos, target_vel, target_rpy

    elif traj_type == "figure8":
        # Lemniscate / Lissajous figure-8 in the XY plane at z = 1.0m
        amp_x = 1.2
        amp_y = 0.6
        omega = 2 * np.pi / flight_duration  # 1 full loop over remaining duration

        x = amp_x * np.sin(omega * tau)
        y = amp_y * np.sin(2 * omega * tau)
        z = hover_alt

        vx = amp_x * omega * np.cos(omega * tau)
        vy = 2 * amp_y * omega * np.cos(2 * omega * tau)
        vz = 0.0

        target_pos = np.array([x, y, z])
        target_vel = np.array([vx, vy, vz])
        return target_pos, target_vel, target_rpy

    else:
        raise ValueError(f"Unknown trajectory type: {traj_type}")


def draw_reference_trajectory(client_id: int, traj_type: str, duration: float, steps: int = 200):
    """Draws the full reference path as a green line inside the PyBullet GUI."""
    times = np.linspace(0, duration, steps)
    points = [get_trajectory_point(traj_type, t, duration)[0] for t in times]
    for i in range(len(points) - 1):
        p.addUserDebugLine(
            points[i],
            points[i + 1],
            lineColorRGB=[0.1, 0.85, 0.2],
            lineWidth=2.5,
            physicsClientId=client_id,
        )


def plot_and_save_results(df: pd.DataFrame, traj_type: str, save_dir: str):
    """Generates a 3D trajectory plot and XYZ time-series tracking plots."""
    os.makedirs(save_dir, exist_ok=True)

    # Calculate 3D Position RMSE
    pos_err = df[["x", "y", "z"]].values - df[["target_x", "target_y", "target_z"]].values
    rmse = np.sqrt(np.mean(np.sum(pos_err**2, axis=1)))

    # Save raw CSV for later RL comparison
    csv_path = os.path.join(save_dir, f"pid_{traj_type}.csv")
    df.to_csv(csv_path, index=False)

    # Create figure: 3D view on left, XYZ subplots on right
    fig = plt.figure(figsize=(14, 6))
    fig.suptitle(f"PID Baseline — Trajectory: '{traj_type}' | Total 3D RMSE: {rmse:.4f} m", fontsize=13, fontweight="bold")

    # 1. 3D Trajectory Plot
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    ax3d.plot(df["target_x"], df["target_y"], df["target_z"], "g--", linewidth=2, label="Reference")
    ax3d.plot(df["x"], df["y"], df["z"], "b-", linewidth=1.8, label="Actual (PID)")
    ax3d.scatter(df["x"].iloc[0], df["y"].iloc[0], df["z"].iloc[0], color="black", s=40, label="Start")
    ax3d.scatter(df["x"].iloc[-1], df["y"].iloc[-1], df["z"].iloc[-1], color="red", s=40, label="End")
    ax3d.set_xlabel("X [m]")
    ax3d.set_ylabel("Y [m]")
    ax3d.set_zlabel("Z [m]")
    ax3d.set_title("3D Flight Path")
    ax3d.legend()

    # Equalize 3D axis scaling so trajectories aren't visually distorted
    max_range = np.array([
        np.ptp(df[["x", "target_x"]].values),
        np.ptp(df[["y", "target_y"]].values),
        np.ptp(df[["z", "target_z"]].values),
    ]).max() / 2.0
    max_range = max(max_range, 0.5)
    mid_x = np.mean([df["x"].min(), df["x"].max()])
    mid_y = np.mean([df["y"].min(), df["y"].max()])
    mid_z = np.mean([df["z"].min(), df["z"].max()])
    ax3d.set_xlim(mid_x - max_range, mid_x + max_range)
    ax3d.set_ylim(mid_y - max_range, mid_y + max_range)
    ax3d.set_zlim(max(0, mid_z - max_range), mid_z + max_range)

    # 2. Time-series Subplots (X, Y, Z)
    axes_labels = [("x", "target_x", "X [m]"), ("y", "target_y", "Y [m]"), ("z", "target_z", "Z [m]")]
    for idx, (actual_col, target_col, ylabel) in enumerate(axes_labels, start=1):
        ax = fig.add_subplot(3, 2, idx * 2)
        ax.plot(df["time"], df[target_col], "g--", linewidth=1.5, label="Target")
        ax.plot(df["time"], df[actual_col], "b-", linewidth=1.5, label="Actual")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        if idx == 1:
            ax.set_title("Axis Tracking Over Time")
            ax.legend(loc="upper right")
        if idx == 3:
            ax.set_xlabel("Time [s]")

    plt.tight_layout()
    plot_path = os.path.join(save_dir, f"pid_{traj_type}.png")
    plt.savefig(plot_path, dpi=200)
    print(f"Saved plot to {plot_path}")
    print(f"Saved telemetry to {csv_path} (3D RMSE: {rmse:.4f} m)")
    plt.show()


def run_simulation(traj_type: str = "figure8", duration: float = 12.0, gui: bool = True, save_dir: str = "results"):
    ctrl_freq = 48
    pyb_freq = 240
    init_xyz = np.array([[0.0, 0.0, 0.05]])

    env = CtrlAviary(
        drone_model=DroneModel.CF2X,
        num_drones=1,
        initial_xyzs=init_xyz,
        physics=Physics.PYB,
        pyb_freq=pyb_freq,
        ctrl_freq=ctrl_freq,
        gui=gui,
        record=False,
    )

    ctrl = DSLPIDControl(drone_model=DroneModel.CF2X)
    obs, _ = env.reset()

    if gui:
        # Frame the camera nicely and draw the reference trajectory in green
        p.resetDebugVisualizerCamera(
            cameraDistance=3.2,
            cameraYaw=45,
            cameraPitch=-30,
            cameraTargetPosition=[0.5, 0.2, 1.0],
            physicsClientId=env.CLIENT,
        )
        draw_reference_trajectory(env.CLIENT, traj_type, duration)

    num_steps = int(duration * ctrl_freq)
    action = np.zeros((1, 4))
    log_records = []
    prev_pos = obs[0][0:3].copy()

    start_time = time.time()
    for i in range(num_steps):
        sim_time = i / ctrl_freq
        target_pos, target_vel, target_rpy = get_trajectory_point(traj_type, sim_time, duration)

        # Compute PID motor RPMs from current state
        action[0, :], _, _ = ctrl.computeControlFromState(
            control_timestep=env.CTRL_TIMESTEP,
            state=obs[0],
            target_pos=target_pos,
            target_rpy=target_rpy,
            target_vel=target_vel,
        )

        obs, _, terminated, truncated, _ = env.step(action)
        curr_pos = obs[0][0:3]

        # Draw actual flown trail in red inside PyBullet GUI every 4 control steps
        if gui and i % 4 == 0 and i > 0:
            p.addUserDebugLine(
                prev_pos,
                curr_pos,
                lineColorRGB=[0.9, 0.15, 0.15],
                lineWidth=2.0,
                physicsClientId=env.CLIENT,
            )
            prev_pos = curr_pos.copy()

        log_records.append({
            "time": sim_time,
            "x": curr_pos[0],
            "y": curr_pos[1],
            "z": curr_pos[2],
            "target_x": target_pos[0],
            "target_y": target_pos[1],
            "target_z": target_pos[2],
            "rpm_0": action[0, 0],
            "rpm_1": action[0, 1],
            "rpm_2": action[0, 2],
            "rpm_3": action[0, 3],
        })

        if gui:
            sync(i, start_time, env.CTRL_TIMESTEP)

        if terminated or truncated:
            break

    env.close()

    df = pd.DataFrame(log_records)
    plot_and_save_results(df, traj_type, save_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run PID trajectory tracking baseline in gym-pybullet-drones.")
    parser.add_argument(
        "--trajectory",
        type=str,
        default="figure8",
        choices=["hover", "line", "figure8"],
        help="Trajectory type to track (hover, line, figure8)",
    )
    parser.add_argument("--duration", type=float, default=12.0, help="Simulation duration in seconds")
    parser.add_argument("--no-gui", action="store_true", help="Disable PyBullet 3D GUI for fast headless runs")
    parser.add_argument("--save-dir", type=str, default="results", help="Directory to save plots and CSV logs")
    args = parser.parse_args()

    run_simulation(
        traj_type=args.trajectory,
        duration=args.duration,
        gui=not args.no_gui,
        save_dir=args.save_dir,
    )


"""
RUN AS:
python PID.py --trajectory (hover|line|figure8) --duration (8|12|16)
"""