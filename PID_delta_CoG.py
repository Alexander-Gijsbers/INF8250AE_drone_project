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

# Trajectory parameterization constants
TAKEOFF_TIME = 2.0
FLIGHT_DURATION = 8.0
MAX_DURATION = 30.0  # Safety timeout if the drone fails to converge

# End-state convergence thresholds
POS_TOL = 0.05      # [m] Max distance from final target position
VEL_TOL = 0.05      # [m/s] Max residual linear speed
SETTLE_TIME = 0.5   # [s] Time the drone must remain within tolerances

# Crazyflie 2.1 Datasheet & Package Parameters:
# - Crazyflie 2.1 takeoff weight: 29.0 g (0.029 kg)

CF21_BASE_MASS = 0.029                                   # [kg] Crazyflie 2.1 takeoff weight

# - PACKAGE MASS absolute limit at 7.5mm offset: 7g. Try 6g for more stable flight.
DEFAULT_PAYLOAD_MASS = 0.0065                           # [kg] 12g package held by 4 arms
INITIAL_PKG_POS = np.array([0.0, 0.0, -0.014])           # [m] Package centered beneath drone (4 intact arms)
POST_BREAK_PKG_POS = np.array([0.0, -0.0075, -0.020])    # [m] Package shifted 7.5mm to RIGHT (-Y) & lower (-Z)

# Trigger times chosen strictly before halfway to each trajectory's stopping condition:
# - 'hover' settles around ~3.0–3.5s -> triggers at 0.8s (< 1.5s halfway mark)
# - 'line' and 'figure8' settle around ~11.0–12.5s -> trigger at 3.5s (< 5.5s halfway mark)
BREAK_TIMES = {
    "hover": 0.8,
    "line": 3.5,
    "figure8": 3.5,
}


class PackagePayloadAviary(CtrlAviary):
    """
    Extends CtrlAviary with Crazyflie 2.1 mass (29g) and a configurable package mass.
    Computes the composite Center of Gravity (CoG) locally in the drone's body frame
    so any change in package mass or package position dynamically updates the system CoG,
    moment of inertia, and gravitational torque.
    """

    def __init__(
        self,
        *args,
        base_mass: float = CF21_BASE_MASS,
        payload_mass: float = DEFAULT_PAYLOAD_MASS,
        initial_pkg_pos: np.ndarray = INITIAL_PKG_POS,
        post_break_pkg_pos: np.ndarray = POST_BREAK_PKG_POS,
        **kwargs,
    ):
        self.payload_mass = float(payload_mass)
        self.initial_pkg_pos = np.asarray(initial_pkg_pos, dtype=float)
        self.post_break_pkg_pos = np.asarray(post_break_pkg_pos, dtype=float)

        self.arms_broken = False
        self.current_pkg_pos = self.initial_pkg_pos.copy()
        self.local_cog = np.zeros(3)

        super().__init__(*args, **kwargs)

        # Override URDF default mass (27g) with Crazyflie 2.1 takeoff mass (29g)
        self.M = float(base_mass)
        self.GRAVITY = self.G * self.M
        self.local_cog = self.compute_local_cog()

    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self.update_package_state(payload_mass=self.payload_mass, arms_broken=False)
        return obs, info

    @property
    def total_mass(self) -> float:
        return float(self.M + self.payload_mass)

    def compute_local_cog(self) -> np.ndarray:
        """
        Calculates the composite Center of Gravity (CoG) of the drone + package system
        in the drone's local body frame:
            r_CoG = (m_drone * r_drone + m_pkg * r_pkg) / (m_drone + m_pkg)
        """
        drone_cog_local = np.zeros(3)  # Drone body origin [0, 0, 0]
        return (self.M * drone_cog_local + self.payload_mass * self.current_pkg_pos) / self.total_mass

    def update_package_state(
        self,
        payload_mass: float | None = None,
        arms_broken: bool | None = None,
        pkg_pos: np.ndarray | None = None,
    ):
        """
        Updates package mass and/or arm state, locally recomputes the mass-weighted
        system CoG, and updates PyBullet's rigid-body mass and inertia tensor.
        """
        if payload_mass is not None:
            self.payload_mass = float(payload_mass)

        if arms_broken is not None:
            self.arms_broken = bool(arms_broken)
            if pkg_pos is None:
                self.current_pkg_pos = (
                    self.post_break_pkg_pos.copy() if self.arms_broken else self.initial_pkg_pos.copy()
                )

        if pkg_pos is not None:
            self.current_pkg_pos = np.asarray(pkg_pos, dtype=float)

        # Recompute local system CoG based on current drone mass and package mass
        self.local_cog = self.compute_local_cog()

        # Update diagonal inertia about the body origin via the parallel-axis theorem
        rx, ry, rz = self.current_pkg_pos
        base_inertia = np.diag(self.J).copy()
        shifted_inertia = base_inertia + self.payload_mass * np.array([
            ry**2 + rz**2,
            rx**2 + rz**2,
            rx**2 + ry**2,
        ])

        p.changeDynamics(
            self.DRONE_IDS[0],
            -1,
            mass=self.total_mass,
            localInertiaDiagonal=shifted_inertia.tolist(),
            physicsClientId=self.CLIENT,
        )

    def trigger_arm_break(self, broken: bool = True):
        """Convenience wrapper to trigger the 2-arm release with current package mass."""
        self.update_package_state(arms_broken=broken)

    def _physics(self, rpm, nth_drone):
        # 1. Apply standard motor thrusts and yaw torques
        super()._physics(rpm, nth_drone)

        # 2. Apply gravitational torque generated by the mass-dependent local CoG offset
        _, orn = p.getBasePositionAndOrientation(
            self.DRONE_IDS[nth_drone],
            physicsClientId=self.CLIENT,
        )
        rot_mat = np.array(p.getMatrixFromQuaternion(orn)).reshape(3, 3)
        world_cog_offset = rot_mat @ self.local_cog

        total_gravity_force = np.array([0.0, 0.0, -self.total_mass * self.G])
        cog_torque = np.cross(world_cog_offset, total_gravity_force)

        p.applyExternalTorque(
            self.DRONE_IDS[nth_drone],
            -1,
            torqueObj=cog_torque.tolist(),
            flags=p.WORLD_FRAME,
            physicsClientId=self.CLIENT,
        )


def get_trajectory_point(traj_type: str, t: float) -> tuple[np.ndarray, bool]:
    """
    Returns (target_pos, path_finished) at simulation time t using position-only references.
    `path_finished` becomes True once the reference path reaches its final waypoint.
    """
    hover_alt = 1.0

    if traj_type == "hover":
        return np.array([0.0, 0.0, hover_alt]), True

    # Takeoff & stabilize at [0, 0, 1.0] before starting dynamic trajectories
    if t < TAKEOFF_TIME:
        return np.array([0.0, 0.0, hover_alt]), False

    raw_tau = t - TAKEOFF_TIME
    path_finished = bool(raw_tau >= FLIGHT_DURATION)

    if traj_type == "line":
        start_pos = np.array([0.0, 0.0, hover_alt])
        end_pos = np.array([2.0, 1.0, 1.5])
        alpha = np.clip(raw_tau / FLIGHT_DURATION, 0.0, 1.0)
        return start_pos + alpha * (end_pos - start_pos), path_finished

    elif traj_type == "figure8":
        tau = min(raw_tau, FLIGHT_DURATION)
        amp_x = 1.2
        amp_y = 0.6
        omega = 2 * np.pi / FLIGHT_DURATION

        x = amp_x * np.sin(omega * tau)
        y = amp_y * np.sin(2 * omega * tau)
        z = hover_alt
        return np.array([x, y, z]), path_finished

    else:
        raise ValueError(f"Unknown trajectory type: {traj_type}")


def draw_reference_trajectory(client_id: int, traj_type: str, steps: int = 200):
    """Draws the full reference path as a green line inside the PyBullet GUI."""
    nominal_duration = TAKEOFF_TIME if traj_type == "hover" else (TAKEOFF_TIME + FLIGHT_DURATION)
    times = np.linspace(0, nominal_duration, steps)
    points = [get_trajectory_point(traj_type, t)[0] for t in times]
    for i in range(len(points) - 1):
        p.addUserDebugLine(
            points[i],
            points[i + 1],
            lineColorRGB=[0.1, 0.85, 0.2],
            lineWidth=2.5,
            physicsClientId=client_id,
        )


def compute_benchmark_metrics(df: pd.DataFrame) -> dict:
    """Computes overall and post-break tracking metrics for PID vs. PPO/SAC comparison."""
    err_vec = df[["x", "y", "z"]].values - df[["target_x", "target_y", "target_z"]].values
    err_norm = np.linalg.norm(err_vec, axis=1)
    total_rmse = float(np.sqrt(np.mean(err_norm**2)))

    post_mask = df["arms_broken"].values
    if np.any(post_mask):
        post_df = df[post_mask]
        post_err = err_norm[post_mask]
        post_rmse = float(np.sqrt(np.mean(post_err**2)))
        peak_post_err = float(np.max(post_err))
        max_lat_drift = float(np.max(np.abs(post_df["y"].values - post_df["target_y"].values)))

        # Recovery time: time from arm break until error stays below POS_TOL (0.05 m)
        break_t = float(post_df["time"].iloc[0])
        above_tol = np.where(post_err >= POS_TOL)[0]
        if len(above_tol) == 0:
            recovery_time = 0.0
        elif above_tol[-1] < len(post_err) - 1:
            recovery_time = float(post_df["time"].iloc[above_tol[-1] + 1] - break_t)
        else:
            recovery_time = float("nan")
    else:
        post_rmse = float("nan")
        peak_post_err = float("nan")
        max_lat_drift = float("nan")
        recovery_time = float("nan")

    return {
        "total_rmse": total_rmse,
        "post_break_rmse": post_rmse,
        "peak_post_err": peak_post_err,
        "max_lateral_drift_y": max_lat_drift,
        "recovery_time_s": recovery_time,
    }


def plot_and_save_results(df: pd.DataFrame, traj_type: str, save_dir: str):
    """Generates a 3D trajectory plot and XYZ time-series tracking plots with CoG-shift markers."""
    os.makedirs(save_dir, exist_ok=True)

    metrics = compute_benchmark_metrics(df)
    elapsed = df["time"].iloc[-1]
    total_g = df["total_mass"].iloc[-1] * 1000.0
    final_cog_y_mm = df["cog_y"].iloc[-1] * 1000.0

    # Locate the exact row where the 2 arms let loose
    break_rows = df[df["arms_broken"]]
    has_break = not break_rows.empty
    break_row = break_rows.iloc[0] if has_break else None

    # Save raw CSV for PPO / SAC comparison
    csv_path = os.path.join(save_dir, f"pid_{traj_type}.csv")
    df.to_csv(csv_path, index=False)

    # Create figure: 3D view on left, XYZ subplots on right
    fig = plt.figure(figsize=(14, 6))
    fig.suptitle(
        f"PID Baseline (CF2.1 {total_g:.1f}g, System Y-CoG: {final_cog_y_mm:.2f}mm) — '{traj_type}' | "
        f"3D RMSE: {metrics['total_rmse']:.4f} m | Peak Post-Break Err: {metrics['peak_post_err']:.4f} m",
        fontsize=12.5,
        fontweight="bold",
    )

    # 1. 3D Trajectory Plot
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    ax3d.plot(df["target_x"], df["target_y"], df["target_z"], "g--", linewidth=2, label="Reference")
    ax3d.plot(df["x"], df["y"], df["z"], "b-", linewidth=1.8, label="Actual (PID)")
    ax3d.scatter(df["x"].iloc[0], df["y"].iloc[0], df["z"].iloc[0], color="black", s=40, label="Start")
    if has_break:
        ax3d.scatter(
            break_row["x"],
            break_row["y"],
            break_row["z"],
            color="darkorange",
            marker="^",
            s=80,
            zorder=5,
            label=f"2 Arms Loose (t={break_row['time']:.2f}s)",
        )
    ax3d.scatter(df["x"].iloc[-1], df["y"].iloc[-1], df["z"].iloc[-1], color="red", s=40, label="End")
    ax3d.set_xlabel("X [m]")
    ax3d.set_ylabel("Y [m]")
    ax3d.set_zlabel("Z [m]")
    ax3d.set_title(f"3D Flight Path (Duration: {elapsed:.2f}s)")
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
        if has_break:
            ax.axvline(
                break_row["time"],
                color="darkorange",
                linestyle=":",
                linewidth=1.8,
                label=f"2 Arms Loose (CoG Y: {final_cog_y_mm:.2f}mm)",
            )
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
    print(
        f"Saved telemetry to {csv_path} | Total 3D RMSE: {metrics['total_rmse']:.4f} m | "
        f"Post-Break RMSE: {metrics['post_break_rmse']:.4f} m | "
        f"Peak Error: {metrics['peak_post_err']:.4f} m | "
        f"Max Y Drift: {metrics['max_lateral_drift_y']:.4f} m | "
        f"Recovery Time: {metrics['recovery_time_s']:.2f} s"
    )
    plt.show()


def run_simulation(
    traj_type: str = "figure8",
    payload_mass: float = DEFAULT_PAYLOAD_MASS,
    gui: bool = True,
    save_dir: str = "results",
):
    ctrl_freq = 48
    pyb_freq = 240
    init_xyz = np.array([[0.0, 0.0, 0.05]])

    env = PackagePayloadAviary(
        drone_model=DroneModel.CF2X,
        num_drones=1,
        initial_xyzs=init_xyz,
        physics=Physics.PYB,
        pyb_freq=pyb_freq,
        ctrl_freq=ctrl_freq,
        payload_mass=payload_mass,
        gui=gui,
        record=False,
    )

    # Calibrate nominal hover gravity for the initial loaded takeoff mass (29g CF2.1 + package)
    # so pre-break altitude has zero steady-state droop; controller remains blind to the mid-flight CoG shift.
    ctrl = DSLPIDControl(drone_model=DroneModel.CF2X)
    ctrl.GRAVITY = env.total_mass * env.G
    obs, _ = env.reset()

    print(
        f"Initialized CF2.1 ({env.M*1000:.1f}g) + Package ({env.payload_mass*1000:.1f}g) = "
        f"{env.total_mass*1000:.1f}g | Initial Local System CoG: "
        f"{(env.local_cog * 1000).round(2).tolist()} mm"
    )

    if gui:
        p.resetDebugVisualizerCamera(
            cameraDistance=3.2,
            cameraYaw=45,
            cameraPitch=-30,
            cameraTargetPosition=[0.5, 0.2, 1.0],
            physicsClientId=env.CLIENT,
        )
        draw_reference_trajectory(env.CLIENT, traj_type)

    break_time = BREAK_TIMES[traj_type]
    max_steps = int(MAX_DURATION * ctrl_freq)
    required_settled_steps = int(SETTLE_TIME * ctrl_freq)
    settled_steps = 0
    stop_reason = f"Safety timeout reached ({MAX_DURATION:.1f}s)"
    actual_break_time = None

    action = np.zeros((1, 4))
    log_records = []
    prev_pos = obs[0][0:3].copy()

    start_time = time.time()
    for i in range(max_steps):
        sim_time = i / ctrl_freq

        # Trigger 2 left arms letting loose -> package shifts right (-Y), dynamically shifting system CoG
        if not env.arms_broken and sim_time >= break_time:
            prev_cog_mm = (env.local_cog * 1000).round(2).tolist()
            env.trigger_arm_break(broken=True)
            new_cog_mm = (env.local_cog * 1000).round(2).tolist()
            actual_break_time = sim_time
            print(
                f"[t = {sim_time:.2f}s] 2 left arms let loose! Package mass: {env.payload_mass*1000:.1f}g "
                f"(Total: {env.total_mass*1000:.1f}g) | Local System CoG: {prev_cog_mm} mm -> {new_cog_mm} mm"
            )
            if gui:
                p.addUserDebugPoints(
                    [obs[0][0:3].tolist()],
                    [[1.0, 0.5, 0.0]],
                    pointSize=12.0,
                    physicsClientId=env.CLIENT,
                )

        target_pos, path_finished = get_trajectory_point(traj_type, sim_time)

        # Position-only control: DSLPIDControl infers velocity damping and motor RPMs
        action[0, :], _, _ = ctrl.computeControlFromState(
            control_timestep=env.CTRL_TIMESTEP,
            state=obs[0],
            target_pos=target_pos,
        )

        obs, _, terminated, truncated, _ = env.step(action)
        curr_pos = obs[0][0:3]
        curr_rpy = obs[0][7:10]
        curr_vel = obs[0][10:13]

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
            "roll": curr_rpy[0],
            "pitch": curr_rpy[1],
            "yaw": curr_rpy[2],
            "rpm_0": action[0, 0],
            "rpm_1": action[0, 1],
            "rpm_2": action[0, 2],
            "rpm_3": action[0, 3],
            "payload_mass": env.payload_mass,
            "total_mass": env.total_mass,
            "cog_x": env.local_cog[0],
            "cog_y": env.local_cog[1],
            "cog_z": env.local_cog[2],
            "arms_broken": env.arms_broken,
        })

        if gui:
            sync(i, start_time, env.CTRL_TIMESTEP)

        # Safety abort if the drone ever flips or hits the ground after takeoff
        if sim_time > 0.5 and (curr_pos[2] < 0.03 or abs(curr_rpy[0]) > 1.05 or abs(curr_rpy[1]) > 1.05):
            stop_reason = (
                f"Drone crashed/flipped at t = {sim_time:.2f}s "
                f"(z={curr_pos[2]:.3f}m, roll={np.rad2deg(curr_rpy[0]):.1f}°, pitch={np.rad2deg(curr_rpy[1]):.1f}°)"
            )
            break

        # Check end-state convergence once the reference path has reached its final point
        pos_error = np.linalg.norm(curr_pos - target_pos)
        speed = np.linalg.norm(curr_vel)

        if path_finished and pos_error < POS_TOL and speed < VEL_TOL:
            settled_steps += 1
        else:
            settled_steps = 0

        if settled_steps >= required_settled_steps:
            stop_reason = f"End state reached at t = {sim_time:.2f}s (pos_err={pos_error:.4f}m, speed={speed:.4f}m/s)"
            break

        if terminated or truncated:
            stop_reason = f"Environment terminated early at t = {sim_time:.2f}s"
            break

    env.close()
    print(stop_reason)
    if actual_break_time is not None and sim_time > 0:
        pct = 100.0 * actual_break_time / sim_time
        print(f"Arm-break timing check: triggered at {actual_break_time:.2f}s / {sim_time:.2f}s ({pct:.1f}% of flight)")

    df = pd.DataFrame(log_records)
    plot_and_save_results(df, traj_type, save_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Crazyflie 2.1 PID baseline with mass-dependent local CoG shift.")
    parser.add_argument(
        "--trajectory",
        type=str,
        default="figure8",
        choices=["hover", "line", "figure8"],
        help="Trajectory type to track (hover, line, figure8)",
    )
    parser.add_argument(
        "--payload-mass",
        type=float,
        default=DEFAULT_PAYLOAD_MASS,
        help="Package mass in kg (default: 0.012 kg; CF2.1 max recommended payload is 0.015 kg)",
    )
    parser.add_argument("--no-gui", action="store_true", help="Disable PyBullet 3D GUI for fast headless runs")
    parser.add_argument("--save-dir", type=str, default="results", help="Directory to save plots and CSV logs")
    args = parser.parse_args()

    run_simulation(
        traj_type=args.trajectory,
        payload_mass=args.payload_mass,
        gui=not args.no_gui,
        save_dir=args.save_dir,
    )


"""
RUN AS:
python PID_delta_CoG.py --trajectory (hover|line|figure8) --payload-mass 0.012
"""