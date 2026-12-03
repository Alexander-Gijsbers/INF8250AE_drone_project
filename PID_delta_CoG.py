import os
import time
import argparse
import json
import numpy as np
import pandas as pd
import pybullet as p
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation

from gym_pybullet_drones.envs.CtrlAviary import CtrlAviary
from gym_pybullet_drones.control.DSLPIDControl import DSLPIDControl
from gym_pybullet_drones.utils.enums import DroneModel, Physics
from gym_pybullet_drones.utils.utils import sync

# Trajectory parameterization constants
TAKEOFF_TIME = 2.0
FLIGHT_DURATION = 8.0
MAX_DURATION = 14.0  # Fixed evaluation, including four seconds after the path ends

# End-state convergence thresholds
POS_TOL = 0.05      # [m] Max distance from final target position
VEL_TOL = 0.05      # [m/s] Max residual linear speed
SETTLE_TIME = 0.5   # [s] Time the drone must remain within tolerances

# Crazyflie 2.1 Datasheet & Package Parameters:
# - Crazyflie 2.1 takeoff weight: 29.0 g (0.029 kg)

CF21_BASE_MASS = 0.029                                   # [kg] Crazyflie 2.1 takeoff weight

# Payload mass is an experiment parameter; feasibility depends on motor limits.
DEFAULT_PAYLOAD_MASS = 0.0065                           # [kg] 6.5g package held by 4 supports
INITIAL_PKG_POS = np.array([0.0, 0.0, -0.014])           # [m] Package centered beneath drone (4 intact arms)
POST_BREAK_PKG_POS = np.array([0.0, -0.0075, -0.020])    # [m] Package shifted 7.5mm to RIGHT (-Y) & lower (-Z)

# Prescribed support-failure time for each trajectory, in simulation seconds.
BREAK_TIMES = {
    "hover": 0.8,
    "line": 3.5,
    "figure8": 3.5,
}

_DEFAULT_RNG = np.random.default_rng()
_SEEDED_RNGS: dict[int, np.random.Generator] = {}


def randomize_scenario(
    seed: int | None = None,
    traj_type: str = "figure8",
    duration: float = MAX_DURATION,
) -> tuple[float, np.ndarray, float]:
    """Return a fresh (payload_mass, post_break_pkg_pos, break_time) on every call.

    When an integer `seed` is provided, its generator state persists across calls
    so repeated calls with the same seed return distinct scenarios reproducibly.
    """
    if traj_type not in BREAK_TIMES:
        raise ValueError(f"Unknown trajectory type: {traj_type}")
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("duration must be finite and positive")

    if seed is None:
        rng = _DEFAULT_RNG
    else:
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise TypeError("seed must be an int or None")
        seed_key = int(seed)
        if seed_key not in _SEEDED_RNGS:
            _SEEDED_RNGS[seed_key] = np.random.default_rng(seed_key)
        rng = _SEEDED_RNGS[seed_key]

    # 1. Randomized package mass [kg] (3.0 g to 10.0 g)
    payload_mass = float(rng.uniform(0.003, 0.010))

    # 2. Randomized 3D post-break package position [m] (4.0 mm to 10.0 mm radial offset)
    shift_radius = float(rng.uniform(0.004, 0.010))
    shift_angle = float(rng.uniform(0.0, 2.0 * np.pi))
    post_break_pkg_pos = np.array(
        [
            shift_radius * np.cos(shift_angle),
            shift_radius * np.sin(shift_angle),
            float(rng.uniform(-0.022, -0.017)),
        ],
        dtype=float,
    )

    # 3. Randomized arm-break time [s], bounded to fit inside `duration`
    if traj_type == "hover":
        t_min = min(1.0, 0.35 * duration)
        t_max = max(t_min + 0.2, duration - 1.5)
    else:
        t_min = min(TAKEOFF_TIME + 0.5, 0.4 * duration)
        t_max = max(
            t_min + 0.2,
            min(TAKEOFF_TIME + FLIGHT_DURATION - 1.5, duration - 1.5),
        )
    break_time = float(rng.uniform(t_min, t_max))

    return payload_mass, post_break_pkg_pos, break_time


class PackagePayloadAviary(CtrlAviary):
    """Single CF2X carrying a rigid payload through a fixed PyBullet joint.

    The package is a small solid sphere (5 mm radius). Its shape supplies a
    finite intrinsic inertia. Package collisions are omitted for this flight
    experiment. The drone retains its URDF inertia and motor geometry, with
    its bare mass overridden to base_mass.

    A support failure prescribes a new attachment position instantaneously.
    This models two rigid configurations, without simulating the movement
    between them or the associated internal forces and momentum transfer.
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
        self.base_mass = float(base_mass)
        self.payload_mass = float(payload_mass)
        if not np.isfinite(self.base_mass) or self.base_mass <= 0:
            raise ValueError("base_mass must be finite and positive")
        if not np.isfinite(self.payload_mass) or self.payload_mass < 0:
            raise ValueError("payload_mass must be finite and nonnegative")
        self.initial_pkg_pos = self._package_position(initial_pkg_pos)
        self.post_break_pkg_pos = self._package_position(post_break_pkg_pos)
        self.current_pkg_pos = self.initial_pkg_pos.copy()
        self.payload_radius = 0.005
        self.payload_id = None
        self.payload_constraint = None
        self.arms_broken = False
        self.local_cog = np.zeros(3)
        super().__init__(*args, **kwargs)

    @staticmethod
    def _package_position(value):
        position = np.asarray(value, dtype=float)
        if position.shape != (3,) or not np.all(np.isfinite(position)):
            raise ValueError("Package position must contain three finite coordinates")
        return position.copy()

    def _housekeeping(self):
        # BaseAviary calls this on construction and after every resetSimulation.
        super()._housekeeping()
        if self.NUM_DRONES != 1 or self.DRONE_MODEL != DroneModel.CF2X:
            raise ValueError("PackagePayloadAviary supports one CF2X drone")
        if self.PHYSICS == Physics.DYN:
            raise ValueError("The payload joint requires PyBullet physics")
        self.payload_id = None
        self.payload_constraint = None
        self.arms_broken = False
        self.current_pkg_pos = self.initial_pkg_pos.copy()
        self.M = self.base_mass
        self.GRAVITY = self.M * self.G
        # Preserve the model's hardware RPM limits when adding load.
        p.changeDynamics(
            self.DRONE_IDS[0], -1, mass=self.base_mass,
            localInertiaDiagonal=np.diag(self.J).tolist(),
            physicsClientId=self.CLIENT,
        )
        self.payload_visual = p.createVisualShape(
            p.GEOM_SPHERE, radius=self.payload_radius,
            rgbaColor=[1.0, 0.55, 0.1, 1.0], physicsClientId=self.CLIENT,
        )
        self.update_package_state()

    @property
    def total_mass(self) -> float:
        return self.base_mass + self.payload_mass

    def compute_local_cog(self) -> np.ndarray:
        return self.payload_mass * self.current_pkg_pos / self.total_mass

    def update_package_state(
        self,
        payload_mass: float | None = None,
        arms_broken: bool | None = None,
        pkg_pos: np.ndarray | None = None,
    ):
        """Replace the rigid attachment, preserving the drone's pose and twist.

        Package velocity is initialized to rigid-body velocity at the new
        attachment, avoiding a constraint impulse caused by inconsistent
        initial velocities. The prescribed shift itself is an idealization.
        """
        mass = self.payload_mass if payload_mass is None else float(payload_mass)
        if not np.isfinite(mass) or mass < 0:
            raise ValueError("payload_mass must be finite and nonnegative")
        broken = self.arms_broken if arms_broken is None else bool(arms_broken)
        position = self.current_pkg_pos.copy()
        if arms_broken is not None:
            position = self.post_break_pkg_pos.copy() if broken else self.initial_pkg_pos.copy()
        if pkg_pos is not None:
            position = self._package_position(pkg_pos)
        self.payload_mass = mass
        self.arms_broken = broken
        self.current_pkg_pos = position
        self.local_cog = self.compute_local_cog()

        if self.payload_constraint is not None:
            p.removeConstraint(self.payload_constraint, physicsClientId=self.CLIENT)
            self.payload_constraint = None
        if self.payload_id is not None:
            p.removeBody(self.payload_id, physicsClientId=self.CLIENT)
            self.payload_id = None
        if self.payload_mass == 0:
            return

        drone = self.DRONE_IDS[0]
        drone_pos, drone_orn = p.getBasePositionAndOrientation(drone, physicsClientId=self.CLIENT)
        linear_vel, angular_vel = p.getBaseVelocity(drone, physicsClientId=self.CLIENT)
        rotation = np.array(p.getMatrixFromQuaternion(drone_orn)).reshape(3, 3)
        world_offset = rotation @ self.current_pkg_pos
        self.payload_id = p.createMultiBody(
            baseMass=self.payload_mass,
            baseCollisionShapeIndex=-1,
            baseVisualShapeIndex=self.payload_visual,
            basePosition=(np.asarray(drone_pos) + world_offset).tolist(),
            baseOrientation=drone_orn,
            physicsClientId=self.CLIENT,
        )
        sphere_inertia = 0.4 * self.payload_mass * self.payload_radius**2
        p.changeDynamics(
            self.payload_id, -1, localInertiaDiagonal=[sphere_inertia] * 3,
            linearDamping=0, angularDamping=0, physicsClientId=self.CLIENT,
        )
        p.resetBaseVelocity(
            self.payload_id,
            linearVelocity=(np.asarray(linear_vel) + np.cross(angular_vel, world_offset)).tolist(),
            angularVelocity=angular_vel,
            physicsClientId=self.CLIENT,
        )
        self.payload_constraint = p.createConstraint(
            parentBodyUniqueId=drone, parentLinkIndex=-1,
            childBodyUniqueId=self.payload_id, childLinkIndex=-1,
            jointType=p.JOINT_FIXED, jointAxis=[0, 0, 0],
            parentFramePosition=self.current_pkg_pos.tolist(),
            childFramePosition=[0, 0, 0],
            physicsClientId=self.CLIENT,
        )
        p.changeConstraint(self.payload_constraint, maxForce=10.0, physicsClientId=self.CLIENT)

    def trigger_arm_break(self, broken: bool = True):
        self.update_package_state(arms_broken=broken)



class PayloadPIDControl(DSLPIDControl):
    """DSLPIDControl attitude law with an explicit correction cap and diagnostics.

    Adapted from gym-pybullet-drones/control/DSLPIDControl.py (MIT license).
    The correction cap is in the library's mixer command units, not N m.
    Motor PWM and environment RPM limits still constrain the applied action.
    """

    def __init__(self, correction_limit=6000.0, **kwargs):
        super().__init__(**kwargs)
        self.correction_limit = correction_limit
        self.attitude_limited = False
        self.motor_limited = False

    def _dslPIDAttitudeControl(self, control_timestep, thrust, cur_quat,
                               target_euler, target_rpy_rates):
        current_rotation = np.array(p.getMatrixFromQuaternion(cur_quat)).reshape(3, 3)
        current_rpy = np.array(p.getEulerFromQuaternion(cur_quat))
        target_rotation = Rotation.from_euler('XYZ', target_euler).as_matrix()
        rotation_error_matrix = (
            target_rotation.T @ current_rotation
            - current_rotation.T @ target_rotation
        )
        rotation_error = np.array([
            rotation_error_matrix[2, 1], rotation_error_matrix[0, 2],
            rotation_error_matrix[1, 0],
        ])
        rate_error = target_rpy_rates - (current_rpy - self.last_rpy) / control_timestep
        self.last_rpy = current_rpy
        self.integral_rpy_e -= rotation_error * control_timestep
        self.integral_rpy_e = np.clip(self.integral_rpy_e, -1500.0, 1500.0)
        self.integral_rpy_e[:2] = np.clip(self.integral_rpy_e[:2], -1.0, 1.0)
        correction = (
            -self.P_COEFF_TOR * rotation_error
            + self.D_COEFF_TOR * rate_error
            + self.I_COEFF_TOR * self.integral_rpy_e
        )
        self.attitude_limited = bool(np.any(np.abs(correction) > self.correction_limit))
        correction = np.clip(correction, -self.correction_limit, self.correction_limit)
        pwm = thrust + self.MIXER_MATRIX @ correction
        self.motor_limited = bool(np.any((pwm < self.MIN_PWM) | (pwm > self.MAX_PWM)))
        pwm = np.clip(pwm, self.MIN_PWM, self.MAX_PWM)
        return self.PWM2RPM_SCALE * pwm + self.PWM2RPM_CONST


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



def get_trajectory_velocity(traj_type: str, t: float) -> np.ndarray:
    """Analytical derivative of the existing position reference.

    The line and figure-eight references have abrupt velocity changes at
    their start and end. Both controllers are evaluated on that same path.
    """
    if traj_type == "hover" or t < TAKEOFF_TIME or t >= TAKEOFF_TIME + FLIGHT_DURATION:
        return np.zeros(3)
    if traj_type == "line":
        return np.array([2.0, 1.0, 0.5]) / FLIGHT_DURATION
    if traj_type == "figure8":
        omega = 2 * np.pi / FLIGHT_DURATION
        tau = t - TAKEOFF_TIME
        return np.array([
            1.2 * omega * np.cos(omega * tau),
            1.2 * omega * np.cos(2 * omega * tau),
            0.0,
        ])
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

        # First full SETTLE_TIME window below POS_TOL after the shift.
        # This is a dwell-based recovery metric, not a guarantee of permanence.
        break_t = float(post_df["time"].iloc[0])
        if "shift_time" in post_df and post_df["shift_time"].notna().any():
            break_t = float(post_df["shift_time"].dropna().iloc[0])
        step = float(np.median(np.diff(df["time"].values)))
        dwell_samples = int(np.ceil(SETTLE_TIME / step - 1e-9)) + 1
        recovery_time = float("nan")
        if len(post_err) >= dwell_samples:
            within_tolerance = (post_err < POS_TOL).astype(int)
            counts = np.convolve(within_tolerance, np.ones(dwell_samples, dtype=int), mode="valid")
            windows = np.flatnonzero(counts == dwell_samples)
            if len(windows):
                recovery_time = float(post_df["time"].iloc[windows[0]] - break_t)

    else:
        post_rmse = float("nan")
        peak_post_err = float("nan")
        max_lat_drift = float("nan")
        recovery_time = float("nan")

    tracking_mask = (df["time"].values >= TAKEOFF_TIME) & (
        df["time"].values < TAKEOFF_TIME + FLIGHT_DURATION
    )
    tracking_rmse = float("nan")
    if np.any(tracking_mask):
        tracking_rmse = float(np.sqrt(np.mean(err_norm[tracking_mask]**2)))

    return {
        "total_rmse": total_rmse,
        "tracking_rmse": tracking_rmse,
        "attitude_limited_fraction": float(df["attitude_limited"].mean()) if "attitude_limited" in df else float("nan"),
        "motor_limited_fraction": float(df["motor_limited"].mean()) if "motor_limited" in df else float("nan"),
        "rpm_limited_fraction": float(df["rpm_limited"].mean()) if "rpm_limited" in df else float("nan"),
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
    controller_label = df["controller"].iloc[0] if "controller" in df else "original"
    total_g = df["total_mass"].iloc[-1] * 1000.0
    final_cog_xy_mm = np.hypot(df["cog_x"].iloc[-1], df["cog_y"].iloc[-1]) * 1000.0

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
        f"PID {controller_label} (CF2X payload model {total_g:.1f}g, XY-CoG: {final_cog_xy_mm:.2f}mm) — '{traj_type}' | "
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
                label=f"2 Arms Loose (XY-CoG: {final_cog_xy_mm:.2f}mm)",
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
        f"Recovery (0.5s dwell): {metrics['recovery_time_s']:.2f} s"
    )
    print(
        f"Moving-path RMSE: {metrics['tracking_rmse']:.4f} m | "
        f"Attitude-cap fraction: {metrics['attitude_limited_fraction']:.3f} | "
        f"Motor-PWM clip fraction: {metrics['motor_limited_fraction']:.3f}"
    )
    plt.show()
    plt.close(fig)


def run_simulation(
    traj_type: str = "figure8",
    gui: bool = True,
    save_dir: str = "results",
    controller: str = "improved",
    ctrl_freq: int | None = None,
    duration: float = MAX_DURATION,
    seed: int | None = None,
):
    if controller not in ("original", "improved"):
        raise ValueError("controller must be original or improved")
    if ctrl_freq is None:
        ctrl_freq = 120 if controller == "improved" else 48
    if ctrl_freq <= 0 or 240 % ctrl_freq != 0:
        raise ValueError("ctrl_freq must be a positive divisor of 240 Hz")
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("duration must be finite and positive")

    payload_mass, post_pkg_pos, break_time = randomize_scenario(
        seed=seed,
        traj_type=traj_type,
        duration=duration,
    )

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
        post_break_pkg_pos=post_pkg_pos,
        gui=gui,
        record=False,
    )

    # Calibrate nominal hover gravity for the initial loaded takeoff mass (29g CF2.1 + package)
    # so pre-break altitude has zero steady-state droop; controller remains blind to the mid-flight CoG shift.
    ctrl = PayloadPIDControl(
        drone_model=DroneModel.CF2X,
        correction_limit=6000.0 if controller == "improved" else 3200.0,
    )
    ctrl.GRAVITY = env.total_mass * env.G
    obs, _ = env.reset()

    print(
        f"Initialized CF2X payload model ({env.M*1000:.1f}g) + Package ({env.payload_mass*1000:.1f}g) = "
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

    max_steps = max(1, int(np.ceil(duration * ctrl_freq)))
    required_settled_steps = int(SETTLE_TIME * ctrl_freq)
    settled_steps = 0
    stop_reason = f"Completed fixed evaluation ({max_steps / ctrl_freq:.2f}s)"
    run_status = "completed"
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

        target_vel = get_trajectory_velocity(traj_type, sim_time)
        control_vel = target_vel if controller == "improved" else np.zeros(3)
        action[0, :], _, _ = ctrl.computeControlFromState(
            control_timestep=env.CTRL_TIMESTEP,
            state=obs[0],
            target_pos=target_pos,
            target_vel=control_vel,
        )

        obs, _, terminated, truncated, _ = env.step(action)
        # Log the returned state at the end of the control interval.
        sample_time = (i + 1) / ctrl_freq
        sample_target, sample_finished = get_trajectory_point(traj_type, sample_time)
        sample_velocity = get_trajectory_velocity(traj_type, sample_time)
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
            "time": sample_time,
            "x": curr_pos[0],
            "y": curr_pos[1],
            "z": curr_pos[2],
            "target_x": sample_target[0],
            "target_vx": sample_velocity[0],
            "target_y": sample_target[1],
            "target_vy": sample_velocity[1],
            "target_z": sample_target[2],
            "target_vz": sample_velocity[2],
            "roll": curr_rpy[0],
            "pitch": curr_rpy[1],
            "yaw": curr_rpy[2],
            "vx": curr_vel[0],
            "vy": curr_vel[1],
            "vz": curr_vel[2],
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
            "shift_time": actual_break_time,
            "controller": controller,
            "control_hz": ctrl_freq,
            "attitude_limited": ctrl.attitude_limited,
            "motor_limited": ctrl.motor_limited,
            "rpm_limited": bool(np.any(action[0] > env.MAX_RPM)),
        })

        if gui:
            sync(i, start_time, env.CTRL_TIMESTEP)

        # Safety abort if the drone ever flips or hits the ground after takeoff
        if sim_time > 0.5 and (curr_pos[2] < 0.03 or abs(curr_rpy[0]) > 1.05 or abs(curr_rpy[1]) > 1.05):
            stop_reason = (
                f"Ground/tilt cutoff at t = {sample_time:.2f}s "
                f"(z={curr_pos[2]:.3f}m, roll={np.rad2deg(curr_rpy[0]):.1f}°, pitch={np.rad2deg(curr_rpy[1]):.1f}°)"
            )
            run_status = "failed"
            break

        # Check end-state convergence once the reference path has reached its final point
        pos_error = np.linalg.norm(curr_pos - sample_target)
        speed = np.linalg.norm(curr_vel)

        if sample_finished and pos_error < POS_TOL and speed < VEL_TOL:
            settled_steps += 1
        else:
            settled_steps = 0

        if terminated or truncated:
            stop_reason = f"Environment terminated early at t = {sample_time:.2f}s"
            run_status = "terminated"
            break

    env.close()
    print(stop_reason)
    settled = run_status == "completed" and settled_steps >= required_settled_steps
    print(f"Controller: {controller} | Control: {ctrl_freq} Hz | Final settled: {settled}")
    if actual_break_time is not None and sim_time > 0:
        pct = 100.0 * actual_break_time / sample_time
        print(f"Arm-break timing check: triggered at {actual_break_time:.2f}s / {sample_time:.2f}s ({pct:.1f}% of flight)")

    df = pd.DataFrame(log_records)
    df["run_status"] = run_status
    df["final_settled"] = settled
    os.makedirs(save_dir, exist_ok=True)
    summary = compute_benchmark_metrics(df)
    summary.update(controller=controller, control_hz=ctrl_freq, physics_hz=pyb_freq,
                   duration_s=sample_time, payload_mass_kg=payload_mass, shift=True,
                   seed=seed, post_break_pkg_pos_m=post_pkg_pos.tolist(),
                   scheduled_break_time_s=break_time,
                   run_status=run_status, final_settled=settled,
                   correction_limit=ctrl.correction_limit,
                   position_kp=ctrl.P_COEFF_FOR.tolist(), position_ki=ctrl.I_COEFF_FOR.tolist(),
                   position_kd=ctrl.D_COEFF_FOR.tolist(), attitude_kp=ctrl.P_COEFF_TOR.tolist(),
                   attitude_ki=ctrl.I_COEFF_TOR.tolist(), attitude_kd=ctrl.D_COEFF_TOR.tolist())
    # JSON null represents an undefined metric, such as recovery after failure.
    summary = {key: None if isinstance(value, float) and not np.isfinite(value) else value
               for key, value in summary.items()}
    with open(os.path.join(save_dir, f"pid_{traj_type}_summary.json"), "w") as output:
        json.dump(summary, output, indent=2)
    plot_and_save_results(df, traj_type, save_dir)
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run PID baseline with randomized payload mass, shift, and break time.")
    parser.add_argument(
        "--trajectory",
        type=str,
        default="figure8",
        choices=["hover", "line", "figure8"],
        help="Trajectory type to track (hover, line, figure8)",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed for scenario sampling")
    parser.add_argument("--duration", type=float, default=MAX_DURATION, help="Fixed evaluation length in seconds")
    parser.add_argument("--controller", choices=["original", "improved"], default="improved")
    parser.add_argument("--ctrl-freq", type=int, default=None, help="Override controller frequency; positive divisor of 240")
    parser.add_argument("--no-gui", action="store_true", help="Disable PyBullet 3D GUI for fast headless runs")
    parser.add_argument("--save-dir", type=str, default="results", help="Directory to save plots and CSV logs")
    args = parser.parse_args()

    run_simulation(
        traj_type=args.trajectory,
        gui=not args.no_gui,
        save_dir=args.save_dir,
        controller=args.controller,
        ctrl_freq=args.ctrl_freq,
        duration=args.duration,
        seed=args.seed,
    )


"""
RUN AS:
python PID_delta_CoG.py --trajectory (hover|line|figure8) --payload-mass 0.0065
"""