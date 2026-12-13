"""Gymnasium interface for direct four-motor payload control."""

import contextlib
import io

import gymnasium as gym
import numpy as np
import pybullet as p
from gymnasium import spaces
from experiment_protocol import (
    EVALUATION_DURATION_S,
    CONTROL_HZ,
    PHYSICS_HZ,
    INITIAL_XYZ_M,
    INITIAL_RPY_RAD,
    HOVER_SHIFT_TIME_S,
    FAILURE_GRACE_S,
    MIN_ALTITUDE_M,
    MAX_ROLL_PITCH_RAD,
    MAX_POSITION_ERROR_M,
    TRAINING_SCENARIOS_VERSION,
    sample_mixed_hover_scenario,
    REWARD_VERSIONS,
    compute_control_reward,
    observation_configuration,
    payload_displacement_features,
    TRAIN_HORIZONTAL_SHIFT_MM,
    TRAIN_VERTICAL_SHIFT_MM,
    CARDINAL_DIRECTIONS,
)

from PID_delta_CoG import (
    PackagePayloadAviary,
    DroneModel,
    Physics,
    BREAK_TIMES,
    get_trajectory_point,
    get_trajectory_velocity,
    draw_reference_trajectory,
    INITIAL_PKG_POS,
    POST_BREAK_PKG_POS,
)


class DronePayloadEnv(gym.Env):
    """PPO and PID share the same plant, references, limits, and stop rules.

    Observations (26 floats) contain world position error, world velocity,
    reference velocity, body rotation matrix, body angular velocity,
    previous normalized motor command, and measured mass relative to 35.5 g.
    With observe_payload=True, three actual payload-displacement values are
    appended, scaled by 10 mm. They are zero before the event (29 floats total).
    With observe_payload=False, the original 26-value layout is preserved.
    Actions command four RPMs, mapped continuously around known hover trim.

    near_target_probability optionally replaces a fraction of training resets
    with mildly perturbed airborne starts carrying an already-offset payload.
    It is disabled by default and forbidden in evaluation environments.
    """

    metadata = {"render_modes": ["human"], "render_fps": 120}

    def __init__(
        self,
        trajectory="figure8",
        training=False,
        shift=True,
        payload_mass=0.0065,
        duration=EVALUATION_DURATION_S,
        render_mode=None,
        shift_time=None,
        payload_displacement=None,
        training_scenarios="legacy",
        reward_version="R1",
        observe_payload=False,
        near_target_probability=0.0,
        random_shift_mm=0.0,
    ):
        super().__init__()
        if trajectory not in ("hover", "line", "figure8"):
            raise ValueError("trajectory must be hover, line, or figure8")
        if duration <= 0 or not np.isfinite(duration):
            raise ValueError("duration must be finite and positive")
        if payload_mass < 0 or not np.isfinite(payload_mass):
            raise ValueError("payload_mass must be finite and nonnegative")
        if render_mode not in (None, "human"):
            raise ValueError("render_mode must be None or human")
        if reward_version not in REWARD_VERSIONS:
            raise ValueError(f"reward_version must be one of {REWARD_VERSIONS}")
        self.reward_version = reward_version
        self.observe_payload = bool(observe_payload)
        self.observation_config = observation_configuration(self.observe_payload)
        self.trajectory = trajectory
        self.training = training
        if training_scenarios not in ("legacy", TRAINING_SCENARIOS_VERSION):
            raise ValueError("Unknown training scenario recipe")
        if training_scenarios == TRAINING_SCENARIOS_VERSION and trajectory != "hover":
            raise ValueError("The mixed-hover recipe requires trajectory=hover")
        self.training_scenarios = training_scenarios
        if (
            not np.isfinite(near_target_probability)
            or not 0 <= near_target_probability <= 1
        ):
            raise ValueError("near_target_probability must be finite and in [0, 1]")
        if near_target_probability and (
            not training
            or trajectory != "hover"
            or not shift
            or training_scenarios != TRAINING_SCENARIOS_VERSION
        ):
            raise ValueError(
                "Near-target resets require mixed-hover training with shift=True"
            )
        self.near_target_probability = float(near_target_probability)
        # Training only: every episode gets a sideways payload shift of 0 to random_shift_mm in a
        # random direction (6 mm down) at a random time in 0.5-10.5 s, as in the SAC shift training.
        if not np.isfinite(random_shift_mm) or random_shift_mm < 0:
            raise ValueError("random_shift_mm must be finite and nonnegative")
        if random_shift_mm and (not training or trajectory == "hover"):
            raise ValueError(
                "random_shift_mm applies to line or figure-eight training only"
            )
        self.random_shift_mm = float(random_shift_mm)
        self._near_target_rng = None
        self.training_reset_counts = dict(normal=0, near_target=0)
        self.shift = shift
        self.payload_mass = payload_mass
        self.duration = duration
        self.render_mode = render_mode
        self.shift_time_override = None if shift_time is None else float(shift_time)

        if self.shift_time_override is not None:
            if (
                not np.isfinite(self.shift_time_override)
                or self.shift_time_override < 0
            ):
                raise ValueError("shift_time must be finite and nonnegative")

            if self.shift and self.shift_time_override >= self.duration:
                raise ValueError("shift_time must occur before the episode ends")

        if payload_displacement is None:
            payload_displacement = POST_BREAK_PKG_POS - INITIAL_PKG_POS

        displacement = np.asarray(payload_displacement, dtype=float)

        if displacement.shape != (3,) or not np.all(np.isfinite(displacement)):
            raise ValueError("payload_displacement must contain three finite values")

        self.payload_displacement = displacement.copy()
        self.initial_pkg_pos = INITIAL_PKG_POS.copy()
        self.post_break_pkg_pos = self.initial_pkg_pos + self.payload_displacement
        self.control_hz = CONTROL_HZ
        self.dt = 1.0 / self.control_hz
        self.max_steps = int(np.ceil(duration * self.control_hz))
        self.action_space = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
        self.observation_space = spaces.Box(
            -np.inf,
            np.inf,
            shape=(self.observation_config["observation_size"],),
            dtype=np.float32,
        )
        self.plant = None
        self.previous_action = np.zeros(4)
        self.steps = 0
        self.finished = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        # A separate RNG leaves the normal scenario stream unchanged. A zero
        # probability takes the original reset path without extra random draws.
        if self.near_target_probability and (
            seed is not None or self._near_target_rng is None
        ):
            self._near_target_rng = np.random.default_rng(
                np.random.SeedSequence(seed, spawn_key=(8250,))
            )
        self.near_target_reset = bool(
            self.near_target_probability
            and self._near_target_rng.random() < self.near_target_probability
        )
        mass = self.payload_mass
        xyz = np.array(INITIAL_XYZ_M, dtype=float)
        rpy = np.array(INITIAL_RPY_RAD, dtype=float)
        self.shift_enabled = self.shift
        self.shift_time = (
            (
                HOVER_SHIFT_TIME_S
                if self.trajectory == "hover"
                else BREAK_TIMES[self.trajectory]
            )
            if self.shift_time_override is None
            else self.shift_time_override
        )
        self.actual_shift_time = None
        if self.training and self.training_scenarios == TRAINING_SCENARIOS_VERSION:
            scenario = sample_mixed_hover_scenario(
                self.np_random, allow_shift=self.shift, duration_s=self.duration
            )
            mass = scenario["payload_mass"]
            self.shift_enabled = scenario["shift"]
            self.shift_time = scenario["shift_time"]
            self.payload_displacement = scenario["payload_displacement"].copy()
            self.post_break_pkg_pos = self.initial_pkg_pos + self.payload_displacement
        elif self.training:
            mass = self.np_random.uniform(0.004, 0.008)
            if self.random_shift_mm:
                size = self.np_random.uniform(0.0, self.random_shift_mm) / 1000.0
                angle = self.np_random.uniform(0.0, 2.0 * np.pi)
                self.shift_enabled = True
                self.shift_time = float(self.np_random.uniform(0.5, 10.5))
                self.payload_displacement = np.array(
                    [size * np.cos(angle), size * np.sin(angle), -0.006]
                )
                self.post_break_pkg_pos = (
                    self.initial_pkg_pos + self.payload_displacement
                )
            elif self.shift:
                self.shift_enabled = bool(self.np_random.random() < 0.75)
                self.shift_time += self.np_random.uniform(-0.3, 0.3)
        if self.near_target_reset:
            rng = self._near_target_rng
            target, _ = get_trajectory_point("hover", 0.0)
            xyz = target + rng.uniform(-0.05, 0.05, size=3)
            rpy = rng.uniform(-np.deg2rad(3.0), np.deg2rad(3.0), size=3)
            # Draw from the same offset range as normal training, but start in
            # the final configuration instead of scheduling another event.
            _, direction = CARDINAL_DIRECTIONS[
                int(rng.integers(len(CARDINAL_DIRECTIONS)))
            ]
            distance_m = float(rng.uniform(*TRAIN_HORIZONTAL_SHIFT_MM)) / 1000.0
            self.payload_displacement = np.array(
                [
                    distance_m * direction[0],
                    distance_m * direction[1],
                    TRAIN_VERTICAL_SHIFT_MM / 1000.0,
                ]
            )
            self.post_break_pkg_pos = self.initial_pkg_pos + self.payload_displacement
            self.shift_enabled = True
            self.shift_time = 0.0
            self.actual_shift_time = 0.0
        with contextlib.redirect_stdout(io.StringIO()):
            if self.plant is None:
                self.plant = PackagePayloadAviary(
                    drone_model=DroneModel.CF2X,
                    num_drones=1,
                    initial_xyzs=xyz[None, :],
                    initial_rpys=rpy[None, :],
                    physics=Physics.PYB,
                    pyb_freq=PHYSICS_HZ,
                    ctrl_freq=self.control_hz,
                    gui=self.render_mode == "human",
                    payload_mass=mass,
                    record=False,
                    user_debug_gui=False,
                    initial_pkg_pos=self.initial_pkg_pos,
                    post_break_pkg_pos=self.post_break_pkg_pos,
                )
            self.plant.INIT_XYZS = xyz[None, :]
            self.plant.INIT_RPYS = rpy[None, :]
            self.plant.payload_mass = mass
            # A reused PyBullet plant must receive this episode's geometry too.
            self.plant.initial_pkg_pos = self.initial_pkg_pos.copy()
            self.plant.post_break_pkg_pos = self.post_break_pkg_pos.copy()
            obs, _ = self.plant.reset(seed=seed)
        if self.near_target_reset:
            # Set the drone twist first, then recreate the rigid attachment so
            # the package receives v + omega x offset and a matching pose.
            p.resetBaseVelocity(
                self.plant.DRONE_IDS[0],
                linearVelocity=self._near_target_rng.uniform(
                    -0.05, 0.05, size=3
                ).tolist(),
                angularVelocity=self._near_target_rng.uniform(
                    -0.1, 0.1, size=3
                ).tolist(),
                physicsClientId=self.plant.CLIENT,
            )
            self.plant.update_package_state(arms_broken=True)
            self.plant._updateAndStoreKinematicInformation()
            self.state = self.plant._getDroneStateVector(0).copy()
        else:
            self.state = obs[0].copy()
        if self.training:
            self.training_reset_counts[
                "near_target" if self.near_target_reset else "normal"
            ] += 1
        if self.render_mode == "human":
            p.resetDebugVisualizerCamera(
                cameraDistance=3.2,
                cameraYaw=45,
                cameraPitch=-30,
                cameraTargetPosition=[0.5, 0.2, 1.0],
                physicsClientId=self.plant.CLIENT,
            )
            draw_reference_trajectory(self.plant.CLIENT, self.trajectory)
        # Same PWM-derived bounds used by the PID controller.
        self.rpm_min = 0.2685 * 20000 + 4070.3
        self.rpm_max = min(0.2685 * 65535 + 4070.3, self.plant.MAX_RPM)
        self.hover_rpm = np.sqrt(
            self.plant.total_mass * self.plant.G / (4 * self.plant.KF)
        )
        if not self.rpm_min < self.hover_rpm < self.rpm_max:
            raise ValueError("Loaded hover thrust lies outside the shared motor limits")
        self.previous_action = np.zeros(4)
        self.steps = 0
        self.finished = False
        return self._observation(), self._info(False)

    def action_to_rpm(self, action):
        action = np.clip(np.asarray(action, dtype=float), -1, 1)
        span = np.where(
            action >= 0, self.rpm_max - self.hover_rpm, self.hover_rpm - self.rpm_min
        )
        return self.hover_rpm + action * span

    def rpm_to_action(self, rpm):
        difference = np.asarray(rpm) - self.hover_rpm
        span = np.where(
            difference >= 0,
            self.rpm_max - self.hover_rpm,
            self.hover_rpm - self.rpm_min,
        )
        return np.clip(difference / span, -1, 1).astype(np.float32)

    def _observation(self):
        t = self.steps * self.dt
        target, _ = get_trajectory_point(self.trajectory, t)
        target_vel = get_trajectory_velocity(self.trajectory, t)
        rotation = np.array(p.getMatrixFromQuaternion(self.state[3:7])).reshape(3, 3)
        # Fixed physical scaling is identical during training and evaluation.
        observation = np.concatenate(
            [
                (target - self.state[:3]) / 2.0,
                self.state[10:13] / 3.0,
                target_vel / 3.0,
                rotation.ravel(),
                rotation.T @ self.state[13:16] / 10.0,
                self.previous_action,
                [self.plant.total_mass / 0.0355],
            ]
        ).astype(np.float32)
        if self.observe_payload:
            displacement = payload_displacement_features(
                self.plant.current_pkg_pos, self.plant.initial_pkg_pos
            )
            observation = np.concatenate([observation, displacement])
        return observation

    def _info(self, failed):
        t = self.steps * self.dt
        target, _ = get_trajectory_point(self.trajectory, t)
        return dict(
            time=t,
            position_error=float(np.linalg.norm(self.state[:3] - target)),
            failed=failed,
            arms_broken=self.plant.arms_broken,
            target=target.copy(),
            state=self.state.copy(),
            total_mass=self.plant.total_mass,
            reward_version=self.reward_version,
            observe_payload=self.observe_payload,
            observation_size=self.observation_config["observation_size"],
            training_reset_mode=("near_target" if self.near_target_reset else "normal"),
        )

    def step(self, action):
        if self.finished:
            raise RuntimeError("Call reset before stepping a finished episode")
        action = np.asarray(action, dtype=float)
        if action.shape != (4,) or not np.all(np.isfinite(action)):
            raise ValueError("Action must contain four finite values")
        action = np.clip(action, -1, 1)
        t = self.steps * self.dt
        if (
            self.shift_enabled
            and not self.plant.arms_broken
            and t + 1e-9 >= self.shift_time
        ):
            self.plant.trigger_arm_break()
            self.actual_shift_time = t
        rpm = self.action_to_rpm(action)
        obs, _, _, _, _ = self.plant.step(rpm[None, :])
        self.state = obs[0].copy()
        self.steps += 1
        self.previous_action = action.copy()
        sample_time = self.steps * self.dt
        target, _ = get_trajectory_point(self.trajectory, sample_time)
        target_vel = get_trajectory_velocity(self.trajectory, sample_time)
        error = self.state[:3] - target
        velocity_error = self.state[10:13] - target_vel
        reward = compute_control_reward(
            error,
            velocity_error,
            self.state[7:9],
            action,
            self.dt,
            reward_version=self.reward_version,
        )
        ground_or_tilt = sample_time > FAILURE_GRACE_S and (
            self.state[2] < MIN_ALTITUDE_M
            or np.max(np.abs(self.state[7:9])) > MAX_ROLL_PITCH_RAD
        )
        out_of_bounds = np.linalg.norm(error) > MAX_POSITION_ERROR_M
        failed = bool(ground_or_tilt or out_of_bounds)
        if failed:
            reward -= 1.0
        terminated = failed
        truncated = self.steps >= self.max_steps
        self.finished = terminated or truncated
        return self._observation(), reward, terminated, truncated, self._info(failed)

    def render(self):
        """The human view is updated by PyBullet during step()."""
        return None

    def close(self):
        if self.plant is not None:
            self.plant.close()
            self.plant = None
        self.finished = True
