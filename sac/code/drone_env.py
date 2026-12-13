"""Gymnasium interface for direct four-motor payload control."""
import contextlib
import io
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pybullet as p
from gymnasium import spaces

sys.path.append(str(Path(__file__).resolve().parents[2] / 'common'))
from PID_delta_CoG import (
    PackagePayloadAviary, DroneModel, Physics, BREAK_TIMES,
    get_trajectory_point, get_trajectory_velocity, draw_reference_trajectory,
)


class DronePayloadEnv(gym.Env):
    """PPO and PID share the same plant, references, limits, and stop rules.

    Observations (26 floats) contain world position error, world velocity,
    reference velocity, body rotation matrix, body angular velocity,
    previous normalized motor command, and measured mass relative to 35.5 g.
    The attachment position and failure flag are hidden from the policy.
    Actions command four RPMs, mapped continuously around known hover trim.
    """
    metadata = {"render_modes": ["human"], "render_fps": 120}

    def __init__(self, trajectory="figure8", training=False, shift=True,
                 payload_mass=0.0065, duration=14.0, render_mode=None):
        super().__init__()
        if trajectory not in ("hover", "line", "figure8"):
            raise ValueError("trajectory must be hover, line, or figure8")
        if duration <= 0 or not np.isfinite(duration):
            raise ValueError("duration must be finite and positive")
        if payload_mass < 0 or not np.isfinite(payload_mass):
            raise ValueError("payload_mass must be finite and nonnegative")
        if render_mode not in (None, "human"):
            raise ValueError("render_mode must be None or human")
        self.trajectory = trajectory
        self.training = training
        self.shift = shift
        self.payload_mass = payload_mass
        self.duration = duration
        self.render_mode = render_mode
        self.control_hz = 120
        self.dt = 1.0 / self.control_hz
        self.max_steps = int(np.ceil(duration * self.control_hz))
        self.action_space = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(26,), dtype=np.float32)
        self.plant = None
        self.previous_action = np.zeros(4)
        self.steps = 0
        self.finished = True

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mass = self.payload_mass
        xyz = np.array([0.0, 0.0, 0.05])
        rpy = np.zeros(3)
        if self.training:
            mass = self.np_random.uniform(0.004, 0.008)
            # Hover curriculum begins airborne; tracking includes real takeoffs.
            if self.trajectory == "hover":
                xyz = self.np_random.uniform([-.05, -.05, .8], [.05, .05, 1.2])
                rpy = self.np_random.uniform(-.01, .01, size=3)
        self.shift_enabled = self.shift
        self.shift_time = BREAK_TIMES[self.trajectory]
        if self.training and self.shift:
            self.shift_enabled = bool(self.np_random.random() < .75)
            self.shift_time += self.np_random.uniform(-.3, .3)
        with contextlib.redirect_stdout(io.StringIO()):
            if self.plant is None:
                self.plant = PackagePayloadAviary(
                    drone_model=DroneModel.CF2X, num_drones=1,
                    initial_xyzs=xyz[None, :], initial_rpys=rpy[None, :],
                    physics=Physics.PYB, pyb_freq=240, ctrl_freq=self.control_hz,
                    gui=self.render_mode == "human", payload_mass=mass,
                    record=False, user_debug_gui=False,
                )
            self.plant.INIT_XYZS = xyz[None, :]
            self.plant.INIT_RPYS = rpy[None, :]
            self.plant.payload_mass = mass
            obs, _ = self.plant.reset(seed=seed)
        self.state = obs[0].copy()
        if self.render_mode == "human":
            p.resetDebugVisualizerCamera(
                cameraDistance=3.2, cameraYaw=45, cameraPitch=-30,
                cameraTargetPosition=[.5, .2, 1.0], physicsClientId=self.plant.CLIENT)
            draw_reference_trajectory(self.plant.CLIENT, self.trajectory)
        # Same PWM-derived bounds used by the PID controller.
        self.rpm_min = 0.2685 * 20000 + 4070.3
        self.rpm_max = min(0.2685 * 65535 + 4070.3, self.plant.MAX_RPM)
        self.hover_rpm = np.sqrt(self.plant.total_mass * self.plant.G / (4 * self.plant.KF))
        if not self.rpm_min < self.hover_rpm < self.rpm_max:
            raise ValueError("Loaded hover thrust lies outside the shared motor limits")
        self.previous_action = np.zeros(4)
        self.steps = 0
        self.finished = False
        return self._observation(), self._info(False)

    def action_to_rpm(self, action):
        action = np.clip(np.asarray(action, dtype=float), -1, 1)
        span = np.where(action >= 0, self.rpm_max - self.hover_rpm,
                        self.hover_rpm - self.rpm_min)
        return self.hover_rpm + action * span

    def rpm_to_action(self, rpm):
        difference = np.asarray(rpm) - self.hover_rpm
        span = np.where(difference >= 0, self.rpm_max - self.hover_rpm,
                        self.hover_rpm - self.rpm_min)
        return np.clip(difference / span, -1, 1).astype(np.float32)

    def _observation(self):
        t = self.steps * self.dt
        target, _ = get_trajectory_point(self.trajectory, t)
        target_vel = get_trajectory_velocity(self.trajectory, t)
        rotation = np.array(p.getMatrixFromQuaternion(self.state[3:7])).reshape(3, 3)
        # Fixed physical scaling is identical during training and evaluation.
        return np.concatenate([
            (target - self.state[:3]) / 2.0,
            self.state[10:13] / 3.0,
            target_vel / 3.0,
            rotation.ravel(),
            rotation.T @ self.state[13:16] / 10.0,
            self.previous_action,
            [self.plant.total_mass / .0355],
        ]).astype(np.float32)

    def _info(self, failed):
        t = self.steps * self.dt
        target, _ = get_trajectory_point(self.trajectory, t)
        return dict(time=t, position_error=float(np.linalg.norm(self.state[:3] - target)),
                    failed=failed, arms_broken=self.plant.arms_broken,
                    target=target.copy(), state=self.state.copy(),
                    total_mass=self.plant.total_mass)

    def step(self, action):
        if self.finished:
            raise RuntimeError("Call reset before stepping a finished episode")
        action = np.asarray(action, dtype=float)
        if action.shape != (4,) or not np.all(np.isfinite(action)):
            raise ValueError("Action must contain four finite values")
        action = np.clip(action, -1, 1)
        t = self.steps * self.dt
        if self.shift_enabled and not self.plant.arms_broken and t >= self.shift_time:
            self.plant.trigger_arm_break()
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
        # Bounded tracking rewards make continued recovery preferable to
        # ending a difficult episode to avoid accumulating large costs.
        position_score = np.exp(-2.0 * np.dot(error, error))
        velocity_score = np.exp(-.5 * np.dot(velocity_error, velocity_error))
        attitude_score = np.exp(-2.0 * np.dot(self.state[7:9], self.state[7:9]))
        reward = float(self.dt * (
            position_score + .25 * velocity_score + .1 * attitude_score
            - .01 * np.mean(action**2)
        ))
        ground_or_tilt = (sample_time > .5 and
                          (self.state[2] < .03 or np.max(np.abs(self.state[7:9])) > 1.05))
        out_of_bounds = np.linalg.norm(error) > 5.0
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
