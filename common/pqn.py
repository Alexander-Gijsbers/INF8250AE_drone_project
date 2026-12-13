"""Continuous-action PQN for the project's existing SB3 training interfaces.

Adapted from Matteo Gallici's Apache-2.0 purejaxql continuous-control reference:
https://github.com/mttga/purejaxql/blob/main/purejaxql/simplified/pqn_mujoco_playground_simple.py
Copyright 2024 Matteo Gallici. See licenses/purejaxql-LICENSE.txt.

Changes: PyTorch/SB3 integration, one critic, finite-Box actions, correct
Gymnasium timeout bootstrapping, and the project's optional FineError features.
OnPolicyAlgorithm supplies callbacks, logging and checkpoint plumbing only;
the collector and Q(lambda)/deterministic-actor updates below implement PQN.
Recent rollouts are discarded after each update; there is no replay or target
network. These CPU/PyBullet defaults are a pilot, not published benchmark settings.
"""

import math
from copy import deepcopy
from typing import NamedTuple

import numpy as np
import torch
from gymnasium import spaces
from torch import nn
from torch.nn import functional as F

from stable_baselines3.common.on_policy_algorithm import OnPolicyAlgorithm
from stable_baselines3.common.policies import BasePolicy
from stable_baselines3.common.torch_layers import FlattenExtractor
from stable_baselines3.common.utils import obs_as_tensor


def lambda_returns(rewards, next_values, dones, gamma, q_lambda):
    """Frozen Q(lambda) targets, with recursion cut at every episode boundary.

    Arrays have shape (steps, environments). next_values is zero at true
    termination, Q(terminal_observation, action) at a time limit, and the next
    sampled behavior-action Q elsewhere. A timeout bootstraps its own final
    observation, never the observation of the automatically reset episode.
    """
    rewards = np.asarray(rewards, dtype=np.float32)
    next_values = np.asarray(next_values, dtype=np.float32)
    dones = np.asarray(dones, dtype=bool)
    if (
        rewards.ndim != 2
        or not len(rewards)
        or next_values.shape != rewards.shape
        or dones.shape != rewards.shape
    ):
        raise ValueError("Q(lambda) arrays must share a nonempty (steps, envs) shape")
    if not (0 < gamma <= 1 and 0 <= q_lambda <= 1):
        raise ValueError("gamma must be in (0, 1] and q_lambda in [0, 1]")
    targets = np.empty_like(rewards)
    future_return = next_values[-1].copy()
    for step in reversed(range(len(rewards))):
        continuation = np.where(dones[step], next_values[step], future_return)
        targets[step] = rewards[step] + gamma * (
            (1 - q_lambda) * next_values[step] + q_lambda * continuation
        )
        future_return = targets[step]
    if not np.isfinite(targets).all():
        raise FloatingPointError("Nonfinite PQN return targets")
    return targets


class PQNSamples(NamedTuple):
    observations: torch.Tensor
    actions: torch.Tensor
    original_actions: torch.Tensor
    targets: torch.Tensor


class PQNRolloutBuffer:
    """One recent vectorized rollout, retained only for its learning updates."""

    def __init__(
        self,
        buffer_size,
        observation_space,
        action_space,
        device,
        gamma,
        gae_lambda,
        n_envs,
    ):
        self.buffer_size = buffer_size
        self.n_envs = n_envs
        self.observation_shape = observation_space.shape
        self.action_shape = action_space.shape
        self.device = device
        self.gamma = gamma
        self.q_lambda = gae_lambda  # SB3's constructor name; this is not GAE.
        self.reset()

    def reset(self):
        shape = (self.buffer_size, self.n_envs)
        self.observations = np.zeros(shape + self.observation_shape, np.float32)
        self.actions = np.zeros(shape + self.action_shape, np.float32)
        self.original_actions = np.zeros_like(self.actions)
        self.rewards = np.zeros(shape, np.float32)
        self.values = np.zeros(shape, np.float32)
        self.dones = np.zeros(shape, bool)
        self.timeout_values = np.zeros(shape, np.float32)
        self.returns = np.zeros(shape, np.float32)
        self.pos = 0
        self.full = False

    def add(
        self,
        observations,
        actions,
        original_actions,
        rewards,
        values,
        dones,
        timeout_values,
    ):
        for name, value in (
            ("observations", observations),
            ("actions", actions),
            ("original_actions", original_actions),
            ("rewards", rewards),
            ("values", values),
            ("dones", dones),
            ("timeout_values", timeout_values),
        ):
            getattr(self, name)[self.pos] = value
        self.pos += 1
        self.full = self.pos == self.buffer_size

    def compute_returns(self, final_values):
        next_values = np.concatenate((self.values[1:], final_values[None]), axis=0)
        next_values = np.where(self.dones, self.timeout_values, next_values)
        self.returns = lambda_returns(
            self.rewards, next_values, self.dones, self.gamma, self.q_lambda
        )

    def batches(self, batch_size, rng):
        if not self.full:
            raise RuntimeError("PQN requires a complete rollout before learning")
        count = self.buffer_size * self.n_envs
        arrays = [
            self.observations.reshape((count,) + self.observation_shape),
            self.actions.reshape((count,) + self.action_shape),
            self.original_actions.reshape((count,) + self.action_shape),
            self.returns.reshape(count),
        ]
        indices = rng.permutation(count)
        for first in range(0, count, batch_size):
            selected = indices[first : first + batch_size]
            yield PQNSamples(
                *(torch.as_tensor(a[selected], device=self.device) for a in arrays)
            )


def normalized_mlp(input_size, hidden_sizes, output_size, output_gain=1.0):
    layers = []
    for size in hidden_sizes:
        linear = nn.Linear(input_size, size)
        nn.init.orthogonal_(linear.weight)
        nn.init.zeros_(linear.bias)
        layers.extend([linear, nn.LayerNorm(size, eps=1e-6), nn.ReLU()])
        input_size = size
    final = nn.Linear(input_size, output_size)
    if output_gain == 0:
        nn.init.zeros_(final.weight)
    else:
        nn.init.orthogonal_(final.weight, gain=output_gain)
    nn.init.zeros_(final.bias)
    return nn.Sequential(*layers, final)


class PQNPolicy(BasePolicy):
    """One deterministic actor and one action-conditioned Q network."""

    def __init__(
        self,
        observation_space,
        action_space,
        lr_schedule,
        use_sde=False,
        net_arch=None,
        features_extractor_class=FlattenExtractor,
        features_extractor_kwargs=None,
        zero_init_actor=True,
    ):
        if use_sde:
            raise ValueError("PQN uses additive exploration noise, not gSDE")
        super().__init__(
            observation_space,
            action_space,
            features_extractor_class=features_extractor_class,
            features_extractor_kwargs=features_extractor_kwargs,
            squash_output=False,
        )
        self.features_extractor = self.make_features_extractor()
        if any(p.requires_grad for p in self.features_extractor.parameters()):
            raise ValueError("PQN supports parameter-free flat/FineError features")
        hidden = list([64, 64] if net_arch is None else net_arch)
        if not hidden or any(type(size) is not int or size <= 0 for size in hidden):
            raise ValueError("PQN net_arch must be a nonempty list of positive widths")
        features = self.features_extractor.features_dim
        actions = action_space.shape[0]
        self.actor = normalized_mlp(
            features, hidden, actions, output_gain=0.0 if zero_init_actor else 1.0
        )
        self.critic = normalized_mlp(features + actions, hidden, 1)
        self.register_buffer(
            "action_scale",
            torch.as_tensor(
                (action_space.high - action_space.low) / 2, dtype=torch.float32
            ),
        )
        self.register_buffer(
            "action_bias",
            torch.as_tensor(
                (action_space.high + action_space.low) / 2, dtype=torch.float32
            ),
        )
        self.actor_optimizer = torch.optim.RAdam(
            self.actor.parameters(), lr=lr_schedule(1)
        )
        self.critic_optimizer = torch.optim.RAdam(
            self.critic.parameters(), lr=lr_schedule(1)
        )

    def actor_action(self, observations):
        features = self.extract_features(observations, self.features_extractor)
        return torch.tanh(self.actor(features)) * self.action_scale + self.action_bias

    def q_value(self, observations, actions):
        features = self.extract_features(observations, self.features_extractor)
        return self.critic(torch.cat((features, actions), dim=-1)).squeeze(-1)

    def _predict(self, observation, deterministic=True):
        return self.actor_action(observation)


class PQN(OnPolicyAlgorithm):
    """Actor-critic PQN with the existing SB3 model/callback/checkpoint interface."""

    policy_aliases = {"MlpPolicy": PQNPolicy}

    def __init__(
        self,
        policy="MlpPolicy",
        env=None,
        learning_rate=0.0003,
        n_steps=64,
        batch_size=256,
        n_epochs=4,
        gamma=0.995,
        q_lambda=0.95,
        noise_start=0.05,
        noise_end=0.01,
        noise_decay_fraction=0.5,
        actor_penalty_coefficient=1.0,
        actor_change_threshold=0.05,
        max_grad_norm=0.5,
        common_noise_scale=0.0,
        noise_hold_steps=1,
        actor_delay_steps=0,
        actor_anchor_coefficient=0.0,
        policy_kwargs=None,
        tensorboard_log=None,
        verbose=0,
        seed=None,
        device="cpu",
        _init_setup_model=True,
    ):
        # Critic-only updates until num_timesteps reaches actor_delay_steps (0 = off).
        # Used after a warm start, so the actor does not follow an untrained critic.
        self.actor_delay_steps = actor_delay_steps
        # Penalty coefficient * mean squared normalized distance between the actor's
        # action and that of a frozen copy of the actor taken at the first update of
        # this process (the warm start when resuming one). 0 = off.
        self.actor_anchor_coefficient = actor_anchor_coefficient
        self._anchor_actor = None
        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.q_lambda = q_lambda
        self.noise_start = noise_start
        self.noise_end = noise_end
        self.noise_decay_fraction = noise_decay_fraction
        # Optional shared exploration: one value added to every action dimension
        # (equal change on all four motors, so collective thrust without torque),
        # with std common_noise_scale * noise_std, redrawn every noise_hold_steps
        # steps and at every episode start. 0 keeps the original behavior.
        self.common_noise_scale = common_noise_scale
        self.noise_hold_steps = noise_hold_steps
        self._common_noise = None
        self._common_noise_age = None
        self.actor_penalty_coefficient = actor_penalty_coefficient
        self.actor_change_threshold = actor_change_threshold
        self.noise_decay_steps = None
        self.gradient_steps = 0
        self.last_train_metrics = {}
        self._rng = np.random.default_rng(seed)
        self._validate_settings(learning_rate, n_steps, max_grad_norm, gamma)
        super().__init__(
            policy,
            env,
            learning_rate=learning_rate,
            n_steps=n_steps,
            gamma=gamma,
            gae_lambda=q_lambda,
            ent_coef=0.0,
            vf_coef=0.0,
            max_grad_norm=max_grad_norm,
            use_sde=False,
            sde_sample_freq=-1,
            rollout_buffer_class=PQNRolloutBuffer,
            policy_kwargs=policy_kwargs,
            tensorboard_log=tensorboard_log,
            verbose=verbose,
            seed=seed,
            device=device,
            _init_setup_model=_init_setup_model,
            supported_action_spaces=(spaces.Box,),
        )

    def _validate_settings(self, learning_rate, n_steps, max_grad_norm, gamma):
        for name, value in [
            ("n_steps", n_steps),
            ("batch_size", self.batch_size),
            ("n_epochs", self.n_epochs),
            ("noise_hold_steps", self.noise_hold_steps),
        ]:
            if type(value) is not int or value <= 0:
                raise ValueError(f"PQN {name} must be a positive integer")
        if type(self.actor_delay_steps) is not int or self.actor_delay_steps < 0:
            raise ValueError("PQN actor_delay_steps must be a nonnegative integer")
        for name, value in [
            ("noise_start", self.noise_start),
            ("noise_end", self.noise_end),
            ("common_noise_scale", self.common_noise_scale),
            ("actor_anchor_coefficient", self.actor_anchor_coefficient),
            ("actor_penalty_coefficient", self.actor_penalty_coefficient),
            ("actor_change_threshold", self.actor_change_threshold),
        ]:
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"PQN {name} must be finite and nonnegative")
        if (
            not math.isfinite(self.noise_decay_fraction)
            or not 0 < self.noise_decay_fraction <= 1
        ):
            raise ValueError("PQN noise_decay_fraction must be in (0, 1]")
        if not math.isfinite(self.q_lambda) or not 0 <= self.q_lambda <= 1:
            raise ValueError("PQN q_lambda must be in [0, 1]")
        if not math.isfinite(gamma) or not 0 < gamma <= 1:
            raise ValueError("PQN gamma must be in (0, 1]")
        if not math.isfinite(max_grad_norm) or max_grad_norm <= 0:
            raise ValueError("PQN max_grad_norm must be finite and positive")
        if not callable(learning_rate) and (
            not math.isfinite(learning_rate) or learning_rate <= 0
        ):
            raise ValueError("PQN learning_rate must be finite and positive")

    def _setup_model(self):
        # SB3 initializes generators during load. Restore the saved local RNG
        # afterward; an explicit set_random_seed starts a new continuation seed.
        saved_rng = self._rng
        if not issubclass(self.policy_class, PQNPolicy):
            raise ValueError(
                "PQN requires a PQN checkpoint; PPO/SAC weights cannot be resumed as PQN"
            )
        if (
            not isinstance(self.observation_space, spaces.Box)
            or len(self.observation_space.shape) != 1
        ):
            raise ValueError("PQN requires a flat Box observation space")
        if (
            not isinstance(self.action_space, spaces.Box)
            or len(self.action_space.shape) != 1
            or not np.isfinite(self.action_space.low).all()
            or not np.isfinite(self.action_space.high).all()
            or np.any(self.action_space.high <= self.action_space.low)
        ):
            raise ValueError("PQN requires finite, nonempty continuous action bounds")
        super()._setup_model()
        self._rng = saved_rng

    def set_random_seed(self, seed=None):
        super().set_random_seed(seed)
        self._rng = np.random.default_rng(seed)

    def set_action_seed(self, seed):
        """Seed exploration diagnostics independently of environment resets."""
        self._rng = np.random.default_rng(seed)

    @property
    def noise_std(self):
        fraction = min(1.0, self.num_timesteps / max(1, self.noise_decay_steps or 1))
        return self.noise_start + fraction * (self.noise_end - self.noise_start)

    def _add_noise(self, actions, std, common=None):
        scale = (self.action_space.high - self.action_space.low) / 2
        noise = self._rng.normal(size=actions.shape) * std * scale
        if common is not None:
            noise = noise + common[:, None] * scale
        return np.clip(
            actions + noise, self.action_space.low, self.action_space.high
        ).astype(np.float32)

    def _update_common_noise(self, n_envs, std, episode_starts):
        """Redraw each environment's shared noise when its hold expires or an episode starts."""
        if self.common_noise_scale == 0:
            return None
        if self._common_noise is None or len(self._common_noise) != n_envs:
            self._common_noise = np.zeros(n_envs)
            self._common_noise_age = np.full(n_envs, self.noise_hold_steps)
        redraw = (self._common_noise_age >= self.noise_hold_steps) | np.asarray(
            episode_starts, bool
        )
        count = int(np.count_nonzero(redraw))
        if count:
            self._common_noise[redraw] = (
                self._rng.normal(size=count) * self.common_noise_scale * std
            )
            self._common_noise_age[redraw] = 0
        self._common_noise_age += 1
        return self._common_noise

    def predict(self, observation, state=None, episode_start=None, deterministic=False):
        actions, state = self.policy.predict(
            observation, state, episode_start, deterministic=True
        )
        if not deterministic:
            actions = self._add_noise(actions, self.noise_std)
        return actions, state

    def collect_rollouts(self, env, callback, rollout_buffer, n_rollout_steps):
        assert self._last_obs is not None
        self.policy.set_training_mode(False)
        rollout_buffer.reset()
        callback.on_rollout_start()
        # As in the reference, exploration is held constant within a rollout.
        noise_std = self.noise_std
        for _ in range(n_rollout_steps):
            if not np.isfinite(self._last_obs).all():
                raise FloatingPointError("Nonfinite PQN observations")
            common = self._update_common_noise(
                env.num_envs, noise_std, self._last_episode_starts
            )
            with torch.no_grad():
                observation_tensor = obs_as_tensor(self._last_obs, self.device)
                original_actions = (
                    self.policy.actor_action(observation_tensor).cpu().numpy()
                )
                actions = self._add_noise(original_actions, noise_std, common)
                values = (
                    self.policy.q_value(
                        observation_tensor, torch.as_tensor(actions, device=self.device)
                    )
                    .cpu()
                    .numpy()
                )
            if not np.isfinite(actions).all() or not np.isfinite(values).all():
                raise FloatingPointError("Nonfinite PQN actions or Q values")
            new_obs, rewards, dones, infos = env.step(actions)
            self.num_timesteps += env.num_envs
            self._update_info_buffer(infos, dones)
            timeout_values = np.zeros(env.num_envs, np.float32)
            for index, done in enumerate(dones):
                if done and infos[index].get("TimeLimit.truncated", False):
                    terminal = infos[index].get("terminal_observation")
                    if terminal is None:
                        raise ValueError("PQN timeouts require terminal_observation")
                    terminal_tensor = self.policy.obs_to_tensor(terminal)[0]
                    with torch.no_grad():
                        terminal_action = self._add_noise(
                            self.policy.actor_action(terminal_tensor).cpu().numpy(),
                            noise_std,
                            None if common is None else common[index : index + 1],
                        )
                        timeout_values[index] = self.policy.q_value(
                            terminal_tensor,
                            torch.as_tensor(terminal_action, device=self.device),
                        ).item()
            rollout_buffer.add(
                self._last_obs,
                actions,
                original_actions,
                rewards,
                values,
                dones,
                timeout_values,
            )
            self._last_obs = new_obs
            self._last_episode_starts = dones
            callback.update_locals(locals())
            if not callback.on_step():
                return False
        with torch.no_grad():
            final_obs = obs_as_tensor(self._last_obs, self.device)
            final_actions = self._add_noise(
                self.policy.actor_action(final_obs).cpu().numpy(),
                noise_std,
                None if self.common_noise_scale == 0 else self._common_noise,
            )
            final_values = (
                self.policy.q_value(
                    final_obs, torch.as_tensor(final_actions, device=self.device)
                )
                .cpu()
                .numpy()
            )
        rollout_buffer.compute_returns(final_values)
        callback.update_locals(locals())
        callback.on_rollout_end()
        return True

    def train(self):
        self.policy.set_training_mode(True)
        optimizers = [self.policy.actor_optimizer, self.policy.critic_optimizer]
        self._update_learning_rate(optimizers)
        critic_losses, actor_losses, q_values, anchor_distances = [], [], [], []
        if self.actor_anchor_coefficient > 0 and self._anchor_actor is None:
            self._anchor_actor = deepcopy(self.policy.actor).requires_grad_(False)
        for _ in range(self.n_epochs):
            for batch in self.rollout_buffer.batches(self.batch_size, self._rng):
                predicted = self.policy.q_value(batch.observations, batch.actions)
                critic_loss = F.smooth_l1_loss(predicted, batch.targets)
                if not torch.isfinite(critic_loss):
                    raise FloatingPointError("Nonfinite PQN critic loss")
                self.policy.critic_optimizer.zero_grad(set_to_none=True)
                critic_loss.backward()
                nn.utils.clip_grad_norm_(
                    self.policy.critic.parameters(),
                    self.max_grad_norm,
                    error_if_nonfinite=True,
                )
                self.policy.critic_optimizer.step()
                self.gradient_steps += 1
                critic_losses.append(critic_loss.item())
                q_values.append(predicted.detach().mean().item())
                if self.num_timesteps < self.actor_delay_steps:
                    continue
                # Actor gradients pass through Q's action input, while its
                # parameters remain fixed during this optimizer step.
                self.policy.critic.requires_grad_(False)
                try:
                    actions = self.policy.actor_action(batch.observations)
                    actor_q = self.policy.q_value(batch.observations, actions)
                    change = (
                        actions - batch.original_actions
                    ) / self.policy.action_scale
                    penalty = F.smooth_l1_loss(
                        change, torch.zeros_like(change), reduction="none"
                    ).mean(dim=-1)
                    penalty = torch.where(
                        change.abs().mean(dim=-1) > self.actor_change_threshold,
                        penalty,
                        torch.zeros_like(penalty),
                    )
                    actor_loss = (
                        -actor_q + self.actor_penalty_coefficient * penalty
                    ).mean()
                    if self._anchor_actor is not None:
                        with torch.no_grad():
                            features = self.policy.extract_features(
                                batch.observations, self.policy.features_extractor
                            )
                            anchor = (
                                torch.tanh(self._anchor_actor(features))
                                * self.policy.action_scale
                                + self.policy.action_bias
                            )
                        distance = (
                            ((actions - anchor) / self.policy.action_scale) ** 2
                        ).mean(dim=-1)
                        actor_loss = (
                            actor_loss + self.actor_anchor_coefficient * distance.mean()
                        )
                        anchor_distances.append(distance.mean().item())
                    if not torch.isfinite(actor_loss):
                        raise FloatingPointError("Nonfinite PQN actor loss")
                    self.policy.actor_optimizer.zero_grad(set_to_none=True)
                    actor_loss.backward()
                    nn.utils.clip_grad_norm_(
                        self.policy.actor.parameters(),
                        self.max_grad_norm,
                        error_if_nonfinite=True,
                    )
                    self.policy.actor_optimizer.step()
                finally:
                    self.policy.critic.requires_grad_(True)
                actor_losses.append(actor_loss.item())
        self._n_updates += 1
        self.last_train_metrics = dict(
            critic_loss=float(np.mean(critic_losses)),
            actor_loss=float(np.mean(actor_losses)) if actor_losses else float("nan"),
            q_mean=float(np.mean(q_values)),
            noise_std=float(self.noise_std),
            gradient_steps=self.gradient_steps,
        )
        if anchor_distances:
            self.last_train_metrics["anchor_distance"] = float(
                np.mean(anchor_distances)
            )
        for name, value in self.last_train_metrics.items():
            self.logger.record("train/" + name, value)
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")

    def learn(
        self,
        total_timesteps,
        callback=None,
        log_interval=1,
        tb_log_name="PQN",
        reset_num_timesteps=True,
        progress_bar=False,
    ):
        if self.noise_decay_steps is None or reset_num_timesteps:
            self.noise_decay_steps = max(
                1, math.ceil(total_timesteps * self.noise_decay_fraction)
            )
        return super().learn(
            total_timesteps,
            callback=callback,
            log_interval=log_interval,
            tb_log_name=tb_log_name,
            reset_num_timesteps=reset_num_timesteps,
            progress_bar=progress_bar,
        )

    def _excluded_save_params(self):
        # The anchor is rebuilt from the actor at the first update after loading.
        return super()._excluded_save_params() + ["_anchor_actor"]

    def _get_torch_save_params(self):
        return ["policy", "policy.actor_optimizer", "policy.critic_optimizer"], []
