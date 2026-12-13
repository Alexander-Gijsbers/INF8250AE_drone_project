"""Algorithm checks: numerical targets, episode boundaries, learning and resume."""
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
import torch
from gymnasium import spaces
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env

from pqn import PQN, lambda_returns
from policy_features import FineError


torch.set_num_threads(1)


@pytest.mark.parametrize('mix,expected', [(0.0, [6, 12, 18]), (1.0, [6.5, 11, 18])])
def test_lambda_return_endpoints(mix, expected):
    actual = lambda_returns(np.array([[1], [2], [3]]),
                            np.array([[10], [20], [30]]),
                            np.zeros((3, 1), bool), .5, mix)
    np.testing.assert_allclose(actual[:, 0], expected)


def test_lambda_return_mixture_and_reset_boundaries():
    # First lane truly terminates; second lane times out with terminal Q=7.
    # Huge rewards in the newly reset episode must not leak into either target.
    actual = lambda_returns(np.array([[1, 1], [100, 100], [4, 4]]),
                            np.array([[0, 7], [8, 8], [9, 9]]),
                            np.array([[True, True], [False, False], [False, False]]),
                            .5, .5)
    np.testing.assert_allclose(actual[0], [1, 4.5])
    np.testing.assert_allclose(actual[-1], [8.5, 8.5])


class OneStepEnv(gym.Env):
    observation_space = spaces.Box(-10, 10, shape=(1,), dtype=np.float32)
    action_space = spaces.Box(-1, 1, shape=(1,), dtype=np.float32)

    def __init__(self, timeout=False):
        self.timeout = timeout

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(1, np.float32), {}

    def step(self, action):
        return np.array([7], np.float32), 1.0, not self.timeout, self.timeout, {}


class KeepRunning(BaseCallback):
    def _on_step(self):
        return True


@pytest.mark.parametrize('timeout,expected', [(False, 1.0), (True, 4.5)])
def test_collector_bootstraps_terminal_observation_only_on_timeout(timeout, expected):
    env = make_vec_env(lambda: OneStepEnv(timeout), n_envs=2)
    try:
        model = PQN(env=env, n_steps=2, batch_size=4, n_epochs=1,
                    gamma=.5, q_lambda=1, noise_start=0, noise_end=0, seed=3)
        # Give Q a known meaning so reset-state and terminal-state bootstraps differ.
        model.policy.q_value = lambda obs, actions: obs[:, 0]
        _, callback = model._setup_learn(4, KeepRunning())
        assert model.collect_rollouts(env, callback, model.rollout_buffer, 2)
        np.testing.assert_allclose(model.rollout_buffer.returns, expected)
    finally:
        env.close()


@pytest.mark.parametrize('size,gain', [(26, None), (29, None), (26, 10.0), (29, 10.0)])
def test_drone_layouts_and_bounded_actions(size, gain):
    class LayoutEnv(OneStepEnv):
        observation_space = spaces.Box(-np.inf, np.inf, shape=(size,), dtype=np.float32)
        action_space = spaces.Box(-1, 1, shape=(4,), dtype=np.float32)

    kwargs = {} if gain is None else dict(
        features_extractor_class=FineError, features_extractor_kwargs=dict(gain=gain))
    model = PQN(env=LayoutEnv(), policy_kwargs=kwargs, seed=0)
    obs = np.ones(size, np.float32)
    actions, _ = model.predict(obs, deterministic=True)
    np.testing.assert_array_equal(actions, np.zeros(4))
    assert model.policy.features_extractor.features_dim == size + (3 if gain else 0)
    sampled, _ = model.predict(np.stack([obs, obs]), deterministic=False)
    assert sampled.shape == (2, 4)
    assert np.isfinite(sampled).all() and np.max(np.abs(sampled)) <= 1


def assert_same_optimizer(left, right):
    first, second = left.state_dict(), right.state_dict()
    assert first['param_groups'] == second['param_groups']
    assert first['state'].keys() == second['state'].keys()
    for parameter in first['state']:
        for key, value in first['state'][parameter].items():
            other = second['state'][parameter][key]
            if torch.is_tensor(value):
                torch.testing.assert_close(value, other, rtol=0, atol=0)
            else:
                assert value == other


def test_checkpoint_restores_actions_both_optimizers_rng_and_noise_schedule(tmp_path):
    env = make_vec_env('Pendulum-v1', n_envs=2, seed=0)
    try:
        model = PQN(env=env, n_steps=8, batch_size=8, n_epochs=2, seed=3)
        model.learn(32)
        model.experiment_reward_version = 'R5'
        model.experiment_observe_payload = False
        obs = np.array([1, 0, 0], np.float32)
        expected, _ = model.predict(obs, deterministic=True)
        path = tmp_path / 'controller'
        model.save(path)
        restored = PQN.load(path, env=env)
        actual, _ = restored.predict(obs, deterministic=True)
        np.testing.assert_array_equal(actual, expected)
        assert_same_optimizer(model.policy.actor_optimizer, restored.policy.actor_optimizer)
        assert_same_optimizer(model.policy.critic_optimizer, restored.policy.critic_optimizer)
        np.testing.assert_array_equal(model.predict(obs)[0], restored.predict(obs)[0])
        assert restored.noise_decay_steps == model.noise_decay_steps
        assert restored.experiment_reward_version == 'R5'
        assert restored.experiment_observe_payload is False
        previous_steps, previous_gradients = restored.num_timesteps, restored.gradient_steps
        restored.learn(16, reset_num_timesteps=False)
        assert restored.num_timesteps == previous_steps + 16
        assert restored.gradient_steps > previous_gradients
        assert restored.noise_decay_steps == model.noise_decay_steps
    finally:
        env.close()


@pytest.mark.parametrize('kwargs', [
    {'q_lambda': -0.1}, {'q_lambda': float('nan')}, {'gamma': 0},
    {'noise_start': -1}, {'noise_end': float('nan')}, {'noise_decay_fraction': 0},
    {'n_steps': 0}, {'n_epochs': 0}, {'batch_size': 0},
    {'actor_penalty_coefficient': -1}, {'actor_change_threshold': -1},
    {'learning_rate': 0}, {'max_grad_norm': 0},
])
def test_invalid_settings_fail_before_simulation(kwargs):
    with pytest.raises(ValueError):
        PQN(env=None, _init_setup_model=False, **kwargs)


class QuadraticControlEnv(gym.Env):
    """A known optimum tests that gradients improve control, not just execute."""
    observation_space = spaces.Box(-1, 1, shape=(1,), dtype=np.float32)
    action_space = spaces.Box(-1, 1, shape=(1,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.ones(1, np.float32), {}

    def step(self, action):
        reward = -float((action[0] - 0.6) ** 2)
        return np.ones(1, np.float32), reward, True, False, {}


def test_learns_continuous_action_with_known_optimum():
    env = make_vec_env(QuadraticControlEnv, n_envs=4, seed=0)
    try:
        model = PQN(env=env, learning_rate=.001, n_steps=32, batch_size=128,
                    n_epochs=4, noise_start=.4, noise_end=.1, seed=0)
        obs = np.ones(1, np.float32)
        initial = float((model.predict(obs, deterministic=True)[0][0] - .6) ** 2)
        model.learn(8192, log_interval=None)
        final = float((model.predict(obs, deterministic=True)[0][0] - .6) ** 2)
        assert final < initial / 4, (initial, final)
        assert np.isfinite(list(model.last_train_metrics.values())).all()
        assert model.gradient_steps > 0
    finally:
        env.close()
