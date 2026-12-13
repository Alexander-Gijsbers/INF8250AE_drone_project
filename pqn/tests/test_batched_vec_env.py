"""BatchedSubprocVecEnv must reproduce DummyVecEnv exactly, including resets."""
import numpy as np
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from batched_vec_env import BatchedSubprocVecEnv
from drone_env import DronePayloadEnv


def _make(vec_env_cls, **kwargs):
    return make_vec_env(
        DronePayloadEnv, n_envs=5, seed=3,
        env_kwargs=dict(trajectory='figure8', training=True, duration=1.0, reward_version='R1'),
        vec_env_cls=vec_env_cls, vec_env_kwargs=kwargs or None)


def test_batched_matches_dummy_step_for_step():
    reference, batched = _make(DummyVecEnv), _make(BatchedSubprocVecEnv, n_workers=2)
    try:
        assert batched.n_workers == 2 and [len(g) for g in batched.groups] == [3, 2]
        np.testing.assert_array_equal(reference.reset(), batched.reset())
        rng = np.random.default_rng(0)
        episode_ends = 0
        for _ in range(300):
            # Large commands make some episodes fail; the 1 s limit truncates the rest.
            actions = np.clip(rng.normal(size=(5, 4)) * 0.6, -1, 1).astype(np.float32)
            expected, actual = reference.step(actions), batched.step(actions)
            for index in range(3):
                np.testing.assert_array_equal(expected[index], actual[index])
            for want, got in zip(expected[3], actual[3]):
                assert want['TimeLimit.truncated'] == got['TimeLimit.truncated']
                assert ('terminal_observation' in want) == ('terminal_observation' in got)
                if 'terminal_observation' in want:
                    np.testing.assert_array_equal(want['terminal_observation'],
                                                  got['terminal_observation'])
            episode_ends += int(expected[2].sum())
        assert episode_ends >= 5
        assert (reference.get_attr('training_reset_counts')
                == batched.get_attr('training_reset_counts'))
        assert batched.get_attr('steps', [4, 0]) == reference.get_attr('steps', [4, 0])
        assert batched.env_is_wrapped(Monitor) == [True] * 5
        batched.set_attr('previous_action', np.ones(4), indices=[1])
        assert np.all(batched.get_attr('previous_action', [1])[0] == 1)
    finally:
        reference.close()
        batched.close()
