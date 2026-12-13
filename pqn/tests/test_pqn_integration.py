"""Small real-simulator checks for the shared PQN training/evaluation workflow."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.env_util import make_vec_env

from drone_env import DronePayloadEnv
from evaluate import evaluate, evaluate_suite
from experiment_protocol import TRAINING_SCENARIOS_VERSION
from pqn import PQN
from train import (PQN_SETTINGS, PPO_SETTINGS, SAC_SETTINGS, create_or_load_model,
                   fine_error_configuration, get_algorithm_settings, train)


torch.set_num_threads(1)


def training_args(output, **overrides):
    defaults = dict(algorithm='pqn', trajectory='hover', steps=64, envs=2,
                    duration=20., shift=False, near_target_probability=0.,
                    resume=None, replay_buffer=None, seed=0, learning_rate=None,
                    ppo_epochs=None, ppo_gamma=None, ppo_gae_lambda=None,
                    reward_version='R5', observe_payload=False,
                    expand_payload_inputs=False, fine_error=10.,
                    expand_fine_error_inputs=False, validation_suite='centered',
                    output=str(output), pqn_steps_per_env=16, pqn_batch_size=32,
                    pqn_epochs=1)
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


@pytest.mark.parametrize('algorithm,expected', [('ppo', PPO_SETTINGS), ('sac', SAC_SETTINGS)])
def test_existing_algorithm_defaults_are_preserved(algorithm, expected):
    args = training_args('unused', algorithm=algorithm, fine_error=None,
                         pqn_steps_per_env=None, pqn_batch_size=None, pqn_epochs=None)
    assert get_algorithm_settings(args) == expected


def test_pqn_options_are_not_silently_applied_to_ppo():
    with pytest.raises(ValueError, match='only to PQN'):
        get_algorithm_settings(training_args('unused', algorithm='ppo'))


@pytest.mark.parametrize('observe_payload', [False, True])
def test_real_drone_training_loading_and_single_flight_evaluation(tmp_path, observe_payload):
    output = tmp_path / 'training'
    train(training_args(output, observe_payload=observe_payload))
    summary = json.loads((output / 'training_summary.json').read_text())
    assert summary['actual_additional_training_steps'] == 64
    assert summary['pqn_training_metrics']['gradient_steps'] == 2
    assert np.isfinite(list(summary['pqn_training_metrics'].values())).all()
    model = PQN.load(output / 'final_model')
    assert model.observation_space.shape == ((29,) if observe_payload else (26,))
    assert fine_error_configuration(model)['fine_error_gain'] == 10.
    assert (output / 'best/best_model.zip').is_file()
    validation = json.loads((output / 'best/validation.json').read_text())
    assert validation['phase'] in ('initial', 'final')
    flights = evaluate(output / 'final_model.zip', tmp_path / 'evaluation',
                       trajectory='hover', duration=.2, shift=False, algorithm='pqn')
    assert {flight['controller'] for flight in flights} == {'pqn', 'pid'}
    assert all(np.isfinite(flight['total_rmse']) for flight in flights)


def test_resume_preserves_features_noise_horizon_and_optimizer_history(tmp_path):
    env = make_vec_env(DronePayloadEnv, n_envs=2, seed=0,
                       env_kwargs=dict(trajectory='hover', shift=False, training=True,
                                       training_scenarios=TRAINING_SCENARIOS_VERSION,
                                       reward_version='R5'))
    try:
        args = training_args(tmp_path)
        model = create_or_load_model(args, env, tmp_path, get_algorithm_settings(args))
        model.learn(32)
        model.save(tmp_path / 'first')
        previous_decay, previous_gradients = model.noise_decay_steps, model.gradient_steps
        args.resume = str(tmp_path / 'first.zip')
        args.fine_error = None  # Infer and retain the saved feature extractor.
        args.learning_rate = .0001
        restored = create_or_load_model(args, env, tmp_path, get_algorithm_settings(args))
        restored.learn(32, reset_num_timesteps=False)
        assert restored.num_timesteps == 64
        assert restored.gradient_steps > previous_gradients
        assert restored.noise_decay_steps == previous_decay
        assert fine_error_configuration(restored)['fine_error_gain'] == 10.
        assert restored.policy.actor_optimizer.param_groups[0]['lr'] == .0001
    finally:
        env.close()


@pytest.mark.parametrize('algorithm', ['ppo', 'sac'])
def test_pqn_rejects_other_algorithm_checkpoints(tmp_path, algorithm):
    constructor = PPO if algorithm == 'ppo' else SAC
    options = dict(n_steps=2, batch_size=2) if algorithm == 'ppo' else {}
    model = constructor('MlpPolicy', 'Pendulum-v1', **options)
    try:
        model.save(tmp_path / 'other')
        with pytest.raises(ValueError, match='PQN checkpoint'):
            PQN.load(tmp_path / 'other')
    finally:
        model.get_env().close()


@pytest.mark.parametrize('suite_name', ['hover_52_cases.json', 'figure8_transfer_cases.json'])
def test_pqn_suite_loading_and_resume_include_algorithm_source(tmp_path, suite_name):
    env = DronePayloadEnv(trajectory='hover', shift=False)
    try:
        model = PQN(env=env, n_steps=2, batch_size=2, n_epochs=1, seed=0)
        model.experiment_reward_version = 'R5'
        model.experiment_observe_payload = False
        model.save(tmp_path / 'model')
    finally:
        env.close()
    template = json.loads((Path(__file__).resolve().parents[2]
                           / 'common' / 'benchmarks' / suite_name).read_text())
    suite = dict(template)
    suite['cases'] = [next(case for case in template['cases'] if not case['shift'])]
    # This is a tiny plumbing suite, not the frozen 52-case reporting suite.
    for key in ('selected_model_count', 'ppo_evaluation_flights', 'unique_pid_flights'):
        suite.pop(key, None)
    suite['pqn_evaluation_flights'] = 1
    suite_path = tmp_path / 'cases.json'
    suite_path.write_text(json.dumps(suite))
    row = dict(algorithm='pqn', variant='state_only', seed=0,
               selected_model_path='model.zip', selected_global_step=0,
               selected_additional_steps=0, saved_constructor_seed=0)
    manifest = tmp_path / 'models.csv'
    with manifest.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    assert evaluate_suite(manifest, suite_path, check_only=True) == []
    output = tmp_path / 'suite_results'
    first = evaluate_suite(manifest, suite_path, output=output)
    assert len(first) == 2
    record = json.loads((output / 'suite_run.json').read_text())
    assert 'pqn.py' in record['source_sha256']
    assert record['status'] == 'completed'
    second = evaluate_suite(manifest, suite_path, output=output, resume=True)
    assert second == first


def test_already_shifted_airborne_training_is_finite():
    env = make_vec_env(DronePayloadEnv, n_envs=2, seed=1,
                       env_kwargs=dict(trajectory='hover', training=True, shift=True,
                                       observe_payload=True, near_target_probability=1.,
                                       training_scenarios=TRAINING_SCENARIOS_VERSION,
                                       reward_version='R5', duration=20.))
    try:
        args = training_args('unused', observe_payload=True)
        model = create_or_load_model(args, env, Path('unused'), get_algorithm_settings(args))
        model.tensorboard_log = None
        model.learn(64)
        assert np.isfinite(list(model.last_train_metrics.values())).all()
        assert all(c['near_target'] > 0 for c in env.get_attr('training_reset_counts'))
        assert all(t == 0 for t in env.get_attr('actual_shift_time'))
    finally:
        env.close()


@pytest.mark.parametrize('algorithm', ['ppo', 'sac'])
def test_existing_algorithms_still_train_and_evaluate(tmp_path, algorithm):
    env = make_vec_env(DronePayloadEnv, n_envs=1, seed=0,
                       env_kwargs=dict(trajectory='hover', shift=False, training=True,
                                       training_scenarios=TRAINING_SCENARIOS_VERSION,
                                       reward_version='R5'))
    try:
        args = training_args(tmp_path, algorithm=algorithm, envs=1,
                             pqn_steps_per_env=None, pqn_batch_size=None, pqn_epochs=None)
        settings = get_algorithm_settings(args)
        if algorithm == 'ppo':
            settings.update(n_steps=16, batch_size=16, n_epochs=1)
        else:
            settings.update(buffer_size=256, learning_starts=0, batch_size=16)
        model = create_or_load_model(args, env, tmp_path, settings)
        model.tensorboard_log = None
        model.learn(32)
        model.save(tmp_path / 'model')
        flights = evaluate(tmp_path / 'model.zip', tmp_path / 'evaluation',
                           trajectory='hover', duration=.2, shift=False, algorithm=algorithm)
        assert {f['controller'] for f in flights} == {algorithm, 'pid'}
        assert all(np.isfinite(f['total_rmse']) for f in flights)
    finally:
        env.close()


def test_stochastic_pqn_diagnostic_repeats_with_same_action_seed(tmp_path):
    env = DronePayloadEnv(trajectory='hover', shift=False)
    try:
        model = PQN(env=env, seed=0)
        model.experiment_reward_version = 'R5'
        model.save(tmp_path / 'model')
    finally:
        env.close()
    for folder in ['first', 'second']:
        evaluate(tmp_path / 'model.zip', tmp_path / folder, trajectory='hover',
                 duration=.2, shift=False, algorithm='pqn', deterministic=False, action_seed=3)
    assert ((tmp_path / 'first/pqn/hover/flight.csv').read_bytes()
            == (tmp_path / 'second/pqn/hover/flight.csv').read_bytes())
