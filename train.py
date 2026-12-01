"""Shared PPO/SAC training entry point for the payload-control environment."""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path

import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor

from drone_env import DronePayloadEnv


# PPO settings: current fine-tuning experiment (v4).
# The supplied original PPO weights were trained with 0.0001 and 10 epochs.
PPO_SETTINGS = dict(
    learning_rate=0.00003,
    n_epochs=5,
    n_steps=1024,
    batch_size=256,
    gamma=.995,
    gae_lambda=.95,
    clip_range=.2,
    ent_coef=0.0,
    policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64]), log_std_init=-2.5),
)

# TODO(SAC teammate): tune these starting values and document the experiments.
# This configuration is prepared for execution; its flight performance is untested.
# Tune entropy/exploration with the environment's dt-scaled reward in mind.
SAC_SETTINGS = dict(
    learning_rate=0.0003,
    buffer_size=200000,
    learning_starts=10000,
    batch_size=256,
    tau=.005,
    gamma=.995,
    train_freq=1,
    # One gradient update per collected transition, including with multiple envs.
    gradient_steps=-1,
    ent_coef='auto',
    policy_kwargs=dict(net_arch=[64, 64]),
)


def get_algorithm_settings(args):
    """Copy one algorithm's defaults, then apply explicit command-line overrides."""
    algorithm = getattr(args, 'algorithm', 'ppo')
    if algorithm not in ('ppo', 'sac'):
        raise ValueError('algorithm must be ppo or sac')
    settings = deepcopy(PPO_SETTINGS if algorithm == 'ppo' else SAC_SETTINGS)
    if args.learning_rate is not None:
        settings['learning_rate'] = args.learning_rate
    ppo_epochs = getattr(args, 'ppo_epochs', None)
    if ppo_epochs is not None:
        if algorithm != 'ppo':
            raise ValueError('--ppo-epochs applies only to PPO')
        settings['n_epochs'] = ppo_epochs
    if not math.isfinite(settings['learning_rate']) or settings['learning_rate'] <= 0:
        raise ValueError('learning rate must be finite and positive')
    if algorithm == 'ppo' and settings['n_epochs'] <= 0:
        raise ValueError('PPO epochs must be positive')
    return settings


def restore_sac_replay(model, args, settings):
    """Continue SAC with saved experience, or warm up a fresh buffer."""
    model_path = Path(args.resume)
    sibling_replay = model_path.with_name(model_path.stem + '_replay_buffer.pkl')
    replay_option = getattr(args, 'replay_buffer', None)
    replay_path = Path(replay_option) if replay_option else sibling_replay
    if replay_option or replay_path.exists():
        model.load_replay_buffer(replay_path)
        if model.replay_buffer.n_envs != args.envs:
            raise ValueError(
                f'Replay buffer requires --envs {model.replay_buffer.n_envs}; '
                f'the requested value is {args.envs}. '
                'A model-only checkpoint can start with fresh experience.'
            )
        print(f'Loaded SAC replay experience from {replay_path}', flush=True)
    else:
        print('SAC fine-tuning starts with a fresh replay buffer.', flush=True)
        model.learning_starts = model.num_timesteps + settings['learning_starts']


def create_or_load_model(args, env, output, settings):
    """Create a policy, or restore it and apply the supported tuning overrides.

    Resume applies the selected learning rate and PPO epoch count. Other settings,
    including network architecture, come from the checkpoint when resuming.
    """
    algorithm = getattr(args, 'algorithm', 'ppo')
    algorithm_class = PPO if algorithm == 'ppo' else SAC
    if args.resume:
        model = algorithm_class.load(args.resume, env=env, device='cpu')
        model.set_random_seed(args.seed)
        model.tensorboard_log = str(output / 'tensorboard')
        model.learning_rate = settings['learning_rate']
        model.lr_schedule = lambda _: settings['learning_rate']
        if algorithm == 'ppo':
            model.n_epochs = settings['n_epochs']
        else:
            restore_sac_replay(model, args, settings)
    else:
        model = algorithm_class(
            'MlpPolicy', env, seed=args.seed, device='cpu', verbose=1,
            tensorboard_log=str(output / 'tensorboard'), **settings,
        )
        if algorithm == 'ppo':
            # Start PPO's mean action at the known loaded hover trim.
            with torch.no_grad():
                model.policy.action_net.weight.zero_()
                model.policy.action_net.bias.zero_()
        # TODO(SAC teammate): assess SAC's initial actor/entropy exploration.
    return model


def save_training_state(model, path, algorithm):
    """Save the policy/optimizer and, for SAC, its replay experience."""
    model.save(path)
    if algorithm == 'sac':
        replay_path = path.with_name(path.name + '_replay_buffer.pkl')
        model.save_replay_buffer(replay_path)


def train(args):
    algorithm = getattr(args, 'algorithm', 'ppo')
    settings = get_algorithm_settings(args)
    replay_option = getattr(args, 'replay_buffer', None)
    if replay_option and (algorithm != 'sac' or not args.resume):
        raise ValueError('--replay-buffer requires --algorithm sac and --resume')
    torch.set_num_threads(1)
    if args.output is None:
        args.output = f'runs/{algorithm}_{args.trajectory}'
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    env = make_vec_env(
        DronePayloadEnv, n_envs=args.envs, seed=args.seed,
        env_kwargs=dict(trajectory=args.trajectory, training=True,
                        shift=args.shift, duration=args.duration),
        monitor_dir=str(output / 'monitor'),
    )
    evaluation = Monitor(DronePayloadEnv(
        trajectory=args.trajectory, shift=args.shift, duration=args.duration))
    model = None
    try:
        evaluation.reset(seed=10000)
        model = create_or_load_model(args, env, output, settings)
        message = f'{algorithm.upper()} | learning_rate={model.learning_rate}'
        if algorithm == 'ppo':
            message += f' | n_epochs={model.n_epochs}'
        print(message, flush=True)

        configuration = dict(vars(args), algorithm=algorithm,
                             algorithm_settings=settings)
        configuration['effective_model_settings'] = {
            name: getattr(model, name) for name in settings if name != 'policy_kwargs'
        }
        configuration['effective_model_settings']['policy_kwargs'] = model.policy_kwargs
        configuration['effective_learning_starts'] = getattr(model, 'learning_starts', None)
        with (output / 'training_config.json').open('w') as file:
            json.dump(configuration, file, indent=2, default=str)
        callbacks = [
            CheckpointCallback(
                save_freq=max(1, 100000 // args.envs),
                save_path=str(output / 'checkpoints'), name_prefix=algorithm,
                save_replay_buffer=algorithm == 'sac',
            ),
            EvalCallback(
                evaluation, best_model_save_path=str(output / 'best'),
                log_path=str(output / 'evaluation'),
                eval_freq=max(1, 50000 // args.envs), n_eval_episodes=1,
                deterministic=True,
            ),
        ]
        model.learn(total_timesteps=args.steps, callback=callbacks,
                    reset_num_timesteps=not bool(args.resume), tb_log_name=args.trajectory)
        save_training_state(model, output / 'final_model', algorithm)
    except KeyboardInterrupt:
        if model is not None:
            save_training_state(model, output / 'interrupted_model', algorithm)
            print('Saved interrupted training state.', flush=True)
    finally:
        env.close()
        evaluation.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--algorithm', choices=['ppo', 'sac'], default='ppo')
    parser.add_argument('--trajectory', choices=['hover', 'line', 'figure8'], default='hover')
    parser.add_argument('--steps', type=int, default=600000)
    parser.add_argument('--envs', type=int, default=4)
    parser.add_argument('--duration', type=float, default=6.0)
    parser.add_argument('--shift', action='store_true')
    parser.add_argument('--resume', help='Checkpoint from the selected algorithm')
    parser.add_argument('--replay-buffer', help='Optional SAC replay buffer for --resume')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--learning-rate', type=float, default=None,
                        help='Override learning_rate for the selected algorithm')
    parser.add_argument('--ppo-epochs', type=int, default=None,
                        help='Override PPO n_epochs, including when resuming')
    parser.add_argument('--output', default=None)
    args = parser.parse_args()
    if args.steps <= 0 or args.envs <= 0:
        parser.error('steps and envs must be positive')
    if args.replay_buffer and (args.algorithm != 'sac' or not args.resume):
        parser.error('--replay-buffer requires --algorithm sac and --resume')
    try:
        get_algorithm_settings(args)
    except ValueError as error:
        parser.error(str(error))
    train(args)


if __name__ == '__main__':
    main()
