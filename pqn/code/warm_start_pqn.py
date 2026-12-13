"""Create a PQN checkpoint whose actor imitates the team PID (behavior cloning).

The PID flies the figure-eight training distribution (payload 4-8 g, centered).
Executed commands get Gaussian noise so the data includes recoveries, but every
label is the PID's own command for the visited state. The critic is untrained.
Continue with: train.py --algorithm pqn --resume <output>.zip (same --fine-error).

This changes the PQN recipe: PQN then starts from a PID imitation, unlike SAC,
which was trained from scratch.
"""
import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

sys.path.append(str(Path(__file__).resolve().parents[2] / 'common'))
from drone_env import DronePayloadEnv
from PID_delta_CoG import (PayloadPIDControl, DroneModel, get_trajectory_point,
                          get_trajectory_velocity)
from pqn import PQN
from train import get_algorithm_settings
from experiment_protocol import observation_configuration


def collect(episodes, duration, noise, seed, reward_version):
    rng = np.random.default_rng(seed)
    observations, labels = [], []
    survived = 0
    for episode in range(episodes):
        env = DronePayloadEnv(trajectory='figure8', training=True, shift=False,
                              duration=duration, reward_version=reward_version)
        obs, _ = env.reset(seed=seed + episode)
        pid = PayloadPIDControl(drone_model=DroneModel.CF2X)
        pid.GRAVITY = env.plant.total_mass * env.plant.G
        try:
            while True:
                t = env.steps * env.dt
                target, _ = get_trajectory_point('figure8', t)
                rpm, _, _ = pid.computeControlFromState(
                    env.dt, env.state, target_pos=target,
                    target_vel=get_trajectory_velocity('figure8', t))
                label = env.rpm_to_action(rpm)
                observations.append(obs)
                labels.append(label)
                executed = np.clip(label + noise * rng.normal(size=4), -1, 1)
                obs, _, terminated, truncated, info = env.step(executed)
                if terminated or truncated:
                    survived += int(not info['failed'])
                    break
        finally:
            env.close()
    print(f'Collected {len(labels)} PID-labelled states from {episodes} flights; '
          f'{survived}/{episodes} noisy PID flights completed.', flush=True)
    return np.asarray(observations, np.float32), np.asarray(labels, np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, help='Checkpoint path without .zip')
    parser.add_argument('--fine-error', type=float, default=10.0)
    parser.add_argument('--reward-version', default='R1')
    parser.add_argument('--episodes', type=int, default=40)
    parser.add_argument('--duration', type=float, default=20.0)
    parser.add_argument('--execution-noise', type=float, default=0.05)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)

    observations, labels = collect(args.episodes, args.duration, args.execution_noise,
                                   args.seed, args.reward_version)
    settings = get_algorithm_settings(SimpleNamespace(
        algorithm='pqn', learning_rate=None, fine_error=args.fine_error,
        observe_payload=False, expand_fine_error_inputs=False, resume=None))
    env = DronePayloadEnv(trajectory='figure8', training=True, duration=args.duration,
                          reward_version=args.reward_version)
    model = PQN('MlpPolicy', env, seed=args.seed, device='cpu', **settings)
    env.close()

    actor_parameters = list(model.policy.actor.parameters())
    optimizer = torch.optim.Adam(actor_parameters, lr=1e-3)
    x = torch.as_tensor(observations)
    y = torch.as_tensor(labels)
    generator = torch.Generator().manual_seed(args.seed)
    for epoch in range(args.epochs):
        order = torch.randperm(len(x), generator=generator)
        losses = []
        for start in range(0, len(x), 256):
            batch = order[start:start + 256]
            loss = F.mse_loss(model.policy.actor_action(x[batch]), y[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        if epoch % 5 == 0 or epoch == args.epochs - 1:
            print(f'epoch {epoch}: imitation MSE {np.mean(losses):.5f}', flush=True)

    model.experiment_reward_version = args.reward_version
    model.experiment_observe_payload = False
    model.experiment_observation_version = observation_configuration(False)['observation_version']
    model.experiment_warm_start = dict(source='team PID behavior cloning', episodes=args.episodes,
                                       execution_noise=args.execution_noise, epochs=args.epochs,
                                       samples=len(labels), seed=args.seed)
    model.save(args.output)
    print(f'Saved {args.output}.zip', flush=True)


if __name__ == '__main__':
    main()
