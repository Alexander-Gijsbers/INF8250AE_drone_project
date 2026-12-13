"""Optional policy features, shared by training and checkpoint loading."""

import math

import torch
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class FineError(BaseFeaturesExtractor):
    """Keep the observation and append tanh(gain * position error in metres).

    DronePayloadEnv stores position error / 2 in its first three entries.
    This feature adds no measurements and does not change motor commands.
    Keeping the class in an importable module lets evaluate.py load it too.
    """

    def __init__(self, observation_space, gain=10.0):
        gain = float(gain)
        if not math.isfinite(gain) or gain <= 0:
            raise ValueError("Fine-error gain must be finite and positive")
        if len(observation_space.shape) != 1 or observation_space.shape[0] not in (
            26,
            29,
        ):
            raise ValueError("FineError requires the project state26 or state29 layout")
        super().__init__(observation_space, observation_space.shape[0] + 3)
        self.gain = gain

    def forward(self, observations):
        error_m = 2.0 * observations[:, :3]
        return torch.cat((observations, torch.tanh(self.gain * error_m)), dim=1)
