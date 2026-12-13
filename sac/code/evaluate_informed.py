"""evaluate.py for a model trained with --payload-obs (same arguments).

The policy also receives the package displacement; evaluate.py and drone_env.py are unchanged.
"""

import numpy as np

import evaluate
from drone_env import DronePayloadEnv
from train import payload_displacement

blind_observation = DronePayloadEnv._observation
DronePayloadEnv._observation = lambda self: np.concatenate(
    [blind_observation(self), payload_displacement(self)]
).astype(np.float32)

if __name__ == "__main__":
    evaluate.main()
