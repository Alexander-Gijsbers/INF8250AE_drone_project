# Continuous-action PQN pilot

This adds experimental continuous-action PQN to the existing drone runtime.
`train.py` and `evaluate.py` remain the entry points. No changes are needed in
the physics, reward, sensor observations, four motor actions or benchmark cases.
The runtime adds one module, `pqn.py`. Tests are development files, not entry points.

## Architecture

The deterministic actor maps the existing 26- or 29-value observation to four
commands in `[-1, 1]`. Optional `--fine-error 10` appends the same three derived
features as PPO/SAC. The action-conditioned critic estimates `Q(observation, action)`.
Both networks use two 64-unit hidden layers, LayerNorm and ReLU, with RAdam
optimizers. The actor's final layer starts at zero, corresponding to the existing
loaded-hover trim. Fresh displacement-input weights start at zero as in the
other shared-runtime policies. Evaluation uses the actor without exploration noise.

Training collects a recent vectorized rollout, freezes its sampled-behavior
Q(lambda) targets, and updates the critic and actor over shuffled minibatches.
The actor update maximizes Q and penalizes excessive changes from the noiseless
actions stored during that rollout. Recent rollouts are discarded after updating.
There are no target networks, replay buffer or SAC entropy term.

True termination stops bootstrapping. A time limit bootstraps the terminal
observation and stops the return trace before the automatically reset episode.
This prevents another episode's observations or rewards leaking into targets.

SB3's `OnPolicyAlgorithm` supplies callbacks, logging and serialization. The
PPO update, PPO GAE and PPO clipping are not used by PQN.

## Initial pilot and reproduction

Use the existing Python 3.12 project environment; PQN adds no new runtime
dependencies. The command below was run for this delivery. Its 200,192 actual
interactions did not establish centered hover, and the selected best policy was
still the step-zero controller. It is a reproducible failed initial recipe, not
a recommended large-batch configuration. See `PQN_VERIFICATION.md` for the result:

```shell
python train.py --algorithm pqn --trajectory hover --steps 200000 --envs 4 --duration 20 --reward-version R5 --fine-error 10 --validation-suite centered --seed 0 --output runs/pqn_hover_pilot_s0
```

These defaults are a small CPU/PyBullet pilot, not a reproduction of the authors'
large-scale JAX/MuJoCo experiments. No claim of faster or better drone control is
established by the implementation's technical tests.

Review `evaluation/validation_summary.csv`, `best/validation.json` and
`training_summary.json`. Establish centered success before introducing shifted
training or starting a multi-seed batch. Improve and validate the pilot recipe
first. The initial untrained policy is eligible
for checkpoint selection, so a `best_model.zip` alone is not evidence of learning.
Check its `phase`, `global_steps` and centered-success metric.

Evaluate against the same PID baseline:

```shell
python evaluate.py --algorithm pqn --model runs/pqn_hover_pilot_s0/best/best_model.zip --trajectory hover --no-shift --output results/pqn_hover_pilot_s0
```

An informed fresh pilot uses the same command plus `--observe-payload` and a new
output folder. Recovery continuations, once hover works, can add `--shift` and
`--near-target-probability 0.5` and use `--validation-suite mixed`.

## Settings

The six new algorithm-specific controls are:

| Flag | Fresh default | Meaning |
| --- | ---: | --- |
| `--pqn-lambda` | 0.95 | Mixing of shorter/longer Q-return targets |
| `--pqn-noise-start` | 0.05 | Initial Gaussian exploration standard deviation |
| `--pqn-noise-end` | 0.01 | Final exploration standard deviation |
| `--pqn-noise-decay-fraction` | 0.5 | Fraction of the first requested budget used to decay noise |
| `--pqn-actor-penalty-coefficient` | 1.0 | Penalty strength for changes from rollout actor commands |
| `--pqn-actor-change-threshold` | 0.05 | Mean normalized action change before applying that penalty |

Familiar training controls have their own PQN values: `--learning-rate` (0.0003),
`--pqn-gamma` (0.995), `--pqn-steps-per-env` (64), `--pqn-batch-size` (256),
`--pqn-epochs` (4), and `--envs` (shared default 4). Full rollouts round requested
training interactions upward. The actual count is written to the training summary.
Q(lambda) is distinct from PPO's GAE lambda. PQN flags are rejected for PPO/SAC.

## Checkpoints and evaluation

PQN uses the same `.zip` checkpoint naming convention as the other algorithms.
It saves both networks, both optimizer states, the local exploration/shuffle RNG,
training counters, feature settings and exploration-decay horizon.

`--resume` requires a PQN checkpoint with matching environment observations.
PPO/SAC weights cannot be passed as a PQN checkpoint. Default continuation settings
come from the checkpoint; explicit PQN overrides are applied. The saved exploration
horizon is preserved, and changing its decay fraction on resume is rejected.
The shared trainer explicitly reseeds continuations using `--seed` and resets the
simulator. This is continuation training, not an exact restoration of an interrupted
physical trajectory or a partially collected rollout.

```shell
python train.py --algorithm pqn --resume runs/pqn_hover_pilot_s0/final_model.zip --trajectory hover --steps 200000 --envs 4 --duration 20 --reward-version R5 --validation-suite centered --seed 0 --output runs/pqn_hover_continue_s0
```

For a benchmark CSV, use `algorithm=pqn` with the same columns as the existing
SAC template. Both frozen JSON case files work with PQN. The evaluator hashes
`pqn.py` as part of a PQN suite's resume identity. Deterministic evaluation is
the reporting default; `--stochastic` is a noise-injection diagnostic using the
checkpoint's current exploration scale and the specified action seed.

## Verification

In the working project environment, install `pytest` if it is absent, then run:

```shell
python -m pytest tests/test_pqn.py tests/test_pqn_integration.py -q
```

The checks exercise numerical Q(lambda) targets, crash/timeout boundaries, a
continuous-control task with a known optimum, observation layouts, checkpoint and
optimizer restoration, real drone training and evaluation, suite resume, and
unchanged PPO/SAC defaults. They do not establish successful hover or recovery.
`PQN_VERIFICATION.md` records the checks run for this delivery.

## Sources and adaptations

The reference is Matteo Gallici's [continuous-action PQN extension](https://mttga.github.io/posts/pqn_continuous/)
and its [simplified JAX implementation](https://github.com/mttga/purejaxql/blob/230abac64abb5fb6f2e8fca465c89c9dc3057a43/purejaxql/simplified/pqn_mujoco_playground_simple.py).
The original discrete-action algorithm is described in
[Simplifying Deep Temporal Difference Learning](https://arxiv.org/abs/2407.04811).

This adaptation uses PyTorch/SB3/PyBullet, a single critic, parameter-free shared
features, a hover-trim actor initialization, correct Gymnasium timeout handling,
and CPU-sized rollout/network defaults. The actor penalty is expressed in
normalized action units, which equal the drone's action units. It is not an
official CleanRL or purejaxql implementation. Retain the Apache-2.0 reference
license in `licenses/purejaxql-LICENSE.txt` when sharing the adaptation.
