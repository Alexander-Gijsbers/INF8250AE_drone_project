# PQN: continuous-action Parallelised Q-Network

A continuous-action PQN controller for the figure-eight, trained without payload
information and tested on hover, line and figure-eight with payload shifts.
`pqn.ipynb` trains the final recipe on every seed, flies the standard test, the
random scenarios and the shift sizes, continues the runs that learned with random
payload shifts, and ends with the development stages that chose the settings. The
algorithm is `common/pqn.py`; training and evaluation use `common/train.py` and
`common/evaluate.py` (see `common/README.md`).

| Folder | Content |
| --- | --- |
| `code/select_checkpoint.py` | Best validated policy of a run up to a given step, with the run's own selection rule (needs `--keep-validated-models`) |
| `code/summarize_run.py` | Training-episode length and return, and every figure-eight validation, from a training log (UTF-8 or PowerShell UTF-16) |
| `code/warm_start_pqn.py` | A PQN checkpoint whose actor imitates the team PID (behavior cloning), used by development gates 4, 5, 7 and 8 |
| `tests/` | Unit and simulator tests of PQN, the shared trainer and `batched_vec_env.py` |
| `pilots/` | Records of the development gates below: configuration, validation summary and condensed log of each run |

## Algorithm

The deterministic actor maps the 26- or 29-value observation to four motor
commands in `[-1, 1]`. Optional `--fine-error 10` appends the same three derived
features as PPO and SAC. The action-conditioned critic estimates
`Q(observation, action)`. Both networks use two 64-unit hidden layers, LayerNorm
and ReLU, with RAdam optimizers. The actor's final layer starts at zero, which
corresponds to the loaded-hover trim. Evaluation uses the actor without
exploration noise.

Training collects a recent vectorized rollout, freezes its sampled-behavior
Q(lambda) targets, and updates the critic and actor over shuffled minibatches for
several epochs. The actor update maximizes Q and penalizes excessive changes from
the noiseless actions stored during that rollout. Rollouts are discarded after
updating. There are no target networks, replay buffer or entropy term.

True termination stops bootstrapping. A time limit bootstraps the terminal
observation and stops the return trace before the automatically reset episode, so
another episode's observations or rewards do not leak into targets. SB3's
`OnPolicyAlgorithm` supplies callbacks, logging and serialization; the PPO update
is not used.

## Options of `common/train.py`

| Option | Default | Meaning |
| --- | ---: | --- |
| `--pqn-lambda` | 0.95 | Q(lambda) mixing of shorter and longer returns |
| `--pqn-noise-start`, `--pqn-noise-end` | 0.05, 0.01 | Gaussian exploration standard deviation at the start and the end of its decay |
| `--pqn-noise-decay-fraction` | 0.5 | Fraction of the first requested budget used to decay the noise |
| `--pqn-common-noise-scale S`, `--pqn-noise-hold-steps K` | 0, 1 | Extra noise shared by the four motors (collective thrust, no torque), std S times the current noise std, redrawn every K steps and at episode starts |
| `--pqn-actor-penalty-coefficient` | 1.0 | Strength of the penalty on changes from the rollout actor commands |
| `--pqn-actor-change-threshold` | 0.05 | Mean normalized action change before that penalty applies |
| `--pqn-actor-delay-steps N` | 0 | Critic-only updates until global step N |
| `--pqn-actor-anchor-coefficient B` | 0 | Adds B times the mean squared normalized distance to a frozen copy of the actor taken at the first update (for example a warm start) |
| `--pqn-steps-per-env`, `--pqn-batch-size`, `--pqn-epochs`, `--pqn-gamma` | 64, 256, 4, 0.995 | Rollout length per environment, minibatch size, epochs per rollout, discount |
| `--vec-env dummy / subproc / batched`, `--workers N` | dummy | All environments in this process, one process per environment, or N worker processes each stepping a group |
| `--validation-every STEPS` | 50000 | Steps between validations |
| `--keep-validated-models` | off | Save every validated policy as `validated_models/step_<N>_<phase>.zip` (about 0.1 MB each) |
| `--torch-threads N` | 1 | PyTorch threads for the network updates |

The PQN options are rejected for PPO and SAC. `--resume` requires a PQN checkpoint
with matching observations; the saved exploration horizon is kept, and changing its
decay fraction on resume is rejected. `training_config.json` in each run records
every option used.

## The final recipe

The development study chose lambda 0.65 and 10M steps with the original reward (R1).
One seed, as the notebook trains it, from the project folder:

```shell
python common/train.py --algorithm pqn --trajectory figure8 --fine-error 10 --envs 256 --vec-env batched --workers 22 --torch-threads 8 --validation-every 50000 --keep-validated-models --validation-suite centered --selection original_reward --steps 10000000 --reward-version R1 --pqn-common-noise-scale 4 --pqn-noise-hold-steps 30 --pqn-epochs 16 --pqn-batch-size 1024 --pqn-lambda 0.65 --pqn-noise-decay-fraction 0.25 --seed 10 --output runs/pqn/pqn_b_lambda065_10m_s10 > runs/pqn/logs/pqn_b_lambda065_10m_s10.log 2>&1
```

Create `runs/pqn/logs/` first (the notebook does it itself). 256 environments on 22
worker processes need about 8 GB of RAM; set `WORKERS` and `TORCH_THREADS` in the
notebook's settings for the machine. The noise decays over the first 2.5M steps, as
in a 5M-step run. The kept policy is the best periodic validation (the step-0 policy
excluded), copied here to `kept.zip`:

```shell
python pqn/code/summarize_run.py runs/pqn/logs/pqn_b_lambda065_10m_s10.log
python pqn/code/select_checkpoint.py runs/pqn/pqn_b_lambda065_10m_s10 --max-steps 10000000 --copy-to runs/pqn/pqn_b_lambda065_10m_s10/kept.zip
python common/evaluate.py --algorithm pqn --model runs/pqn/pqn_b_lambda065_10m_s10/kept.zip --trajectory all --duration 14 --output results/pqn/check_s10
```

The training with random shifts continues a run from its kept checkpoint with
`--random-shift-mm 40 --selection shifted_reward --resume <checkpoint>`.

## Development gates

Before the study, eight short pilots on seed 0 (figure-eight, 16 environments)
searched for a working setting. Their records are in `pilots/`. Validation: centered
8 g figure-eight, shifted 8 g figure-eight and centered hover; path RMSE is the
figure-eight moving-path RMSE.

| Gate | Setting | Steps | Result |
|---|---|---|---|
| 1 | From scratch, R1, default noise | 300k | Learned to drop at once: training episodes end at 0.51 s from 50k on; no validation flight survived after step 0. |
| 2 | + shared noise (4x, held 30 steps) | 300k | Untrained-policy probe climbs up to 64 cm, but the critic stayed flat in collective thrust; the actor drifted to [0.53, -1.00, -0.95, -0.97]; same collapse. |
| 3 | + 16 epochs, minibatch 128 | 300k | Training episodes grew from 0.51 s to about 2 s by 180k, collapsed to 0.51 s at about 210k; no validation flight survived. |
| 4 | Warm start, R5, actor held 50k | 100k of 300k | Flew like the warm start at 50k; all validation flights crashed at 100k. Stopped. |
| 5 | Gate 4 + rolling actor penalty (100, threshold 0) | 200k | No crashes; R1 return 26.06 to 24.27, path RMSE 12.4 to 29.5 cm. |
| 6 | Gate 3 with gamma 0.98 | 200k of 300k | Same collapse: episodes at 0.51 s from 21k; no validation flight survived. Stopped. |
| 7 | Gate 5 with gamma 0.98 | 200k | No crashes, faster degradation: R1 return 26.06 to 18.81, path RMSE 12.4 to 51 cm. |
| 8 | Warm start, R5, actor held 50k, fixed anchor 10 | 200k | Stayed at the warm start: R1 return 26.06 to 26.06, path RMSE 12.4 to 12.3 cm, hover RMSE 0.44 to 1.7 cm. |

Warm start alone, standard test (post-shift RMSE, cm): hover 4.95, line 6.71,
figure-eight 10.60; team PID 1.81, 1.54, 10.00. No failures. In no gate did PQN
improve on its starting policy; each is one development seed. The study then used
256 environments from scratch (configuration B).

## Tests

```shell
python -m pytest pqn/tests -q
```

39 tests: hand-computed Q(lambda) targets and episode boundaries, termination
against time limits, all observation layouts, checkpoint and optimizer restoration,
a continuous-control task with a known optimum, real drone training, validation and
evaluation for informed and uninformed policies, suite resume, the batched vector
environment, and unchanged PPO/SAC defaults. They check the implementation, not
flight performance.

## Sources

The reference is Matteo Gallici's [continuous-action PQN extension](https://mttga.github.io/posts/pqn_continuous/)
and its [simplified JAX implementation](https://github.com/mttga/purejaxql/blob/230abac64abb5fb6f2e8fca465c89c9dc3057a43/purejaxql/simplified/pqn_mujoco_playground_simple.py).
The original discrete-action algorithm is described in
[Simplifying Deep Temporal Difference Learning](https://arxiv.org/abs/2407.04811).

This adaptation uses PyTorch, SB3 and PyBullet, a single critic, parameter-free
shared features, a hover-trim actor initialization, Gymnasium timeout handling and
CPU-sized defaults. It is not an official CleanRL or purejaxql implementation. The
Apache-2.0 license of the reference is in `licenses/purejaxql-LICENSE.txt`.
