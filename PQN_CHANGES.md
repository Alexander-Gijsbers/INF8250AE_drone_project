# PQN in this project (10 December 2026)

This folder is the original project with everything needed for PQN merged in:
the PQN patch (`pqn_v1.patch`, minus its README section) and the later additions
below. All new options are off by default, so the earlier PPO/SAC/PQN commands
behave exactly as before.

## Setup and check

Create the environment from `environment.yml` and install gym-pybullet-drones as
the README describes, then run:

```
python -m pytest tests/test_pqn.py tests/test_pqn_integration.py tests/test_batched_vec_env.py
```

39 tests passed on a clean copy of this folder.

## Files added or changed

| File | Content |
|---|---|
| `pqn.py` | Continuous actor-critic PQN (from the patch), plus the options below. |
| `train.py`, `evaluate.py` | `--algorithm pqn` (from the patch), plus the options below in `train.py`. |
| `batched_vec_env.py` | `BatchedSubprocVecEnv`: worker processes that each step a group of environments, so the number of environments is not limited by the number of processes. Same seeds and reset rules as `DummyVecEnv`. |
| `warm_start_pqn.py` | Builds a PQN checkpoint whose actor imitates the team PID (behavior cloning on 40 noisy PID figure-eight flights, 4-8 g). Continue it with `train.py --resume`. |
| `summarize_run.py` | Training-episode length/return and every figure-eight validation, from a training log (UTF-8 or PowerShell UTF-16). |
| `select_checkpoint.py` | Best validated policy of a run up to a given step, with the run's own selection rule. Needs `--keep-validated-models`. |
| `tests/` | PQN tests from the patch, plus `test_batched_vec_env.py`. |
| `PQN_README.md`, `PQN_VERIFICATION.md`, `licenses/` | Documentation and license notice from the patch. |
| `pqn_development/` | Records of the development gates below. |

## New `train.py` options

| Option | Effect |
|---|---|
| `--vec-env dummy / subproc / batched` | All environments in this process (default); one process per environment; or `--workers N` processes, each stepping a group. |
| `--workers N` | Worker processes for `--vec-env batched` (default: CPU count). |
| `--validation-every STEPS` | Steps between validations (default 50000). |
| `--keep-validated-models` | Saves every validated policy as `validated_models/step_<N>_<phase>.zip` (about 0.1 MB each). |
| `--torch-threads N` | PyTorch threads for the network updates (default 1). |
| `--selection physical / original_reward` | Figure-eight checkpoint rule. `original_reward` is the report's SAC rule: highest original-reward (R1) return on the centered 8 g figure-eight validation flight, failure penalty included, recomputed from the flight for any training reward. `physical` (default) is the shared rule: survival, then path RMSE. |
| `--pqn-common-noise-scale S`, `--pqn-noise-hold-steps K` | Extra exploration noise shared by all four motors (collective thrust, no torque), std S x current noise std, redrawn every K steps and at episode starts. |
| `--pqn-actor-delay-steps N` | Critic-only updates until global step N. |
| `--pqn-actor-anchor-coefficient B` | Adds B x (mean squared normalized distance to a frozen copy of the actor taken at the first update, e.g. the warm start) to the actor loss. |

`training_config.json` in each run records every option used.

## Commands

Put each command on one line.

```
# Config B: from scratch, 256 envs on 22 worker processes, 5M steps (about 8 GB of RAM).
# Validated every 50k steps like SAC, keeping every validated policy.
python train.py --algorithm pqn --trajectory figure8 --steps 5000000 --envs 256 --vec-env batched --workers 22 --torch-threads 8 --validation-every 50000 --keep-validated-models --reward-version R1 --fine-error 10 --validation-suite centered --selection original_reward --pqn-common-noise-scale 4 --pqn-noise-hold-steps 30 --pqn-epochs 16 --pqn-batch-size 1024 --seed 0 --output runs/pqn_b_256x5m_s0 > pqn_b_256x5m_s0.log 2>&1

# Progress
python summarize_run.py pqn_b_256x5m_s0.log

# Best validated policy up to 1M steps (SAC's budget), and over the whole run
python select_checkpoint.py runs/pqn_b_256x5m_s0 --max-steps 1000000 --copy-to runs/pqn_b_256x5m_s0/best_up_to_1M.zip
python select_checkpoint.py runs/pqn_b_256x5m_s0 --max-steps 5000000

# Standard test (report Table 1 settings): line and figure-eight, then hover with the 0.8 s shift
python evaluate.py --algorithm pqn --model runs/pqn_b_256x5m_s0/best_up_to_1M.zip --trajectory all --duration 14 --output results/pqn_b_s0_1M
python evaluate.py --algorithm pqn --model runs/pqn_b_256x5m_s0/best_up_to_1M.zip --trajectory hover --duration 14 --shift-time 0.8 --output results/pqn_b_s0_1M_hover

# Warm start, then PQN with R5 (gate 8 settings)
python warm_start_pqn.py --output runs/warm_start/pqn_pid_bc_s0 --episodes 40 --epochs 30 --seed 0
python train.py --algorithm pqn --trajectory figure8 --steps 200000 --envs 16 --vec-env subproc --reward-version R5 --fine-error 10 --validation-suite centered --selection original_reward --resume runs/warm_start/pqn_pid_bc_s0.zip --pqn-epochs 16 --pqn-batch-size 128 --pqn-actor-delay-steps 50000 --pqn-actor-anchor-coefficient 10 --seed 0 --output runs/pqn_gate8_s0 > pqn_gate8_s0.log 2>&1
```

For seeds 1 and 2, change `--seed` and the names. Comparable SAC result for config B
(original reward + rescaled input, report Table 1, "Input only", 10 confirmation seeds):
15.8, 17.6, 19.9 cm (hover, line, figure-eight), 0/30 failed.

Note on config B at 1M steps: exploration noise decays over the first half of the
requested budget (2.5M steps here), so at 1M the noise is still 0.034 instead of
0.01 in a 1M-step run. For a strict equal-samples comparison, run 1M steps directly.

## Development gates (seed 0 each, figure-eight, 16 environments)

Records are in `pqn_development/gate_runs/` (configuration, validation summary,
condensed log). Validation = centered 8 g figure-eight, centered 8 g shifted
figure-eight, centered hover. Path RMSE = figure-eight moving-path RMSE.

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

Training R5 return per flight, by quarter of training: gate 5: 50.2, 47.7, 37.1, 27.2;
gate 7: 50.2, 46.0, 36.5, 23.0; gate 8: 50.2, 50.1, 50.1, 49.9.

Warm start alone, standard test (post-shift RMSE, cm): hover 4.95, line 6.71,
figure-eight 10.60; team PID 1.81, 1.54, 10.00. No failures.

In no gate did PQN improve on its starting policy. Each is one development seed.
