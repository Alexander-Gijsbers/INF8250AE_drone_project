# Shared code

The runtime shared by PPO and PQN, and the physics and PID shared by all three
algorithms. `train.py` and `evaluate.py` are the command-line entry points; run
them from the project folder (`python common/train.py ...`).

| File | Purpose |
| --- | --- |
| `train.py` | PPO/SAC/PQN training, validation, checkpoint selection and run logging |
| `evaluate.py` | Single-flight diagnostics and fixed-suite comparisons against PID |
| `drone_env.py` | Gymnasium environment, observations and motor-action mapping |
| `PID_delta_CoG.py` | Payload physics, PID controller and reference trajectories |
| `PID.py` | Standalone PID demonstration without the payload model |
| `experiment_protocol.py` | Common settings, reward versions, scenario sampling and recovery metrics |
| `policy_features.py` | `FineError` feature extractor used by saved policies |
| `pqn.py` | Continuous-action PQN (see `pqn/README.md`) |
| `batched_vec_env.py` | Worker processes that each step a group of environments (`--vec-env batched`) |
| `benchmarks/hover_52_cases.json` | Fixed hover reporting cases |
| `benchmarks/figure8_transfer_cases.json` | Fixed figure-eight transfer cases |
| `benchmarks/sac_random_scenarios.json` | The 50 random scenarios of the SAC tests, used by the PQN study |
| `sac_models.template.csv` | Template for listing selected SAC checkpoints |

`PID_delta_CoG.py` supplies the physical model for RL as well as PID. Keep the
import path `policy_features.FineError` for checkpoint compatibility. Use
`evaluate.py` for matched PID comparisons; the standalone PID demo keeps
different historical defaults.

## Observation information

| Variant | Training flag | Environment observations | With `--fine-error 10` |
| --- | --- | ---: | ---: |
| Uninformed about displacement | Omit `--observe-payload` | 26 | 29 policy features |
| Displacement-informed | Add `--observe-payload` | 29 | 32 policy features |

Both variants receive position error, world velocity, target velocity, body
orientation, angular velocity, previous motor action and known total mass.
The informed variant adds three **current body-frame payload-displacement**
values relative to the initial attachment, scaled by 10 mm. These inputs do not
announce a future event.

`FineError` appends `tanh(gain * position_error_in_metres)` for each position axis.
It changes the representation without adding sensor information. Evaluation infers
the observation layout from the saved model.

## Training

PPO, SAC and PQN have separate `PPO_SETTINGS`, `SAC_SETTINGS` and `PQN_SETTINGS`
blocks in `train.py`. `--learning-rate` overrides the chosen algorithm's learning
rate. PPO also exposes `--ppo-epochs`, `--ppo-gamma` and `--ppo-gae-lambda`; the
PQN options are listed in `pqn/README.md`. The SAC results come from `sac/code/train.py`,
not from the SAC settings of this trainer.

### Reward and training scenarios

Select reward versions explicitly. R5 retains the original position, velocity,
attitude and effort terms (R1) and adds the following precision shaping,
multiplied by the control timestep:

```text
exp(-(distance / 0.05)^2) + exp(-(distance / 0.15)^2) - min(distance, 1)
```

Distance is in metres. Failure penalties are handled separately by the
environment. The SAC trainer's `--precision-reward` option is the same shaping.

Hover training samples payload mass from 4-8 g. With `--shift`, normal episodes
have a 50% probability of a scheduled shift, random time from 3.5-8 s, one of four
cardinal directions and horizontal displacement from 3-10 mm. Shifted payloads
also move down 6 mm. `--near-target-probability 0.5` replaces half the training
starts with mildly perturbed airborne states carrying an already-offset payload.
Validation and reporting keep the standard ground start.

`--random-shift-mm M` (line or figure-eight) shifts the payload in every training
episode by 0 to M mm sideways in a random direction, 6 mm down, at a random time
in 0.5-10.5 s, as in the SAC shift training.

### Checkpoint selection

For hover, validation uses a centered case and eight shifted cases at 6.5 g.
The mixed suite selects checkpoints by balanced centered-success/shifted-recovery
rate, then survival, then fixed-horizon RMSE. It evaluates incoming, periodic
and final policies. Training reward alone does not select the reported models.

For the figure-eight, `--selection` chooses the rule:

| Rule | Selects |
| --- | --- |
| `physical` (default) | Survival across all validation cases, then centered figure-eight moving-path RMSE |
| `original_reward` | Highest original-reward (R1) return on the centered 8 g figure-eight, failure penalty included (the SAC rule) |
| `shifted_reward` | Highest mean R1 return on four shifted 6.5 g figure-eights (10-40 mm, the SAC validation flights) |

`--keep-validated-models` saves every validated policy under `validated_models/`,
so that `pqn/code/select_checkpoint.py` can pick the best one up to any step.

## Evaluation

### Inspect one policy

This example runs a shifted 8 g figure-eight flight and the PID reference:

```shell
python common/evaluate.py --algorithm ppo --model ppo/models/selected/ppo_informed_s0.zip --trajectory figure8 --payload-mass 0.008 --duration 20 --gui --plots --output results/ppo/figure8_check
```

Use `--algorithm pqn` for PQN, `--no-shift` for a centered payload, and
`--trajectory hover` or `line` for other supported references. Single-flight
diagnostics also accept `--shift-time` and `--payload-shift-mm DX DY DZ`.
`--stochastic --action-seeds 1 2 3` supports action-sampling diagnostics; the
standard benchmark remains deterministic.

### Run the shared reporting suites

The manifest lists one selected checkpoint per algorithm, information variant and
training seed. Paths are relative to the manifest. Copy `sac_models.template.csv`
to `sac_models.csv` and fill the actual paths, selection counters and seed metadata
from the training records. The `FILL_...` entries intentionally require completion.

```shell
python common/evaluate.py --models-manifest common/sac_models.csv --test-suite common/benchmarks/hover_52_cases.json --check-suite
python common/evaluate.py --models-manifest common/sac_models.csv --test-suite common/benchmarks/hover_52_cases.json --output results/sac/hover_shared_v1
python common/evaluate.py --models-manifest common/sac_models.csv --test-suite common/benchmarks/figure8_transfer_cases.json --output results/sac/figure8_shared_v1 --save-trajectories
```

The suite JSON fixes the physical settings; single-flight overrides cannot be
combined with suite mode. PID runs once per physical case. `--check-suite`
loads the selected models and validates the inputs without flying.
Append `--resume` to continue an interrupted suite with identical cases,
checkpoints, source versions and output options. Close `comparison.csv` in
Excel while evaluation writes it to avoid Windows file-lock errors.

### Fixed protocol and metrics

| Setting | Reporting value |
| --- | --- |
| Duration | 20 s |
| Control / physics frequency | 120 / 240 Hz |
| Initial position / attitude | `[0, 0, 0.05]` m / zero roll, pitch and yaw |
| Learned-policy action selection | Deterministic |
| Hover settling | Position error <5 cm and speed <5 cm/s for 0.5 s |
| Hover recovery | Ready before the event, survives, and meets final settling conditions |
| Figure-eight primary tracking score | 3D RMSE during `[2, 10)` s, 960 expected samples |

The hover suite contains 41 main 6.5 g cases, ten 4/8 g robustness cases and one
known legacy reference. The main grid uses five shift magnitudes, four directions
and event times 4.5/7.5 s, plus the centered control. The 12.5 mm magnitude is
outside the training range. Keep these groups separate when reporting results.

The two figure-eight cases use 8 g payloads: centered, or shifted at 3.5 s by
`[0, -7.5, -6]` mm. The final reference is held after the moving path ends.

Survival and accurate recovery are separate outcomes. Unready, failed and
unsettled trials stay in the recovery denominator. Missing recovery times are
not zero; remaining inside tolerance can legitimately give zero recovery time.
Figure-eight missing moving-path samples receive a 5 m error contribution.
Blank clipping metrics mean unmeasured. A plotted path's shape alone does not
show whether the drone reaches each reference position at the correct time.
Failure occurs at position error >5 m, or after the initial 0.5 s grace period
at altitude <0.03 m or absolute roll/pitch >1.05 rad. A normal timeout is not
a failure.

## Outputs

Training records configurations, actual interaction counts, validation scores,
selected checkpoints, periodic checkpoints and the final model. Keep
`training_config.json`, `training_summary.json`, `best/validation.json` and the
selected model together. Best and final models can differ substantially.

Evaluation produces `comparison.csv` and per-flight summaries. Suite runs also
record `suite_run.json`, source/model hashes and frozen input copies.
`--save-trajectories` keeps `flight.csv` for every suite flight. Keep failures
and missing recoveries in the results.
