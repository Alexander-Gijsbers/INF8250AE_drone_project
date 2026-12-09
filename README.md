# Drone payload control

INF8250AE reinforcement-learning project: control a quadrotor carrying a payload
whose attachment position can shift during flight. The project compares learned
controllers with an improved PID baseline using shared physics and evaluation.

The current runtime supports **PPO and SAC**, four independent motor commands,
and policies with or without direct payload-displacement information. The PPO
information-comparison study is complete. Its results and the earlier SAC branch
experiments are reported separately below.

## Files to use

Only `train.py` and `evaluate.py` are the normal command-line entry points.

| File | Purpose |
| --- | --- |
| `train.py` | PPO/SAC training, validation, checkpoint selection and run logging |
| `evaluate.py` | Single-flight diagnostics and fixed-suite comparisons against PID |
| `drone_env.py` | Shared Gymnasium environment, observations and motor-action mapping |
| `PID_delta_CoG.py` | Payload physics, PID controller and reference trajectories |
| `experiment_protocol.py` | Common settings, reward versions, scenario sampling and recovery metrics |
| `policy_features.py` | `FineError` feature extractor used by saved policies |
| `benchmarks/hover_52_cases.json` | Fixed hover reporting cases |
| `benchmarks/figure8_transfer_cases.json` | Fixed figure-eight transfer cases |
| `sac_models.template.csv` | Template for listing selected SAC checkpoints |

Keep the six Python modules together. `PID_delta_CoG.py` supplies the physical
model for RL as well as PID. Keep the import path `policy_features.FineError`
for checkpoint compatibility. 
Use `evaluate.py` for matched PID comparisons; the standalone PID demo retains
different historical defaults.

## Setup

Use **Python 3.12** and the working project environment. The repository's existing
Conda setup is:

```shell
conda env create -f environment.yml
conda activate rl-drone-control
python -m pip install --no-deps git+https://github.com/utiasDSL/gym-pybullet-drones.git
```

The checked-in environment selects OpenBLAS to address the Windows conflict
encountered between Conda MKL and pip-installed PyTorch. The dependencies include
PyBullet, gym-pybullet-drones, Gymnasium, Stable-Baselines3, PyTorch, NumPy, SciPy,
pandas, Matplotlib and TensorBoard.

This setup command installs the current upstream simulator. Reproducing the
frozen experiments requires the matching working environment and simulator
revision. The recorded reference versions include Python 3.12.16,
gym-pybullet-drones 2.2.0, PyBullet 3.2.5, Gymnasium 1.3.0 and SB3 2.9.2. A full
environment lock and upstream simulator commit remain missing reproduction
inputs. Preserve the working environment before updating dependencies.

Run commands from the folder containing `train.py` and `evaluate.py`:

```shell
python train.py --help
python evaluate.py --help
```

## Shared environment and PID baseline

The plant is a single CF2X model with a 29 g modeled base mass and a rigidly
attached payload. The payload is a separate body with finite inertia and a fixed
PyBullet constraint. Updating the attachment preserves the drone's pose and
initializes the payload's rigid-body velocity at its new position.

The shift is a prescribed change between attachment configurations. It does not
simulate individual support fractures, damaged rotors or the mechanical motion
during the relocation. Payload collisions are omitted in this flight model.

The PID baseline uses loaded-weight feedforward, target velocity, an explicit
attitude-correction cap and motor limits. PID and learned policies use the same
loaded plant, references and environment RPM bounds. RL commands four independent
normalized actions in `[-1, 1]`, mapped to RPM around the known loaded hover trim.

### Observation information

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
It changes the representation without adding sensor information. Keep its setting
matched between information variants. Evaluation infers the observation layout
from the saved model.

## Training

PPO and SAC have separate `PPO_SETTINGS` and `SAC_SETTINGS` blocks in `train.py`.
`--learning-rate` overrides the chosen algorithm's learning rate. PPO also exposes
`--ppo-epochs`, `--ppo-gamma` and `--ppo-gae-lambda`.

The reported PPO continuations use learning rate `0.00003`, five epochs, rollout
length 1,024 per environment, four environments, batch size 256, gamma 0.995 and
GAE lambda 0.95. The SAC teammate maintains SAC optimizer and entropy choices;
the shared script's SAC defaults are starting settings.

### Reward and training scenarios

Select reward versions explicitly. The final PPO study uses `--reward-version R5`.
R5 retains the original position, velocity, attitude and effort terms and adds
the following precision shaping, multiplied by the control timestep:

```text
exp(-(distance / 0.05)^2) + exp(-(distance / 0.15)^2) - min(distance, 1)
```

Distance is in metres. Failure penalties are handled separately by the
environment. Earlier rewards remain available for historical compatibility.
The earlier SAC branch's `--precision-reward` option is represented by R5 in the
shared runtime; use `--reward-version R5` with the current scripts.

Hover training samples payload mass from 4–8 g. With `--shift`, normal episodes
have a 50% probability of a scheduled shift, random time from 3.5–8 s, one of four
cardinal directions and horizontal displacement from 3–10 mm. Shifted payloads
also move down 6 mm. `--near-target-probability 0.5` replaces half the training
starts with mildly perturbed airborne states carrying an already-offset payload.
Validation and reporting retain the standard ground start.

For hover, validation uses a centered case and eight shifted cases at 6.5 g.
The mixed suite selects checkpoints by balanced centered-success/shifted-recovery
rate, then survival, then fixed-horizon RMSE. It evaluates incoming, periodic
and final policies. Training reward alone does not select the reported models.

<details>
<summary>PPO continuation reproduction</summary>

The completed information comparison starts from a learned **2,800,000-step
parent**. Each continuation collects **200,704 additional interactions**. Ten
matched continuation seeds share that parent; they are not independent complete
training runs. A separate fresh-training attempt failed to establish reliable
hover and remains a different experiment.

The optional full release archive supplies the prepared starting policies under
`reference_models/initial/`. Those weights are shared separately from the minimal
runtime. For seed 0:

```shell
python train.py --algorithm ppo --trajectory hover --resume reference_models/initial/state_only.zip --steps 200000 --envs 4 --duration 20 --shift --near-target-probability 0.5 --reward-version R5 --fine-error 10 --validation-suite mixed --learning-rate 0.00003 --ppo-epochs 5 --ppo-gamma 0.995 --ppo-gae-lambda 0.95 --seed 0 --output runs/ppo_state_only_s0
python train.py --algorithm ppo --trajectory hover --resume reference_models/initial/informed.zip --observe-payload --steps 200000 --envs 4 --duration 20 --shift --near-target-probability 0.5 --reward-version R5 --fine-error 10 --validation-suite mixed --learning-rate 0.00003 --ppo-epochs 5 --ppo-gamma 0.995 --ppo-gae-lambda 0.95 --seed 0 --output runs/ppo_informed_s0
```

`--steps` requests additional training interactions when resuming. PPO rounds
collection to complete rollouts, so 200,000 requested interactions produce
200,704 here. Use the actual counts in `training_summary.json` when reporting
budgets. Keep a separate output directory for every experiment.

The input-expansion helpers preserve the incoming PPO policy when preparing
additional displacement/FineError inputs. Ordinary reproduction from the
supplied prepared policies uses `--resume`; it does not repeat input expansion.

</details>

<details>
<summary>SAC interface examples</summary>

These fresh pilot commands exercise the same hover task, reward and reset
mixture. Their 200,704-step budget does not match the inherited history of the
reported PPO policies. The SAC teammate chooses the final budget and settings.

```shell
python train.py --algorithm sac --trajectory hover --steps 200704 --envs 4 --duration 20 --shift --near-target-probability 0.5 --reward-version R5 --fine-error 10 --validation-suite mixed --seed 0 --output runs/sac_state_only_s0
python train.py --algorithm sac --trajectory hover --steps 200704 --envs 4 --duration 20 --shift --near-target-probability 0.5 --reward-version R5 --fine-error 10 --validation-suite mixed --seed 0 --observe-payload --output runs/sac_informed_s0
```

`--resume` requires a checkpoint from the selected algorithm with a matching
observation layout. SAC supports restoring a matching replay buffer through
`--replay-buffer`. Preserve and record pretraining/replay history. Check older
branch checkpoints with `--check-suite` before running a full comparison.

</details>

## Evaluation

### Inspect one policy

Replace `PATH_TO_MODEL.zip` with an actual checkpoint. This example runs a
shifted 8 g figure-eight flight and the PID reference:

```shell
python evaluate.py --algorithm ppo --model PATH_TO_MODEL.zip --trajectory figure8 --payload-mass 0.008 --duration 20 --gui --plots --output results/ppo_figure8_check
```

Use `--algorithm sac` for SAC, `--no-shift` for a centered payload, and
`--trajectory hover` or `line` for other supported references. Single-flight
diagnostics also accept `--shift-time` and `--payload-shift-mm DX DY DZ`.
`--stochastic --action-seeds 1 2 3` supports action-sampling diagnostics; the
standard benchmark remains deterministic.

### Run the shared reporting suites

The manifest lists one selected checkpoint per algorithm, information variant
and training seed. Paths are relative to the manifest. Copy
`sac_models.template.csv` to `sac_models.csv` and fill the actual paths, selection
counters and seed metadata from the training records. The `FILL_...` entries
intentionally require completion. The optional full release supplies a
`ppo_completed_models.csv` manifest and twenty selected PPO references.

```shell
python evaluate.py --models-manifest sac_models.csv --test-suite benchmarks/hover_52_cases.json --check-suite
python evaluate.py --models-manifest sac_models.csv --test-suite benchmarks/hover_52_cases.json --output results/sac_hover_shared_v1
python evaluate.py --models-manifest sac_models.csv --test-suite benchmarks/figure8_transfer_cases.json --output results/sac_figure8_shared_v1 --save-trajectories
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
These cases measure transfer from hover training in the completed PPO study.

Survival and accurate recovery are separate outcomes. Unready, failed and
unsettled trials stay in the recovery denominator. Missing recovery times are
not zero; remaining inside tolerance can legitimately give zero recovery time.
Figure-eight missing moving-path samples receive a 5 m error contribution.
Blank clipping metrics mean unmeasured. A plotted path's shape alone does not
show whether the drone reaches each reference position at the correct time.
Failure occurs at position error >5 m, or after the initial 0.5 s grace period
at altitude <0.03 m or absolute roll/pitch >1.05 rad. A normal timeout is not
a failure.

## Completed PPO results

Both reporting suites completed: **1,092 hover flights and 42 figure-eight
flights**. All **1,134 flights survived**. Each PPO arm contains ten selected
continuation policies; PID has one reference per physical case.

| Measurement | Uninformed PPO | Informed PPO | PID |
| --- | ---: | ---: | ---: |
| Main centered hover final error, cm | 2.674 | 3.045 | 0.295 |
| Main shifted hover final error, cm | 31.397 | 28.115 | 0.473 |
| Main shifted post-event RMSE, cm | 29.883 | 26.918 | 1.121 |
| Main shifted hover recovery | 1/400 | 4/400 | 40/40 |
| Centered figure-eight moving RMSE, cm | 42.566 | 42.424 | 12.518 |
| Shifted figure-eight moving RMSE, cm | 47.248 | 47.007 | 12.845 |

Displacement input lowers average main shifted-hover endpoint error by **10.45%**.
The mean paired benefit is 3.282 cm, with an approximate 95% interval of
0.631–5.933 cm across the ten continuation pairs. Recovery remains rare, and
the results do not establish a reliable recovery advantage or a clear
figure-eight tracking improvement. All five PPO main successes occur for +Y
shifts of 3 mm. The tuned PID performs substantially better on these cases.

These uncertainty estimates are conditional on the shared trained parent.
Seed 0 was the development pilot, with seeds 1–9 as the subsequent replication.
The reporting grid contains reused common benchmarks. Figure-eight results
describe hover-policy transfer. These results do not establish independent
full-training variability, a universal payload limit or a general algorithm
ranking.

## Outputs

Training records configurations, actual interaction counts, validation scores,
selected checkpoints, periodic checkpoints and the final model. Keep
`training_config.json`, `training_summary.json`, `best/validation.json` and the
selected model together. Best and final models can differ substantially.

Evaluation produces `comparison.csv` and per-flight summaries. Suite runs also
record `suite_run.json`, source/model hashes and frozen input copies.
`--save-trajectories` retains `flight.csv` for every suite flight. Keep failures
and missing recoveries in the results.

<details>
<summary>Earlier SAC branch results and compatibility notes</summary>

The following values are results from the shared `feature/sac-controller` README. 
They use an earlier training/evaluation version and **post-shift RMSE**, including 
dedicated figure-eight training.

Mean ± reported 95% interval over ten seeds, in cm, using the selected best model
of the shift stage:

| Trajectory | Original reward | Precision reward | Precision + fine-error features | PID |
| --- | ---: | ---: | ---: | ---: |
| Hover | 29.8 ± 9.6 | 8.7 ± 3.1 | 3.5 ± 1.1 | 1.8 |
| Line | 27.7 ± 9.3 | 9.3 ± 3.3 | 5.5 ± 4.3 | 1.5 |
| Figure-eight | 39.1 ± 10.2 | 13.3 ± 2.3 | 5.7 ± 1.3 | 10.0 |

The earlier branch reported all 90 flights completed. It also reported that
first-stage best models with both additions scored 2.7, 2.3 and 4.3 cm on hover,
line and figure-eight, respectively, so its later shift-training stage did not
improve those SAC results.

Additional observations retained from that branch:

- With payloads of 4.5–9 g, the branch reported errors within 1 cm of its table
  values and no flight failures. Those payload cases did not choose the flags.
- Fine-error models reached a largest reported figure-eight tilt of 41°,
  compared with 30° without those features and 26° for that PID reference.
- The teammate tried a 256/256 network, gamma 0.999, target entropy -8, a
  decaying learning rate and hover-trim actor initialization with two seeds each,
  without reported gains.
- Removing the broader 0.15 m precision term produced 13.1, 12.3 and 18.7 cm
  on hover, line and figure-eight. The historical two-gain fine-error option
  produced similar errors with one fragile seed.

Historical options and replay-buffer behavior belong to that branch. Current
shared commands use `--reward-version R5`, a single positive `--fine-error` gain,
and the replay options documented by `train.py --help`. Preserve the original
SAC records and settings alongside any new common-protocol evaluation.

</details>

<details>
<summary>Summary of implementation changes</summary>

- Replaced the payload extension with an explicit rigid payload body, finite
  inertia and attachment updates that preserve consistent rigid-body velocity.
- Strengthened PID through target velocity, loaded-weight feedforward and
  explicit attitude/motor limiting.
- Added a shared Gymnasium interface for four independent motor actions,
  PPO/SAC training and common evaluation.
- Centralized physical settings, reward versions, randomized hover scenarios
  and position-plus-speed dwell metrics in `experiment_protocol.py`.
- Added R5 precision shaping, FineError features, direct current-displacement
  inputs and compatible PPO input-expansion helpers.
- Added mixed normal/near-target training resets with standard ground-start
  validation and reporting.
- Added validation-based checkpoint selection, separate algorithm settings,
  actual interaction accounting and saved training/selection metadata.
- Added fixed hover and figure-eight suites, manifest preflight, evaluation
  resumption, source/model fingerprints and optional trajectory saving.
- Completed the ten-pair PPO information comparison and figure-eight transfer
  evaluation, with separate tables, figures and reporting materials.
- Reduced the active team handoff to six runtime modules and the common case
  files while preserving the historical evidence and saved policy assets.

</details>

Built on [gym-pybullet-drones](https://github.com/utiasDSL/gym-pybullet-drones),
PyBullet, Gymnasium and Stable-Baselines3.
