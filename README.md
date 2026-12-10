# Drone payload control

Quadrotor simulation with a payload attachment shift, a PID baseline,
and shared training/evaluation entry points for PPO and SAC.

## Setup

Python 3.12 is used. For a new environment:

```shell
conda env create -f environment.yml
conda activate rl-drone-control
python -m pip install --no-deps git+https://github.com/utiasDSL/gym-pybullet-drones.git
```

The environment selects OpenBLAS to address the OpenMP runtime conflict
encountered with Conda MKL and pip-installed PyTorch on Windows.

## Files

- `PID_delta_CoG.py`: payload physics and PID baseline.
- `drone_env.py`: Gymnasium environment.
- `train.py`: PPO/SAC training entry point.
- `evaluate.py`: evaluates a saved policy against PID.

## Example PPO training

```shell
python train.py --algorithm ppo --trajectory figure8 --steps 1000000 --duration 14 --shift --seed 0 --output runs/ppo_figure8
```

## Evaluation

Replace `PATH_TO_MODEL.zip` with the saved model's actual path.

```shell
python evaluate.py --algorithm ppo --model PATH_TO_MODEL.zip --trajectory figure8 --duration 14 --gui --plots --output results/ppo_figure8
```

Add `--no-shift` to evaluate with the payload remaining centered.

Training uses `--shift` to enable the payload shift.
Evaluation enables it by default; `--no-shift` disables it.

## Generated files

`runs/` and `results/` are excluded from Git.
Trained models are shared separately; this source commit does not include one.

PPO evaluation has run successfully on Windows. Initial PPO results
showed larger tracking errors than the improved PID baseline.
SAC training and evaluation have run successfully on macOS;
results are in the SAC section below.

## PPO settings and resumed training

Current PPO defaults use a learning rate of 0.0001 and
10 optimization epochs per rollout. These apply to both fresh
and resumed training.

Override them using:
- `--learning-rate`: optimizer learning rate.
- `--ppo-epochs`: PPO optimization epochs per rollout.

When using `--resume`, the selected learning rate and PPO epoch
count are applied to the loaded model. Other settings, including
the network architecture, are retained from the checkpoint.

`--steps` requests additional training steps when resuming;
collection may round this up to complete a rollout.

Each run writes `training_config.json`, recording the requested
configuration and effective model settings.

Use a separate output directory for each experiment to preserve
its configuration and results.

## SAC settings and training

SAC uses `SAC_SETTINGS` in `train.py`: learning rate 0.0003, replay
buffer 200,000, 10,000 warm-up steps, batch size 256, discount 0.995,
automatic entropy coefficient, 64/64 network, one update per step.
The algorithm is Stable-Baselines3 SAC, unchanged.

SAC is trained on figure-8 with the payload centered and evaluated
on all trajectories with the shift:

```shell
python train.py --algorithm sac --trajectory figure8 --steps 1000000 --duration 14 --precision-reward --fine-error 10 --seed 10 --output runs/sac_s10
python evaluate.py --algorithm sac --model runs/sac_s10/best/best_model.zip --trajectory all --output results/sac_s10
```

Evaluate `best/best_model.zip`: the final model of a SAC run is often
much worse.

### Precision reward (optional)

`--precision-reward` adds a training-only reward bonus
`dt * (exp(-(e/0.05)^2) + exp(-(e/0.15)^2) - min(e, 1))`, with `e`
the position error in metres. The original position term still pays
84 % at 30 cm from the target. It is off by default, recorded in
`training_config.json`, leaves `drone_env.py` and `evaluate.py`
untouched, and also works for PPO.

### Rescaled error input (optional)

`--fine-error 10` gives the network three extra inputs, `tanh(10 * e)`
for each axis of the position error `e` in metres. The observation
divides this error by 2, so a few centimetres are otherwise a very
small number. It adds no information and is computed inside the saved
model (a Stable-Baselines3 features extractor), so `drone_env.py` and
`evaluate.py` are untouched and the SAC learning rule and settings are
unchanged. It is off by default, recorded in `training_config.json`,
for new models only, and also works for PPO.

### Random shifts and informed controller (optional)

`--random-shift 40` gives every training flight a payload shift of 0 to
40 mm in a random direction, at a random moment between 0.5 and 10.5 s,
and picks `best_model.zip` on four fixed flights with a shift.
`--payload-obs` adds the package displacement to the observation
(3 numbers, 29 inputs in total). Both act after each reset, so
`drone_env.py` is untouched; both are off by default. A model trained
with `--payload-obs` is evaluated with `evaluate_informed.py`, which
takes the same arguments as `evaluate.py`; without that option the
model is evaluated with `evaluate.py` as usual.

```shell
python train.py --algorithm sac --trajectory figure8 --steps 1000000 --duration 14 --precision-reward --fine-error 10 --random-shift 40 --payload-obs --seed 10 --output runs/sac_inf_s10
python evaluate_informed.py --algorithm sac --model runs/sac_inf_s10/best/best_model.zip --trajectory all --output results/sac_inf_s10
```

### SAC results

Post-shift RMSE in cm (`evaluate.py --trajectory all`, 7.5 mm shift),
mean ± 95 % confidence interval over seeds 10 to 19:

| Trajectory | team reward | `--precision-reward` | + `--fine-error 10` | PID |
|---|---|---|---|---|
| hover | 21.3 ± 7.3 | 5.5 ± 2.1 | 2.0 ± 0.9 | 1.8 |
| line | 34.0 ± 37.5 | 5.6 ± 2.0 | 2.6 ± 1.0 | 1.5 |
| figure8 | 32.6 ± 9.7 | 10.6 ± 2.7 | 4.4 ± 1.0 | 10.0 |
| failed flights | 1 of 30 | 0 of 30 | 0 of 30 | 0 |

- These models never saw the shift in training.
- Means are over completed flights. With its failed flight scored up to
  the failure, the team reward gives 43.4 ± 25.9 cm on the figure-8.
- `--fine-error 10` without `--precision-reward` (seeds 10 to 19):
  15.8 / 17.6 / 19.9 cm, no failed flight. The reward is the essential
  change.
- Both options were chosen on seeds 0 to 9, which gave 30.9 / 32.6 /
  40.0, then 6.9 / 7.0 / 11.4, then 2.7 / 2.3 / 4.3 cm, with one failed
  flight of 30 for the last (seed 1, when the figure-8 ends). Seeds 10
  to 19 were trained afterwards with nothing changed.
- With both options, all 10 seeds are below the PID on figure-8.
- Payloads of 4.5 to 9 g: within 1 cm of the table, no failed flight.
- Shifts of 15 to 40 mm (set at evaluation time): no failed flight with
  `--precision-reward` alone; with both options, 1 and 2 of 10 figure-8
  flights fail at 30 and 40 mm. The PID as tuned fails from 15 mm.
- Figure-8 flown in 6 or 5 s instead of 8 s: 4 and 5 of 10 flights fail
  with both options; the PID completes them.
- Shift in 8 directions and at 4 other moments, 7.5 and 30 mm: no failed
  flight and no change at 7.5 mm. At 30 mm, hover and line never fail
  with both options and 12 of 120 figure-8 flights fail; with
  `--precision-reward` alone, 5 of 240 flights fail in the direction test.
- Without the shift, the same models and the PID score within 0.5 cm of
  the table: at 7.5 mm the test mostly measures tracking accuracy.
- Team's random scenarios (`randomize_scenario`, scenario seeds 0 to 49):
  1.9 / 2.6 / 4.7 cm with both options, 1 failed flight of 1500; PID
  1.4 / 1.8 / 10.1 cm, 1 failed flight of 150.
- Shifts of 50 and 60 mm: hover and line still complete with either
  option; with both options, 4 and 8 of 10 figure-8 flights fail.
- The PID's failures with larger shifts come from its correction limit
  (6000): with 12000 it completes 15 mm, with 24000 every shift up to
  50 mm, and with 48000 or no limit every shift up to 60 mm, on the three
  trajectories (`pid_limit` in `test_case.py`). Against that PID, SAC
  with both options is less disturbed on hover and line (2.5 and 3.1 cm
  against 5.7 and 6.1 cm at 40 mm); on figure-8 it loses the flights
  above while the PID completes them all.
- `--random-shift 40` added (blind, seeds 10 to 19): 2.0 / 2.2 / 4.5 cm,
  no failed flight. Figure-8 flights with shifts of 30 to 60 mm: 27 of 260
  fail, against 74 without it. Random scenarios: 1.7 / 2.2 / 4.8 cm,
  no failed flight of 1500.
- `--random-shift 40 --payload-obs` (informed): 7.4 / 9.5 / 13.2 cm,
  2 failed flights of 30, and 232 of the same 260 fail. With its extra
  input held at zero the same models fly normally: the policy over-reacts
  to the displacement. A 5 times smaller input scale (seeds 0 to 9,
  exploratory) reduces the harm but stays behind the blind version.
  Not recommended as is.
- Caveats: `best_model.zip` is picked on the figure-8 test flight without
  the shift (13 of 50 later checkpoints fail that test); in 2 to 4 of the
  10 models the motor commands jump from one step to the next.

Tried and not kept: a second input gain (`--fine-error 10,40`, similar
results); a second stage with the shift (500k steps,
learning rate 0.0001, resumed from the best model) gave 8.7, 9.3 and
13.3 cm; a 256/256 network, discount 0.999, target entropy -8, a
decaying learning rate and a hover-trim actor start (2 seeds each, no
gain); the precision reward without its 0.15 m term. Apart from the
second input gain, these used one-off variants of the code that are not
kept in this repository.

### Checking the SAC results

`sac_models/` holds the 60 trained models behind the numbers above. A
file is named `<version>_s<seed>.zip`: it is the `best/best_model.zip`
of one run of the training command above (figure-8, 1,000,000 steps,
seeds 10 to 19) with the flags of its version:

| Version | Training flags | Evaluate with |
|---|---|---|
| `team` | none (team reward) | `evaluate.py` |
| `input_only` | `--fine-error 10` | `evaluate.py` |
| `precision` | `--precision-reward` | `evaluate.py` |
| `reported` | `--precision-reward --fine-error 10` | `evaluate.py` |
| `random_shift` | `--precision-reward --fine-error 10 --random-shift 40` | `evaluate.py` |
| `informed` | `--precision-reward --fine-error 10 --random-shift 40 --payload-obs` | `evaluate_informed.py` |

`reported` is the last column of the table above; `random_shift` and
`informed` are the blind and informed versions of the last bullets.

```shell
python evaluate.py --algorithm sac --model sac_models/reported_s10.zip --trajectory all --output results/check_reported_s10
python evaluate_informed.py --algorithm sac --model sac_models/informed_s10.zip --trajectory all --output results/check_informed_s10
```

Each command writes `comparison.csv` in its output folder; its
`post_break_rmse` column (in metres) is the number to compare with
`sac_models/expected.csv` (in cm), which lists every file with its
flags, its script and its three errors. A failed flight is scored up to
the failure (the 13.2 cm of the informed version leaves its two failed
flights out). Values may differ slightly on another machine.

`test_case.py` reruns the tests with another shift size, direction,
moment or payload mass, for SAC and the PID. `sac_models/test_cases.json`
lists them and the header of the script explains each key:

```shell
python test_case.py sac_models/reported_s10.zip results/tests_reported_s10 sac_models/test_cases.json
```

### Reproducing the SAC and PID results of the report

Every SAC and PID result of the report comes from flights that this
repository flies again:

```shell
python sac_tests/run_tests.py --jobs 8
python sac_tests/tables.py --compare sac_tests/reference_flights.csv
```

`run_tests.py` flies the models of `sac_models/` on the case lists of
`sac_tests/` with `test_case.py`; `--versions`, `--seeds` and `--lists`
restrict the run, and finished cases are skipped. `tables.py` writes one
row per flight to `results/sac_report/flights.csv`, prints the tables and
lists any flight that differs from `reference_flights.csv`, the flights
behind the report. The whole plan is 5,303 cases, about one hour with
12 jobs on a recent laptop.

| Result | Case list | Models |
|---|---|---|
| Standard test, same flights without the shift, tilt, motor commands | `cases_main.json` | all six versions |
| Shift size, direction and moment | `cases_main.json` | `reported`, `precision`, `random_shift`, `informed` |
| Package mass, faster paths | `cases_main.json` | `reported`, `precision` |
| Team's 50 random scenarios | `cases_scenarios.json` | the same four |
| Team hover benchmark | `cases_benchmark.json` | `reported`, `random_shift`, `informed` |
| Informed input held at zero | `cases_diagnostic.json` | `informed` |
| PID correction limit | `cases_pid_limit.json` | PID only |

`cases_scenarios.json` holds the 50 scenarios drawn by
`randomize_scenario` (PID author's commit 989e5c9, seeds 0 to 49) with
their exact values. `cases_benchmark.json` holds the hover and figure-8
cases of the team benchmark (`feature/ppo-controller`).

Three results depend on the training runs and are reproduced by training
again with the commands above; our values are in `sac_tests/`:

- learning curves: `runs/<name>/evaluation/evaluations.npz`
  (`reference_training_scores.csv`);
- checkpoints: `evaluate.py` on each file of `runs/<name>/checkpoints/`
  (`reference_checkpoints.csv`);
- development seeds: the same commands with `--seed 0` to `9`
  (`reference_development.csv`).

On another machine the same seed gives a slightly different model, so
the means over ten seeds are what should match, not each run.
