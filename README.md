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

## SAC settings and staged training

SAC uses `SAC_SETTINGS` in `train.py`: learning rate 0.0003, replay
buffer 200,000, 10,000 warm-up steps, batch size 256, discount 0.995,
automatic entropy coefficient, 64/64 network, one update per step.
`--learning-rate` overrides the learning rate.

Same staged recipe as PPO: figure-8 centered, then figure-8 with the
shift at a lower learning rate, resumed from the best first-stage model.

```shell
python train.py --algorithm sac --trajectory figure8 --steps 1000000 --duration 14 --seed 0 --output runs/sac_s0/centered
python train.py --algorithm sac --trajectory figure8 --steps 500000 --duration 14 --shift --learning-rate 0.0001 --seed 0 --resume runs/sac_s0/centered/best/best_model.zip --output runs/sac_s0/shift
python evaluate.py --algorithm sac --model runs/sac_s0/shift/best/best_model.zip --trajectory all --output results/sac_s0
```

- Evaluate `best/best_model.zip`: the final model of a SAC run is
  often much worse.
- Resuming from `final_model.zip` reloads its replay buffer. Resuming
  from `best_model.zip` starts with an empty buffer, filled for
  10,000 steps by flying the loaded policy.

### Optional flags

Both are off by default, recorded in `training_config.json`, leave
`drone_env.py` and `evaluate.py` untouched, and also work for PPO.
Add them to both training commands.

- `--precision-reward`: training-only reward bonus
  `dt * (exp(-(e/0.05)^2) + exp(-(e/0.15)^2) - min(e, 1))`, with `e`
  the position error in metres. The original position term still pays
  84 % at 30 cm from the target.
- `--fine-error 10`: appends `tanh(10 e)` per axis to the network
  input (Stable-Baselines3 `features_extractor_class`). The
  environment scales the error by 1/2, so 5 cm is otherwise an input
  of 0.025. It is stored in the saved model: evaluate with the same
  Python version as training.

### SAC results

Post-shift RMSE in cm (`evaluate.py --trajectory all`), mean ± 95 %
confidence interval over 10 seeds, best model of the shift stage:

| Trajectory | no flag | `--precision-reward` | both flags | PID |
|---|---|---|---|---|
| hover | 29.8 ± 9.6 | 8.7 ± 3.1 | 3.5 ± 1.1 | 1.8 |
| line | 27.7 ± 9.3 | 9.3 ± 3.3 | 5.5 ± 4.3 | 1.5 |
| figure8 | 39.1 ± 10.2 | 13.3 ± 2.3 | 5.7 ± 1.3 | 10.0 |

- All 90 flights complete.
- With payloads of 4.5 to 9 g, not used to choose the flags, the
  flagged models stay within 1 cm of the table and no flight fails.
- `--fine-error` models fly more sharply: largest tilt 41° on
  figure8, 30° without it, 26° for PID (a flight ends at 60°).
- The shift stage does not improve SAC: first-stage best models
  score 2.7, 2.3 and 4.3 cm with both flags.

Tried and not kept: a 256/256 network, discount 0.999, target
entropy -8, a decaying learning rate and a hover-trim actor start
(2 seeds each, no gain); the precision reward without its 0.15 m term
(13.1, 12.3, 18.7 cm); `--fine-error 10,40` (same error, one fragile
seed).
