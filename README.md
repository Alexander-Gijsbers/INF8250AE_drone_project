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
SAC training and performance require separate validation.