# Drone payload control

INF8250AE reinforcement-learning project: control a quadrotor carrying a payload
whose attachment position can shift during flight. Three learned controllers (PPO,
SAC and continuous PQN) are compared with an improved PID baseline in the same
PyBullet simulation.

## Layout

```text
common/      shared code: physics and PID, environment, trainer, evaluator, PQN algorithm
  benchmarks/   fixed test cases shared by the algorithms
ppo/         ppo.ipynb, README.md, models/ (parent and selected policies)
sac/         sac.ipynb, README.md, code/ (SAC trainer and evaluators), models/, tests/
pqn/         pqn.ipynb, README.md, code/ (run tools), tests/, pilots/ (development records)
runs/        training runs, one subfolder per algorithm (ppo/, sac/, pqn/)
results/     evaluation flights and tables, one subfolder per algorithm
licenses/    license of the PQN reference implementation
```

Each algorithm folder is self-contained apart from `common/`: `ppo/`, `sac/` or
`pqn/` can be left out without affecting the other two. `runs/` and `results/`
start empty and are ignored by Git.

| Algorithm | Notebook | Trains with | Evaluates with |
| --- | --- | --- | --- |
| PPO | `ppo/ppo.ipynb` | `common/train.py` | `common/evaluate.py` |
| PQN | `pqn/pqn.ipynb` | `common/train.py` | `common/evaluate.py` |
| SAC | `sac/sac.ipynb` | `sac/code/train.py` | `sac/code/evaluate.py`, `sac/code/evaluate_informed.py` |

SAC keeps the trainer and evaluator its policies were trained with (an earlier
version of the shared environment); it uses the shared physics and PID from
`common/`. Details are in each algorithm's README.

## Setup

Use **Python 3.12**: the saved SAC policies do not load under Python 3.13.

```shell
conda env create -f environment.yml
conda activate rl-drone-control
python -m pip install --no-deps git+https://github.com/utiasDSL/gym-pybullet-drones.git
```

The environment selects OpenBLAS to avoid the OpenMP conflict between Conda MKL
and pip-installed PyTorch on Windows. The recorded reference versions include
Python 3.12.16, gym-pybullet-drones 2.2.0, PyBullet 3.2.5, Gymnasium 1.3.0 and
Stable-Baselines3 2.9.2.

## Running

Open each notebook from its own folder. The PPO and SAC notebooks run the commands
of their README. The PQN notebook skips finished runs and caches every flight, so
running it again only redraws the results.

On the command line, run the scripts from the project folder and write outputs to
the algorithm's subfolders, for example:

```shell
python common/train.py --algorithm ppo --help
python common/evaluate.py --algorithm pqn --model runs/pqn/RUN/best/best_model.zip --trajectory figure8 --output results/pqn/RUN_figure8
python sac/code/evaluate.py --algorithm sac --model sac/models/reported_s10.zip --trajectory all --output results/sac/check_reported_s10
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

The shared code is described in `common/README.md`.
