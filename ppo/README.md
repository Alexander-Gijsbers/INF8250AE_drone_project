# PPO: information comparison

PPO controllers for hover recovery, with and without direct payload-displacement
inputs. `ppo.ipynb` runs the commands of this README. Training and evaluation use
`common/train.py` and `common/evaluate.py` (see `common/README.md`).

| Folder | Content |
| --- | --- |
| `models/initial/` | The two prepared starting policies (`state_only.zip`, `informed.zip`) and `original_preparation.json` |
| `models/selected/` | The selected policy of each of the 20 reported continuations (`ppo_<variant>_s<seed>.zip`) |

## Training

The completed comparison starts from a learned **2,800,000-step parent**. Each
continuation collects **200,704 additional interactions**. Ten matched
continuation seeds share that parent; they are not independent complete training
runs. A separate fresh-training attempt failed to establish reliable hover and
remains a different experiment.

The reported continuations use reward R5, `--fine-error 10`, learning rate
`0.00003`, five epochs, rollout length 1,024 per environment, four environments,
batch size 256, gamma 0.995 and GAE lambda 0.95. From the project folder, seed 0:

```shell
python common/train.py --algorithm ppo --trajectory hover --resume ppo/models/initial/state_only.zip --steps 200000 --envs 4 --duration 20 --shift --near-target-probability 0.5 --reward-version R5 --fine-error 10 --validation-suite mixed --learning-rate 0.00003 --ppo-epochs 5 --ppo-gamma 0.995 --ppo-gae-lambda 0.95 --seed 0 --output runs/ppo/ppo_state_only_s0
python common/train.py --algorithm ppo --trajectory hover --resume ppo/models/initial/informed.zip --observe-payload --steps 200000 --envs 4 --duration 20 --shift --near-target-probability 0.5 --reward-version R5 --fine-error 10 --validation-suite mixed --learning-rate 0.00003 --ppo-epochs 5 --ppo-gamma 0.995 --ppo-gae-lambda 0.95 --seed 0 --output runs/ppo/ppo_informed_s0
```

`--steps` requests additional training interactions when resuming. PPO rounds
collection to complete rollouts, so 200,000 requested interactions produce
200,704 here. Use the actual counts in `training_summary.json` when reporting
budgets. Keep a separate output directory for every experiment.

The input-expansion helpers of `train.py` (`--expand-payload-inputs`,
`--expand-fine-error-inputs`) preserve the incoming PPO policy when preparing
additional displacement/FineError inputs. Ordinary reproduction from the supplied
prepared policies uses `--resume`; it does not repeat input expansion.

## Evaluation

Inspect one policy against the PID:

```shell
python common/evaluate.py --algorithm ppo --model ppo/models/selected/ppo_informed_s0.zip --trajectory figure8 --payload-mass 0.008 --duration 20 --plots --output results/ppo/figure8_check
```

## Completed results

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
0.631-5.933 cm across the ten continuation pairs. Recovery remains rare, and
the results do not establish a reliable recovery advantage or a clear
figure-eight tracking improvement. All five PPO main successes occur for +Y
shifts of 3 mm. The tuned PID performs substantially better on these cases.

These uncertainty estimates are conditional on the shared trained parent.
Seed 0 was the development pilot, with seeds 1-9 as the subsequent replication.
The reporting grid contains reused common benchmarks. Figure-eight results
describe hover-policy transfer. These results do not establish independent
full-training variability, a universal payload limit or a general algorithm
ranking.
