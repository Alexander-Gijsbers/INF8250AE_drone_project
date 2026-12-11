# PQN implementation verification

The continuous-action PQN integration passes its software and simulator checks.
Its initial full-budget drone pilot did **not** learn successful centered hover.
This delivery is an experimental algorithm implementation, not a validated
drone-controller training recipe.

## Checks run

`python -m pytest tests/test_pqn.py tests/test_pqn_integration.py -q`

Result: **38 passed**, no failures or skipped checks, in 13.45 seconds on the
recorded Linux CPU environment. Coverage includes:

- Hand-computed Q(lambda) targets and vectorized episode boundaries.
- True termination versus time limits, using the terminal observation rather
  than the automatically reset observation for timeout bootstrapping.
- All four state26/state29 and flat/FineError layouts, with bounded motor actions.
- Actor and critic optimizer restoration, action equivalence, local RNG state,
  continuation counters and a preserved exploration-decay horizon.
- A known-optimum continuous-control learning task, including an improvement
  criterion rather than just execution without errors.
- Actual drone training, validation, checkpoint selection and single-flight
  evaluation for informed and uninformed policies.
- Already-offset airborne training starts, with finite learning updates.
- Hover and figure-eight miniature suite execution, source hashing and resume.
- Reproducible noise-injection diagnostics with a fixed action seed.
- Unchanged PPO/SAC default settings and working PPO/SAC training/evaluation paths.
- Explicit rejection of invalid settings and PPO/SAC weights passed as PQN weights.

In the known-optimum task, 8,192 interactions moved the deterministic action from
0.0 to **0.596844**, against an optimum of 0.6. Squared error fell from 0.36 to
0.0000099595. This demonstrates learning on that task, not quadrotor performance.

## Command-line workflow checks

| Workflow | Actual training interactions | Result |
| --- | ---: | --- |
| Fresh state26 centered hover with FineError | 4,096 | Completed; finite updates and validation artifacts |
| Fresh state29 informed recovery with a 50% near-target mixture | 4,096 | Completed; finite updates and nine-case validation artifacts |
| Resume from the state26 final checkpoint | 256 additional; 4,352 global | Completed; optimizer progress and exploration horizon preserved |
| Informed policy figure-eight evaluation against PID | Evaluation only | Completed; telemetry and comparison metrics saved |
| Full 52-case hover and two-case figure-eight plans | Check-only | Both models loaded and all planned case definitions validated |

These short runs check the workflow. Neither information variant established
successful hover. They are not an informed-versus-uninformed performance study.
The full frozen reporting matrices were not executed.

## Bounded centered-hover learning pilot

One additional fresh state26 run used seed 0, R5, FineError gain 10, four
environments, standard ground starts, no shift, and the default `PQN_SETTINGS`.
Requested budget: 200,000. Actual budget after completing rollouts: **200,192**.
Training plus validation took 123.33 seconds. All 3,128 optimizer minibatch updates
completed, with finite final losses.

| Checkpoint | Centered success | Survived full validation flight | Fixed-horizon hover RMSE |
| --- | ---: | ---: | ---: |
| Initial, step 0 | 0 | Yes | 0.95 m |
| Step 50,000 | 0 | No | 5.00 m |
| Step 100,000 | 0 | No | 5.00 m |
| Step 150,000 | 0 | No | 5.00 m |
| Step 200,000 | 0 | No | 5.00 m |
| Final, step 200,192 | 0 | No | 5.00 m |

The 5 m RMSE is the existing missing-flight penalty after an early failure; it
does not mean the drone physically stayed five metres from the target. The final
validation flight failed at approximately 0.508 seconds. The initial controller
stayed near its starting height and did not reach the hover target. Checkpoint
selection therefore retained the step-zero controller. No successful learned
drone controller is supplied or claimed.

This result concerns one seed and this bounded recipe. It does not establish
that PQN cannot solve the task. Do not launch a large information-comparison
batch from these defaults; establish reliable centered hover in a pilot first.

## Scope and environment

Physics, observation construction, rewards, FineError features and both benchmark
JSON files were verified byte for byte against the supplied minimal-runtime
baseline. Only `train.py`, `evaluate.py` and the main README change among existing
files. New files provide PQN, tests, documentation and the reference license.
No commits, branches or pushes were made.

| Component | Tested version |
| --- | --- |
| Python | 3.12.16 |
| PyTorch | 2.15.0+cpu |
| Stable-Baselines3 | 2.9.2 |
| Gymnasium | 1.3.0 |
| PyBullet | 3.2.5 |
| gym-pybullet-drones | 2.2.0 |
| NumPy / pandas | 2.5.5 / 2.3.3 |
| pytest | 9.2.0 |

Simulator source commit: `b160543c917a96d5450980db17d5aab2cc8c49b0`.
PQN reference source commit: `230abac64abb5fb6f2e8fca465c89c9dc3057a43`.

The simulator was installed without resolving dependencies to retain the project's
recorded PyBullet 3.2.5; current upstream metadata declares a newer PyBullet minimum.
The environment record captures this tested combination rather than asserting a
clean dependency lock or exact reproduction of the earlier Windows experiments.
Keep the team's working environment. Tests were headless on Linux; Windows GUI
operation and task-level statistical performance were not established here.

The delivery bundle includes the test result XML, command-line logs, version
record, known-optimum result and pilot validation/configuration/summary files.
Test checkpoints are not included in the source patch.
