"""Evaluate PPO/SAC/PQN against PID, individually or on a frozen final test suite."""

import argparse
import csv
import hashlib
import importlib.metadata
import re
import sys
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from stable_baselines3 import PPO, SAC
from pqn import PQN

from drone_env import DronePayloadEnv
from experiment_protocol import (
    PROTOCOL_VERSION,
    EVALUATION_DURATION_S,
    CONTROL_HZ,
    PHYSICS_HZ,
    INITIAL_XYZ_M,
    INITIAL_RPY_RAD,
    POSITION_TOL_M,
    SPEED_TOL_M_S,
    DWELL_S,
    hover_recovery_metrics,
    REWARD_VERSIONS,
    reward_configuration,
    observation_configuration,
    observe_payload_from_shape,
    MAX_POSITION_ERROR_M,
)
from gym_pybullet_drones.utils.utils import sync
from PID_delta_CoG import (
    PayloadPIDControl,
    DroneModel,
    get_trajectory_point,
    get_trajectory_velocity,
    compute_benchmark_metrics,
    TAKEOFF_TIME,
    FLIGHT_DURATION,
)


FIGURE8_SUITE_VERSION = "figure8_transfer_reference_v1"


def figure8_tracking_configuration():
    return dict(
        version="moving_path_missing5m_v1",
        primary_metric="moving_tracking_rmse_m",
        moving_interval_s=[TAKEOFF_TIME, TAKEOFF_TIME + FLIGHT_DURATION],
        end_exclusive=True,
        missing_sample_error_m=MAX_POSITION_ERROR_M,
    )


def figure8_tracking_metrics(df, control_hz=CONTROL_HZ):
    """Score the entire moving path, including unobserved samples after failure."""
    first = int(np.ceil(TAKEOFF_TIME * control_hz - 1e-9))
    last = int(np.ceil((TAKEOFF_TIME + FLIGHT_DURATION) * control_hz - 1e-9))
    expected = last - first
    ticks = np.rint(df["time"].to_numpy() * control_hz).astype(int)
    mask = (ticks >= first) & (ticks < last)
    observed_ticks = ticks[mask]
    observed = len(observed_ticks)
    if (
        expected <= 0
        or len(np.unique(observed_ticks)) != observed
        or observed > expected
    ):
        raise ValueError("Moving-path samples must have distinct control ticks")
    error = (
        df.loc[mask, ["x", "y", "z"]].to_numpy()
        - df.loc[mask, ["target_x", "target_y", "target_z"]].to_numpy()
    )
    missing = expected - observed
    rmse = np.sqrt(
        (float(np.sum(error**2)) + missing * MAX_POSITION_ERROR_M**2) / expected
    )
    return dict(
        moving_tracking_rmse_m=float(rmse),
        tracking_metric_version=figure8_tracking_configuration()["version"],
        moving_interval_s=[TAKEOFF_TIME, TAKEOFF_TIME + FLIGHT_DURATION],
        moving_path_expected_samples=expected,
        moving_path_observed_samples=observed,
        moving_path_missing_samples=missing,
        moving_path_complete=missing == 0,
    )


def plot_flight(df, destination, controller, trajectory):
    fig = plt.figure(figsize=(12, 7))
    ax = fig.add_subplot(2, 2, 1, projection="3d")
    ax.plot(df.target_x, df.target_y, df.target_z, "g--", label="Reference")
    ax.plot(df.x, df.y, df.z, "b-", label=controller.upper())
    ax.set(xlabel="X [m]", ylabel="Y [m]", zlabel="Z [m]")
    ax.legend()
    for index, axis in enumerate(["x", "y", "z"], start=2):
        ax = fig.add_subplot(2, 2, index)
        ax.plot(df.time, df["target_" + axis], "g--", label="Reference")
        ax.plot(df.time, df[axis], "b-", label=controller.upper())
        if df.shift_time.notna().any():
            ax.axvline(df.shift_time.dropna().iloc[0], color="orange", linestyle=":")
        ax.set(xlabel="Time [s]", ylabel=axis.upper() + " [m]")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(controller.upper() + " — " + trajectory)
    fig.tight_layout()
    fig.savefig(destination / "flight.png", dpi=150)
    plt.show()
    plt.close(fig)


def write_json(path, value):
    """Publish a completed JSON result atomically, including on Windows."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def _evaluate_flight(
    model,
    model_path,
    output,
    task,
    duration,
    shift,
    gui,
    payload_mass,
    seed,
    plots,
    name,
    shift_time,
    payload_displacement,
    reward_version,
    observe_payload,
    deterministic=True,
    action_seed=None,
    metadata=None,
    save_trajectory=True,
    verbose=True,
):
    """Shared flight and metrics implementation for single cases and suites."""
    action_mode = (
        ("deterministic" if deterministic else "stochastic") if name != "pid" else "pid"
    )
    run_action_seed = action_seed if name != "pid" and not deterministic else None
    env = DronePayloadEnv(
        trajectory=task,
        training=False,
        duration=duration,
        shift=shift,
        payload_mass=payload_mass,
        shift_time=shift_time,
        payload_displacement=payload_displacement,
        reward_version=reward_version,
        observe_payload=observe_payload if name != "pid" else False,
        render_mode="human" if gui else None,
    )
    rows = []
    try:
        obs, info = env.reset(seed=seed)
        if name != "pid" and not deterministic:
            # The loaded policy runs on CPU. Seed Torch's policy sampling
            # independently of the environment's NumPy/Gymnasium RNG.
            torch.manual_seed(run_action_seed)
            if name == "pqn":
                model.set_action_seed(run_action_seed)
            print(
                f"Policy actions: stochastic | environment seed={seed}"
                f" | action seed={run_action_seed}",
                flush=True,
            )
        pid = PayloadPIDControl(drone_model=DroneModel.CF2X)
        pid.GRAVITY = env.plant.total_mass * env.plant.G
        start_time = time.time()
        while True:
            t = env.steps * env.dt
            if name != "pid":
                action, _ = model.predict(obs, deterministic=deterministic)
            else:
                target, _ = get_trajectory_point(task, t)
                rpm, _, _ = pid.computeControlFromState(
                    env.dt,
                    env.state,
                    target_pos=target,
                    target_vel=get_trajectory_velocity(task, t),
                )
                action = env.rpm_to_action(rpm)
            rpm = env.action_to_rpm(action)
            obs, reward, terminated, truncated, info = env.step(action)
            s = info["state"]
            target = info["target"]
            rows.append(
                dict(
                    time=info["time"],
                    x=s[0],
                    y=s[1],
                    z=s[2],
                    target_x=target[0],
                    target_y=target[1],
                    target_z=target[2],
                    vx=s[10],
                    vy=s[11],
                    vz=s[12],
                    roll=s[7],
                    pitch=s[8],
                    yaw=s[9],
                    rpm_0=rpm[0],
                    rpm_1=rpm[1],
                    rpm_2=rpm[2],
                    rpm_3=rpm[3],
                    payload_mass=env.plant.payload_mass,
                    total_mass=env.plant.total_mass,
                    cog_x=env.plant.local_cog[0],
                    cog_y=env.plant.local_cog[1],
                    cog_z=env.plant.local_cog[2],
                    arms_broken=info["arms_broken"],
                    shift_time=env.actual_shift_time if info["arms_broken"] else None,
                    controller=name,
                    reward=reward,
                    policy_action_mode=action_mode,
                    action_seed=run_action_seed,
                )
            )
            if gui:
                sync(env.steps - 1, start_time, env.dt)
            if terminated or truncated:
                break
    finally:
        env.close()
    df = pd.DataFrame(rows)
    error = np.linalg.norm(
        df[["x", "y", "z"]].values - df[["target_x", "target_y", "target_z"]].values,
        axis=1,
    )
    speed = np.linalg.norm(df[["vx", "vy", "vz"]].values, axis=1)
    dwell = int(np.ceil(DWELL_S * CONTROL_HZ - 1e-9)) + 1
    path_finished = bool(get_trajectory_point(task, float(df.time.iloc[-1]))[1])
    settled = (
        not info["failed"]
        and path_finished
        and len(df) >= dwell
        and bool(
            np.all(error[-dwell:] < POSITION_TOL_M)
            and np.all(speed[-dwell:] < SPEED_TOL_M_S)
        )
    )
    summary = dict(
        controller=name,
        trajectory=task,
        seed=seed,
        shift=shift,
        policy_action_mode=action_mode,
        action_seed=run_action_seed,
        payload_mass_kg=payload_mass,
        duration_s=float(df.time.iloc[-1]),
        failed=info["failed"],
        final_settled=settled,
        final_error_m=float(error[-1]),
        **compute_benchmark_metrics(df),
    )
    summary.update(
        protocol_version=PROTOCOL_VERSION,
        reward_version=reward_version,
        reward_configuration=reward_configuration(reward_version),
        **observation_configuration(observe_payload if name != "pid" else False),
        model_path=str(model_path) if name != "pid" else None,
        requested_duration_s=float(duration),
        control_hz=CONTROL_HZ,
        physics_hz=PHYSICS_HZ,
        initial_xyz_m=list(INITIAL_XYZ_M),
        initial_rpy_rad=list(INITIAL_RPY_RAD),
        position_tolerance_m=POSITION_TOL_M,
        speed_tolerance_m_s=SPEED_TOL_M_S,
        dwell_s=DWELL_S,
        scheduled_shift_time_s=float(env.shift_time),
        actual_shift_time_s=env.actual_shift_time,
        payload_displacement_m=env.payload_displacement.tolist(),
        shift_occurred=env.actual_shift_time is not None,
        ready_before_shift=None,
        survived=bool(not info["failed"] and df.time.iloc[-1] >= duration - 1e-9),
        recovered=None,
        recovery_metric_version="position_only_dwell_legacy",
    )
    if task == "hover":
        # Retain the old value under an explicit name for traceability.
        summary["position_only_recovery_time_s"] = summary["recovery_time_s"]
        summary.update(
            hover_recovery_metrics(
                df,
                actual_shift_time=env.actual_shift_time,
                duration_s=duration,
                failed=info["failed"],
                control_hz=env.control_hz,
            )
        )
    elif task == "figure8":
        summary.update(figure8_tracking_metrics(df, env.control_hz))
        summary.update(
            final_speed_m_s=float(speed[-1]),
            final_window_max_error_m=float(np.max(error[-dwell:])),
            final_window_max_speed_m_s=float(np.max(speed[-dwell:])),
            position_only_recovery_time_s=summary["recovery_time_s"],
        )
    summary = {
        k: None if isinstance(v, float) and not np.isfinite(v) else v
        for k, v in summary.items()
    }
    if metadata:
        summary.update(metadata)
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    if save_trajectory:
        df.to_csv(destination / "flight.csv", index=False)
    write_json(destination / "summary.json", summary)
    if verbose:
        print(json.dumps(summary), flush=True)
    if plots:
        plot_flight(df, destination, name, task)
    return summary


def evaluate(
    model_path,
    output,
    trajectory="all",
    duration=EVALUATION_DURATION_S,
    shift=True,
    gui=False,
    payload_mass=0.0065,
    seed=10000,
    plots=False,
    algorithm="ppo",
    shift_time=None,
    payload_displacement=None,
    reward_version=None,
    deterministic=True,
    action_seed=None,
):
    torch.set_num_threads(1)
    if algorithm not in ("ppo", "sac", "pqn"):
        raise ValueError("algorithm must be ppo, sac or pqn")
    if deterministic and action_seed is not None:
        raise ValueError("action_seed applies only to stochastic evaluation")
    if not deterministic:
        action_seed = seed if action_seed is None else action_seed
        if not isinstance(action_seed, (int, np.integer)) or action_seed < 0:
            raise ValueError("action_seed must be a nonnegative integer")
        action_seed = int(action_seed)
    algorithm_class = {"ppo": PPO, "sac": SAC, "pqn": PQN}[algorithm]
    model = algorithm_class.load(model_path, device="cpu")
    if not deterministic and getattr(model, "use_sde", False):
        raise ValueError(
            "This diagnostic supports Gaussian action sampling without gSDE"
        )
    # Infer the actual saved network layout; older 26-input checkpoints work too.
    observe_payload = observe_payload_from_shape(model.observation_space.shape)
    saved_mode = getattr(model, "experiment_observe_payload", observe_payload)
    if bool(saved_mode) != observe_payload:
        raise ValueError(
            "Saved observation metadata disagrees with the model input shape"
        )
    if reward_version is None:
        reward_version = getattr(model, "experiment_reward_version", "R1")
    reward_configuration(reward_version)
    tasks = ["hover", "line", "figure8"] if trajectory == "all" else [trajectory]
    summaries = []
    for task in tasks:
        for name in [algorithm, "pid"]:
            summaries.append(
                _evaluate_flight(
                    model=model,
                    model_path=model_path,
                    output=Path(output) / name / task,
                    task=task,
                    duration=duration,
                    shift=shift,
                    gui=gui,
                    payload_mass=payload_mass,
                    seed=seed,
                    plots=plots,
                    name=name,
                    shift_time=shift_time,
                    payload_displacement=payload_displacement,
                    reward_version=reward_version,
                    observe_payload=observe_payload,
                    deterministic=deterministic,
                    action_seed=action_seed,
                )
            )
    pd.DataFrame(summaries).to_csv(Path(output) / "comparison.csv", index=False)
    return summaries


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_suite_plan(manifest_path, suite_path):
    """Check every case and checkpoint path before starting any simulation."""
    manifest_path, suite_path = (
        Path(manifest_path).resolve(),
        Path(suite_path).resolve(),
    )
    suite = json.loads(suite_path.read_text(encoding="utf-8-sig"))
    if suite.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError("Suite protocol_version does not match experiment_protocol.py")
    settings = suite["settings"]
    fixed_settings = dict(
        duration=EVALUATION_DURATION_S,
        deterministic=True,
        control_hz=CONTROL_HZ,
        physics_hz=PHYSICS_HZ,
        initial_xyz_m=list(INITIAL_XYZ_M),
        initial_rpy_rad=list(INITIAL_RPY_RAD),
        position_tolerance_m=POSITION_TOL_M,
        speed_tolerance_m_s=SPEED_TOL_M_S,
        dwell_s=DWELL_S,
    )
    for key, expected in fixed_settings.items():
        if settings.get(key) != expected:
            raise ValueError(f"Suite {key} must match the frozen protocol: {expected}")
    if type(settings.get("seed")) is not int or settings["seed"] < 0:
        raise ValueError("Suite environment seed must be a nonnegative integer")
    cases = suite["cases"]
    if not isinstance(cases, list) or not cases:
        raise ValueError("Suite must contain at least one case")
    trajectories = {case.get("trajectory") for case in cases}
    if len(trajectories) != 1 or not trajectories <= {"hover", "figure8"}:
        raise ValueError("A suite must contain only hover cases or only figure8 cases")
    is_figure8 = trajectories == {"figure8"}
    if is_figure8:
        if suite.get("suite_version") != FIGURE8_SUITE_VERSION:
            raise ValueError(
                "Figure-eight suites require an explicit transfer-suite version"
            )
        if suite.get("tracking_metrics") != figure8_tracking_configuration():
            raise ValueError(
                "Figure-eight tracking metric must match the full moving-path definition"
            )
    identifiers = set()
    safe_name = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
    for case in cases:
        case_id = case.get("case_id", "")
        if (
            not isinstance(case_id, str)
            or not safe_name.fullmatch(case_id)
            or case_id in identifiers
        ):
            raise ValueError(f"Invalid or duplicate case_id: {case_id!r}")
        identifiers.add(case_id)
        allowed_splits = (
            ("figure8_transfer_reference",)
            if is_figure8
            else ("main_final", "mass_robustness", "known_legacy_reference")
        )
        if case.get("split") not in allowed_splits:
            raise ValueError(f"Invalid case split: {case_id}")
        mass = case["payload_mass"]
        if (
            isinstance(mass, bool)
            or not isinstance(mass, (int, float))
            or not np.isfinite(mass)
            or mass < 0
        ):
            raise ValueError(f"Invalid payload mass: {case_id}")
        displacement = np.asarray(case["payload_displacement"], dtype=float)
        if displacement.shape != (3,) or not np.all(np.isfinite(displacement)):
            raise ValueError(f"Invalid payload displacement: {case_id}")
        if type(case.get("shift")) is not bool:
            raise ValueError(f"shift must be a boolean: {case_id}")
        if case["shift"]:
            shift_time = case["shift_time"]
            if (
                isinstance(shift_time, bool)
                or not isinstance(shift_time, (int, float))
                or not np.isfinite(shift_time)
                or not DWELL_S < shift_time < settings["duration"] - DWELL_S
                or not np.any(displacement)
            ):
                raise ValueError(f"Invalid shift time or displacement: {case_id}")
        elif case.get("shift_time") is not None or np.any(displacement):
            raise ValueError(
                f"Centered cases require no shift time and zero displacement: {case_id}"
            )
        for flag in (
            "known_development_reference",
            "horizontal_magnitude_outside_training_range",
        ):
            if type(case.get(flag, False)) is not bool:
                raise ValueError(f"{flag} must be a boolean: {case_id}")

    with manifest_path.open(newline="", encoding="utf-8-sig") as file:
        models = list(csv.DictReader(file))
    if not models:
        raise ValueError("Model manifest is empty")
    model_ids, model_paths, missing = set(), set(), []
    for row in models:
        algorithm = row.get("algorithm") or "ppo"
        if algorithm not in ("ppo", "sac", "pqn"):
            raise ValueError("Manifest algorithm must be ppo, sac or pqn")
        variant = row["variant"]
        if not safe_name.fullmatch(variant):
            raise ValueError(f"Invalid variant: {variant!r}")
        training_seed = int(row["seed"])
        if (
            training_seed < 0
            or int(row.get("requested_training_seed") or training_seed) != training_seed
        ):
            raise ValueError("Manifest seed must match requested_training_seed")
        for field in (
            "selected_global_step",
            "selected_additional_steps",
            "saved_constructor_seed",
        ):
            if int(row[field]) < 0:
                raise ValueError(f"Manifest {field} must be nonnegative")
        model_id = f"{algorithm}_{variant}_s{training_seed}"
        path = (manifest_path.parent / row["selected_model_path"]).resolve()
        if model_id in model_ids or path in model_paths:
            raise ValueError(f"Duplicate model ID or checkpoint path: {model_id}")
        model_ids.add(model_id)
        model_paths.add(path)
        if not path.is_file():
            missing.append(str(path))
        row.update(
            algorithm=algorithm,
            model_id=model_id,
            training_seed=training_seed,
            resolved_model_path=path,
        )
    if missing:
        raise FileNotFoundError(
            "Missing selected checkpoints (paths are relative to the manifest):\n"
            + "\n".join(missing)
        )
    counts = dict(
        selected_model_count=len(models),
        ppo_evaluation_flights=sum(m["algorithm"] == "ppo" for m in models)
        * len(cases),
        sac_evaluation_flights=sum(m["algorithm"] == "sac" for m in models)
        * len(cases),
        pqn_evaluation_flights=sum(m["algorithm"] == "pqn" for m in models)
        * len(cases),
        unique_pid_flights=len(cases),
    )
    for key, count in counts.items():
        if key in suite and suite[key] != count:
            raise ValueError(
                f"Suite {key}={suite[key]} disagrees with manifest/cases: {count}"
            )
    return suite, models


def _write_comparison(output, summaries):
    temporary = output / "comparison.csv.tmp"
    pd.DataFrame(summaries).to_csv(temporary, index=False)
    temporary.replace(output / "comparison.csv")


def evaluate_suite(
    manifest_path,
    suite_path,
    output=None,
    resume=False,
    check_only=False,
    save_trajectories=False,
):
    """Evaluate preselected checkpoints on a fixed suite; evaluate PID once/case."""
    torch.set_num_threads(1)
    suite, models = load_suite_plan(manifest_path, suite_path)
    task = suite["cases"][0]["trajectory"]
    output = Path(
        output
        or (
            "results/ppo_figure8_transfer_v1"
            if task == "figure8"
            else "results/ppo_final_hover"
        )
    )
    if not check_only and output.exists() and any(output.iterdir()) and not resume:
        raise FileExistsError(
            f"{output} is not empty; use --resume or a new output folder"
        )
    # Preload once, so all checkpoints are checked before the first flight.
    loaded = []
    for row in models:
        cls = {"ppo": PPO, "sac": SAC, "pqn": PQN}[row["algorithm"]]
        model = cls.load(row["resolved_model_path"], device="cpu")
        observe_payload = observe_payload_from_shape(model.observation_space.shape)
        if (
            bool(getattr(model, "experiment_observe_payload", observe_payload))
            != observe_payload
        ):
            raise ValueError(
                f"Observation metadata disagrees with saved shape: {row['model_id']}"
            )
        if (
            model.action_space.shape != (4,)
            or not np.allclose(model.action_space.low, -1)
            or not np.allclose(model.action_space.high, 1)
        ):
            raise ValueError(
                f"Suite requires four independent normalized motor commands: {row['model_id']}"
            )
        reward_version = getattr(model, "experiment_reward_version", "R1")
        reward_configuration(reward_version)
        loaded.append((row, model, observe_payload, reward_version))

    expected_flights = (len(models) + 1) * len(suite["cases"])
    print(
        f"Suite validated: {len(suite['cases'])} {task} cases, {len(models)} selected models, "
        f"{len(models) * len(suite['cases'])} learned-policy flights + "
        f"{len(suite['cases'])} PID flights = {expected_flights}.",
        flush=True,
    )
    if check_only:
        return []
    versions = {}
    for package in (
        "numpy",
        "torch",
        "stable-baselines3",
        "gymnasium",
        "pybullet",
        "gym-pybullet-drones",
    ):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not recorded by installed distribution"
    sources = (
        "evaluate.py",
        "drone_env.py",
        "experiment_protocol.py",
        "PID_delta_CoG.py",
        "policy_features.py",
    )
    if any(row["algorithm"] == "pqn" for row in models):
        sources += ("pqn.py",)
    identity = dict(
        evaluator_version=(
            "frozen_figure8_transfer_v1"
            if task == "figure8"
            else "frozen_hover_suite_v1"
        ),
        suite_sha256=_sha256(suite_path),
        manifest_sha256=_sha256(manifest_path),
        models={row["model_id"]: _sha256(row["resolved_model_path"]) for row in models},
        source_sha256={
            name: _sha256(Path(__file__).resolve().parent / name) for name in sources
        },
        python_version=sys.version.split()[0],
        package_versions=versions,
        save_trajectories=bool(save_trajectories),
    )
    if task == "figure8":
        identity.update(
            suite_version=suite["suite_version"],
            tracking_metrics=suite["tracking_metrics"],
        )
    signature = hashlib.sha256(
        json.dumps(identity, sort_keys=True).encode()
    ).hexdigest()
    record_path = output / "suite_run.json"
    if record_path.exists():
        previous = json.loads(record_path.read_text(encoding="utf-8"))
        if previous.get("suite_signature") != signature:
            raise ValueError(
                "Cannot resume: cases, checkpoints, source code, versions or output options changed"
            )
    elif output.exists() and any(output.iterdir()):
        raise ValueError("Cannot resume an output folder without suite_run.json")
    output.mkdir(parents=True, exist_ok=True)
    record = dict(
        identity,
        suite_signature=signature,
        expected_flights=expected_flights,
        completed_flights=0,
        status="running",
        settings=suite["settings"],
    )
    write_json(record_path, record)
    # Freeze the exact inputs beside the results for later analysis.
    snapshot_name = (
        "figure8_transfer_cases.json" if task == "figure8" else "final_test_cases.json"
    )
    (output / snapshot_name).write_bytes(Path(suite_path).read_bytes())
    (output / "models_manifest.csv").write_bytes(Path(manifest_path).read_bytes())
    settings = suite["settings"]
    summaries = []
    # All models use the same physical task. PID does not depend on a PPO seed.
    runs = [(None, None, False, loaded[0][3])] + loaded
    for row, model, observe_payload, reward_version in runs:
        controller = "pid" if row is None else row["algorithm"]
        model_id = "pid" if row is None else row["model_id"]
        for case in suite["cases"]:
            destination = output / model_id / case["case_id"]
            result_path = destination / "summary.json"
            token = dict(
                suite_signature=signature, model_id=model_id, case_id=case["case_id"]
            )
            if result_path.exists():
                summary = json.loads(result_path.read_text(encoding="utf-8"))
                if any(summary.get(key) != value for key, value in token.items()):
                    raise ValueError(f"Unmatched saved result: {result_path}")
                if save_trajectories and not (destination / "flight.csv").is_file():
                    raise ValueError(f"Missing saved trajectory: {destination}")
                progress = "resumed"
            else:
                metadata = dict(
                    **token,
                    split=case["split"],
                    known_development_reference=case.get(
                        "known_development_reference", False
                    ),
                    horizontal_magnitude_outside_training_range=case.get(
                        "horizontal_magnitude_outside_training_range", False
                    ),
                    variant="pid" if row is None else row["variant"],
                    training_seed=None if row is None else row["training_seed"],
                    selected_global_step=None
                    if row is None
                    else int(row["selected_global_step"]),
                    selected_additional_steps=None
                    if row is None
                    else int(row["selected_additional_steps"]),
                    saved_constructor_seed=None
                    if row is None
                    else int(row["saved_constructor_seed"]),
                    model_sha256=None if row is None else identity["models"][model_id],
                )
                if task == "figure8":
                    metadata["suite_version"] = suite["suite_version"]
                summary = _evaluate_flight(
                    model=model,
                    model_path=None if row is None else row["selected_model_path"],
                    output=destination,
                    task=case["trajectory"],
                    duration=settings["duration"],
                    shift=case["shift"],
                    gui=False,
                    payload_mass=case["payload_mass"],
                    seed=settings["seed"],
                    plots=False,
                    name=controller,
                    shift_time=case["shift_time"],
                    payload_displacement=case["payload_displacement"],
                    reward_version=reward_version,
                    observe_payload=observe_payload,
                    deterministic=True,
                    metadata=metadata,
                    save_trajectory=save_trajectories,
                    verbose=False,
                )
                progress = "completed"
            summaries.append(summary)
            _write_comparison(output, summaries)
            record.update(completed_flights=len(summaries))
            write_json(record_path, record)
            if task == "figure8":
                result_text = (
                    f"moving RMSE={100 * summary['moving_tracking_rmse_m']:.2f} cm "
                    f"| survived={summary['survived']} | settled={summary['final_settled']}"
                )
            else:
                result_text = (
                    f"settled={summary['final_settled']} "
                    f"ready={summary['ready_before_shift']} recovered={summary['recovered']}"
                )
            print(
                f"[{len(summaries)}/{expected_flights}] {model_id} | {case['case_id']} | "
                f"{progress} | {result_text}",
                flush=True,
            )
    record.update(status="completed")
    write_json(record_path, record)
    print(f"Finished. Combined results: {output / 'comparison.csv'}", flush=True)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=["ppo", "sac", "pqn"], default="ppo")
    parser.add_argument("--model")
    parser.add_argument(
        "--models-manifest", help="CSV of preselected checkpoints for a suite"
    )
    parser.add_argument("--test-suite", help="JSON of frozen evaluation cases")
    parser.add_argument(
        "--resume", action="store_true", help="Continue an identical interrupted suite"
    )
    parser.add_argument(
        "--check-suite",
        action="store_true",
        help="Validate suite and models without flights",
    )
    parser.add_argument(
        "--save-trajectories",
        action="store_true",
        help="Also save flight.csv for every suite flight (more disk space)",
    )
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--trajectory", choices=["all", "hover", "line", "figure8"], default="all"
    )
    parser.add_argument("--duration", type=float, default=EVALUATION_DURATION_S)
    parser.add_argument("--no-shift", action="store_true")
    parser.add_argument("--payload-mass", type=float, default=0.0065)
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample learned-policy actions; default remains deterministic",
    )
    parser.add_argument(
        "--action-seeds",
        type=int,
        nargs="+",
        default=None,
        help="Policy-sampling seeds for --stochastic; environment --seed stays fixed",
    )
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--plots", action="store_true")
    parser.add_argument(
        "--reward-version",
        choices=REWARD_VERSIONS,
        default=None,
        help="Defaults to saved model metadata, or R1 for older models",
    )
    parser.add_argument(
        "--shift-time",
        type=float,
        default=None,
        help="Shift time in seconds; defaults to the trajectory setting",
    )
    parser.add_argument(
        "--payload-shift-mm",
        type=float,
        nargs=3,
        default=None,
        metavar=("DX", "DY", "DZ"),
        help="Payload displacement from its initial attachment, in millimeters",
    )
    args = parser.parse_args()
    suite_mode = args.models_manifest is not None or args.test_suite is not None
    if suite_mode:
        if not args.models_manifest or not args.test_suite or args.model:
            parser.error(
                "Use --models-manifest and --test-suite together, without --model"
            )
        # Suite conditions come exclusively from the frozen JSON, not single-case flags.
        single_case_options = {
            "--algorithm",
            "--trajectory",
            "--duration",
            "--no-shift",
            "--payload-mass",
            "--seed",
            "--stochastic",
            "--action-seeds",
            "--gui",
            "--plots",
            "--reward-version",
            "--shift-time",
            "--payload-shift-mm",
        }
        supplied = {arg.split("=", 1)[0] for arg in sys.argv[1:]}
        conflicts = single_case_options & supplied
        if conflicts:
            parser.error(
                "Suite settings cannot be overridden: " + ", ".join(sorted(conflicts))
            )
        evaluate_suite(
            args.models_manifest,
            args.test_suite,
            args.output,
            resume=args.resume,
            check_only=args.check_suite,
            save_trajectories=args.save_trajectories,
        )
        return
    if not args.model:
        parser.error("--model is required for single-case evaluation")
    if args.resume or args.check_suite or args.save_trajectories:
        parser.error(
            "--resume, --check-suite and --save-trajectories require suite mode"
        )
    if args.action_seeds is not None and not args.stochastic:
        parser.error("--action-seeds requires --stochastic")
    action_seeds = (
        (args.action_seeds if args.action_seeds is not None else [args.seed])
        if args.stochastic
        else [None]
    )
    if args.stochastic and any(value < 0 for value in action_seeds):
        parser.error("action seeds must be nonnegative")
    if len(set(action_seeds)) != len(action_seeds):
        parser.error("use distinct action seeds")
    output = Path(args.output or f"results/{args.algorithm}_comparison")
    summaries = []
    for action_seed in action_seeds:
        destination = (
            output / f"action_seed_{action_seed}" if len(action_seeds) > 1 else output
        )
        summaries.extend(
            evaluate(
                model_path=args.model,
                output=destination,
                trajectory=args.trajectory,
                algorithm=args.algorithm,
                duration=args.duration,
                shift=not args.no_shift,
                gui=args.gui,
                payload_mass=args.payload_mass,
                seed=args.seed,
                plots=args.plots,
                reward_version=args.reward_version,
                shift_time=args.shift_time,
                deterministic=not args.stochastic,
                action_seed=action_seed,
                payload_displacement=(
                    None
                    if args.payload_shift_mm is None
                    else np.asarray(args.payload_shift_mm, dtype=float) / 1000.0
                ),
            )
        )
    if len(action_seeds) > 1:
        pd.DataFrame(summaries).to_csv(output / "comparison.csv", index=False)


if __name__ == "__main__":
    main()
