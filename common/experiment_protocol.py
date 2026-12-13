"""Shared physical settings and offline hover recovery measurements.

These helpers do not depend on PyBullet or Stable-Baselines3. Scenario
generation and optimizer settings are intentionally outside this module.
"""
import numpy as np

PROTOCOL_VERSION = "hover_recovery_v1"
RECOVERY_METRIC_VERSION = "position_velocity_dwell_v1"
EVALUATION_DURATION_S = 20.0
CONTROL_HZ = 120
PHYSICS_HZ = 240
INITIAL_XYZ_M = (0.0, 0.0, 0.05)
INITIAL_RPY_RAD = (0.0, 0.0, 0.0)
HOVER_SHIFT_TIME_S = 3.5
POSITION_TOL_M = 0.05
SPEED_TOL_M_S = 0.05
DWELL_S = 0.5
FAILURE_GRACE_S = 0.5
MIN_ALTITUDE_M = 0.03
MAX_ROLL_PITCH_RAD = 1.05
MAX_POSITION_ERROR_M = 5.0
REWARD_VERSIONS = ("R1", "R2", "R3", "R4", "R4_scaled", "R5")
PRECISION_SIGMA_M = 0.05  # Historical R2 width, kept for compatibility.
PRECISION_SIGMA_BY_REWARD_M = {"R2": PRECISION_SIGMA_M, "R3": 0.10}
PRECISION_BONUS_WEIGHT = 0.5
R4_POSITION_WEIGHT = 1.0
R4_VELOCITY_WEIGHT = 0.5
R4_ATTITUDE_WEIGHT = 0.1
R4_ACTION_WEIGHT = 0.01
R4_PRECISION_BONUS = 1.0
R4_POSITION_CAP_M = MAX_POSITION_ERROR_M
R4_VELOCITY_CAP_M_S = 3.0
R4_ROLL_PITCH_SQUARED_CAP = 2 * MAX_ROLL_PITCH_RAD ** 2
R4_FAILURE_PENALTY = 150.0
R4_AUDITED_MAX_GAMMA = 0.9995
R4_GLOBAL_REWARD_SCALE = 0.01
# R5 follows the SAC meeting formula. These are 1/e distance scales, not sigmas.
R5_PRECISION_SCALES_M = (0.05, 0.15)
R5_PRECISION_WEIGHTS = (1.0, 1.0)
R5_DISTANCE_PENALTY_WEIGHT = 1.0
R5_DISTANCE_CAP_M = 1.0
BASE_OBSERVATION_SIZE = 26
PAYLOAD_DISPLACEMENT_SCALE_M = 0.01
VALIDATION_SUITES = ("centered", "mixed")


def observation_configuration(observe_payload=False):
    informed = bool(observe_payload)
    return dict(
        observe_payload=informed,
        observation_size=BASE_OBSERVATION_SIZE + (3 if informed else 0),
        observation_version=("state26_displacement3_v1" if informed else "state26_v1"),
        payload_displacement_scale_m=PAYLOAD_DISPLACEMENT_SCALE_M if informed else None,
        payload_displacement_frame="body_relative_to_initial_attachment" if informed else None,
    )


def observe_payload_from_shape(shape):
    """Saved observation space identifies old and new policy input layouts."""
    if shape == (BASE_OBSERVATION_SIZE,):
        return False
    if shape == (BASE_OBSERVATION_SIZE + 3,):
        return True
    raise ValueError(f"Unsupported policy observation shape: {shape}; expected (26,) or (29,)")


def payload_displacement_features(current_pkg_pos, initial_pkg_pos):
    """Measure actual body-frame displacement; never use a planned future shift."""
    current = np.asarray(current_pkg_pos, dtype=float)
    initial = np.asarray(initial_pkg_pos, dtype=float)
    if (current.shape != (3,) or initial.shape != (3,)
            or not np.all(np.isfinite(current)) or not np.all(np.isfinite(initial))):
        raise ValueError("Payload positions must each contain three finite values")
    return ((current - initial) / PAYLOAD_DISPLACEMENT_SCALE_M).astype(np.float32)


def reward_configuration(version):
    """Serializable description of the selected reward; physics is unchanged."""
    if version not in REWARD_VERSIONS:
        raise ValueError(f"reward_version must be one of {REWARD_VERSIONS}")
    if version == "R5":
        configuration = reward_configuration("R1")
        # A two-scale bonus cannot be described by R2/R3's single sigma field.
        configuration.pop("precision_bonus_weight")
        configuration.pop("precision_sigma_m")
        configuration.update(
            version=version, base_reward_version="R1",
            precision_bonus_weights=list(R5_PRECISION_WEIGHTS),
            precision_distance_scales_m=list(R5_PRECISION_SCALES_M),
            precision_bonus_form="sum(weight * exp(-(distance / scale)**2))",
            precision_scale_definition="one-over-e distance, not Gaussian sigma",
            distance_penalty_weight=R5_DISTANCE_PENALTY_WEIGHT,
            distance_penalty_cap_m=R5_DISTANCE_CAP_M,
            failure_step_mode="subtract_penalty",
            global_reward_scale=1.0,
        )
        return configuration
    if version == "R4_scaled":
        configuration = reward_configuration("R4")
        configuration.update(version=version, base_reward_version="R4",
                             global_reward_scale=R4_GLOBAL_REWARD_SCALE)
        for key in ("position_cost_weight", "velocity_cost_weight", "attitude_cost_weight",
                    "action_penalty_weight", "precision_bonus_weight", "failure_penalty"):
            configuration[key] *= R4_GLOBAL_REWARD_SCALE
        return configuration
    if version == "R4":
        return dict(
            version=version, position_cost="Euclidean distance in meters",
            position_cost_weight=R4_POSITION_WEIGHT,
            position_cap_m=R4_POSITION_CAP_M,
            velocity_cost="Euclidean reference-velocity error in m/s",
            velocity_cost_weight=R4_VELOCITY_WEIGHT,
            velocity_cap_m_s=R4_VELOCITY_CAP_M_S,
            attitude_cost_weight=R4_ATTITUDE_WEIGHT,
            roll_pitch_squared_cap=R4_ROLL_PITCH_SQUARED_CAP,
            action_penalty_weight=R4_ACTION_WEIGHT,
            precision_bonus_weight=R4_PRECISION_BONUS,
            precision_position_tolerance_m=POSITION_TOL_M,
            precision_speed_tolerance_m_s=SPEED_TOL_M_S,
            failure_penalty=R4_FAILURE_PENALTY,
            failure_step_mode="replace_reward",
            audited_max_gamma=R4_AUDITED_MAX_GAMMA,
        )
    return dict(
        version=version, position_exponent=2.0,
        velocity_weight=0.25, velocity_exponent=0.5,
        attitude_weight=0.1, attitude_exponent=2.0,
        action_penalty_weight=0.01, failure_penalty=1.0,
        precision_bonus_weight=(PRECISION_BONUS_WEIGHT
                                if version in PRECISION_SIGMA_BY_REWARD_M else 0.0),
        precision_sigma_m=PRECISION_SIGMA_BY_REWARD_M.get(version),
    )


def compute_control_reward(error, velocity_error, roll_pitch, action, dt,
                           reward_version="R1"):
    """R1 is original; R2/R3/R5 add position shaping; R4 uses tracking costs.

    R2 bonus before dt scaling: 0.5 * exp(-||error||^2 / (2 * 0.05^2)).
    R3 uses the same weight and a broader 0.10 m width.
    R5 adds exp(-(d/0.05)^2) + exp(-(d/0.15)^2) - min(d, 1), with d in meters.
    The failure penalty is applied separately by the environment for all versions.
    """
    if reward_version not in REWARD_VERSIONS:
        raise ValueError(f"reward_version must be one of {REWARD_VERSIONS}")
    if reward_version == "R4_scaled":
        # Scale the COMPLETE R4 objective. Its terminal reward is scaled through
        # reward_configuration too; the environment replaces a failed step.
        return R4_GLOBAL_REWARD_SCALE * compute_control_reward(
            error, velocity_error, roll_pitch, action, dt, "R4")
    error = np.asarray(error, dtype=float)
    velocity_error = np.asarray(velocity_error, dtype=float)
    roll_pitch = np.asarray(roll_pitch, dtype=float)
    action = np.asarray(action, dtype=float)
    if reward_version == "R4":
        distance = float(np.linalg.norm(error))
        speed_error = float(np.linalg.norm(velocity_error))
        attitude = min(float(np.dot(roll_pitch, roll_pitch)), R4_ROLL_PITCH_SQUARED_CAP)
        precision = distance < POSITION_TOL_M and speed_error < SPEED_TOL_M_S
        score = (
            R4_PRECISION_BONUS * float(precision)
            - R4_POSITION_WEIGHT * min(distance, R4_POSITION_CAP_M)
            - R4_VELOCITY_WEIGHT * min(speed_error, R4_VELOCITY_CAP_M_S)
            - R4_ATTITUDE_WEIGHT * attitude
            - R4_ACTION_WEIGHT * np.mean(np.clip(action, -1.0, 1.0) ** 2)
        )
        return float(dt * score)
    squared_error = np.dot(error, error)
    position_score = np.exp(-2.0 * squared_error)
    velocity_score = np.exp(-0.5 * np.dot(velocity_error, velocity_error))
    attitude_score = np.exp(-2.0 * np.dot(roll_pitch, roll_pitch))
    score = (position_score + 0.25 * velocity_score + 0.1 * attitude_score
             - 0.01 * np.mean(action ** 2))
    if reward_version in PRECISION_SIGMA_BY_REWARD_M:
        sigma = PRECISION_SIGMA_BY_REWARD_M[reward_version]
        score += PRECISION_BONUS_WEIGHT * np.exp(
            -squared_error / (2.0 * sigma ** 2))
    elif reward_version == "R5":
        distance = float(np.linalg.norm(error))
        score += sum(
            weight * np.exp(-(distance / scale) ** 2)
            for weight, scale in zip(R5_PRECISION_WEIGHTS, R5_PRECISION_SCALES_M)
        ) - R5_DISTANCE_PENALTY_WEIGHT * min(distance, R5_DISTANCE_CAP_M)
    return float(dt * score)

# Development recipe: same task and reward, varied payload disturbances.
TRAINING_SCENARIOS_VERSION = "hover_mixed_v1"
TRAIN_PAYLOAD_MASS_KG = (0.004, 0.008)
TRAIN_SHIFT_PROBABILITY = 0.5
TRAIN_SHIFT_TIME_S = (3.5, 8.0)
TRAIN_HORIZONTAL_SHIFT_MM = (3.0, 10.0)
TRAIN_VERTICAL_SHIFT_MM = -6.0
VALIDATION_SHIFT_TIME_S = 5.0
VALIDATION_EVERY_STEPS = 50000  # Aggregate interactions across all training envs.
VALIDATION_START_S = 2.0
CARDINAL_DIRECTIONS = (
    ("plus_x", (1.0, 0.0)), ("minus_x", (-1.0, 0.0)),
    ("plus_y", (0.0, 1.0)), ("minus_y", (0.0, -1.0)),
)


def sample_mixed_hover_scenario(rng, *, allow_shift=True, duration_s=20.0):
    """Sample one episode; geometry is constant within that episode.

    The probability is per episode, not a guaranteed equal count in each rollout.
    A centered episode has no vertical displacement or disturbance event.
    """
    if allow_shift and duration_s <= TRAIN_SHIFT_TIME_S[1] + DWELL_S:
        raise ValueError("Mixed hover training requires duration >8.5 seconds")
    mass = float(rng.uniform(*TRAIN_PAYLOAD_MASS_KG))
    shifted = bool(allow_shift and rng.random() < TRAIN_SHIFT_PROBABILITY)
    displacement = np.zeros(3, dtype=float)
    event = HOVER_SHIFT_TIME_S
    if shifted:
        event = float(rng.uniform(*TRAIN_SHIFT_TIME_S))
        _, direction = CARDINAL_DIRECTIONS[int(rng.integers(len(CARDINAL_DIRECTIONS)))]
        distance_m = float(rng.uniform(*TRAIN_HORIZONTAL_SHIFT_MM)) / 1000.0
        displacement[:2] = distance_m * np.asarray(direction)
        displacement[2] = TRAIN_VERTICAL_SHIFT_MM / 1000.0
    return dict(payload_mass=mass, shift=shifted, shift_time=event,
                payload_displacement=displacement)


def hover_validation_cases(validation_suite="mixed"):
    """One centered warm-up case or nine mixed cases; final tests are separate."""
    if validation_suite not in VALIDATION_SUITES:
        raise ValueError("validation_suite must be centered or mixed")
    cases = [dict(case_id="centered", payload_mass=0.0065, shift=False,
                  shift_time=VALIDATION_SHIFT_TIME_S,
                  payload_displacement=[0.0, 0.0, 0.0])]
    if validation_suite == "centered":
        return cases
    for distance_mm in (5.0, 7.5):
        for name, direction in CARDINAL_DIRECTIONS:
            cases.append(dict(
                case_id=f"{name}_{distance_mm:g}mm", payload_mass=0.0065,
                shift=True, shift_time=VALIDATION_SHIFT_TIME_S,
                payload_displacement=[distance_mm * direction[0] / 1000.0,
                                      distance_mm * direction[1] / 1000.0,
                                      TRAIN_VERTICAL_SHIFT_MM / 1000.0],
            ))
    return cases


def balanced_hover_validation(rows, validation_suite="mixed"):
    """Give centered and shifted groups equal weight despite 1 vs 8 cases.

    Ranking is lexicographic: higher balanced operational success, then higher
    balanced survival, then lower balanced fixed-horizon hover RMSE. This is
    checkpoint selection only; reward selection is independent. The centered
    warm-up suite uses its sole active group without a shifted recovery score.
    """
    if validation_suite not in VALIDATION_SUITES:
        raise ValueError("validation_suite must be centered or mixed")
    groups = [[r for r in rows if bool(r["shift"]) == shifted]
              for shifted in (False, True)]
    if validation_suite == "centered":
        if not groups[0] or groups[1]:
            raise ValueError("Centered validation requires only centered cases")
        groups = groups[:1]
    elif not all(groups):
        raise ValueError("Validation requires centered AND shifted cases")
    successes = [float(np.mean([
        bool(r["recovered"]) if r["shift"]
        else bool(r["survived"] and r["final_settled"])
        for r in group])) for group in groups]
    survival = [float(np.mean([r["survived"] for r in group])) for group in groups]
    errors = [float(np.mean([r["validation_rmse_m"] for r in group])) for group in groups]
    score = float(np.mean(successes))
    balanced_survival = float(np.mean(survival))
    balanced_error = float(np.mean(errors))
    return dict(centered_success_rate=successes[0],
                shifted_recovery_rate=successes[1] if len(successes) > 1 else None,
                balanced_success_rate=score, balanced_survival_rate=balanced_survival,
                balanced_validation_rmse_m=balanced_error,
                selection_key=[score, balanced_survival, -balanced_error])


def hover_recovery_metrics(df, *, actual_shift_time, duration_s, failed,
                           control_hz=CONTROL_HZ):
    """Measure a uniformly sampled hover flight; times refer to simulation.

    Ready: position AND speed stayed inside tolerance over the last 0.5 s
    before the actual event. A sample at the event time is still pre-event:
    the environment applies the shift before advancing the following step.

    Recovered: ready before the event, survived the requested horizon, and
    finished with a full 0.5 s settled window measured after the event.
    No shift -> recovery-specific outputs are None (not applicable).

    Recovery latency is the beginning of the first full settled window after
    the first post-event tolerance violation, minus the actual event time.
    If the complete observed post-event flight stayed inside BOTH tolerances,
    latency is zero. Failed, unready, or finally unsettled trials have no
    successful-recovery latency; they remain in the overall success denominator.
    """
    if len(df) == 0:
        raise ValueError("Cannot measure an empty flight")
    time = df["time"].to_numpy(dtype=float)
    position = df[["x", "y", "z"]].to_numpy(dtype=float)
    target = df[["target_x", "target_y", "target_z"]].to_numpy(dtype=float)
    velocity = df[["vx", "vy", "vz"]].to_numpy(dtype=float)
    angles = df[["roll", "pitch"]].to_numpy(dtype=float)
    if not all(np.isfinite(a).all() for a in (time, position, target, velocity, angles)):
        raise ValueError("Flight measurements must be finite")
    ticks = np.rint(time * control_hz).astype(np.int64)
    if (not np.allclose(time, ticks / control_hz, rtol=0, atol=1e-9)
            or np.any(np.diff(ticks) != 1)):
        raise ValueError("Flight samples must be consecutive control-rate timestamps")
    dwell_ticks = int(np.ceil(DWELL_S * control_hz - 1e-9))
    dwell_samples = dwell_ticks + 1
    error_vector = position - target
    error = np.linalg.norm(error_vector, axis=1)
    speed = np.linalg.norm(velocity, axis=1)
    inside = (error < POSITION_TOL_M) & (speed < SPEED_TOL_M_S)
    tilt_deg = np.degrees(np.arccos(np.clip(
        np.cos(angles[:, 0]) * np.cos(angles[:, 1]), -1.0, 1.0)))
    survived = bool(not failed and time[-1] >= duration_s - 1e-9)
    settled = bool(not failed and len(df) >= dwell_samples
                   and np.all(inside[-dwell_samples:]))
    result = dict(
        recovery_metric_version=RECOVERY_METRIC_VERSION,
        survived=survived,
        final_settled=settled,
        shift_occurred=actual_shift_time is not None,
        ready_before_shift=None,
        recovered=None,
        recovery_time_s=None,
        never_left_tolerance_after_shift=None,
        pre_shift_max_error_m=None,
        pre_shift_max_speed_m_s=None,
        max_tilt_deg=float(np.max(tilt_deg)),
        peak_post_shift_tilt_deg=None,
        max_horizontal_error_post_shift_m=None,
        final_speed_m_s=float(speed[-1]),
        final_window_max_error_m=(float(np.max(error[-dwell_samples:]))
                                  if len(df) >= dwell_samples else None),
        final_window_max_speed_m_s=(float(np.max(speed[-dwell_samples:]))
                                    if len(df) >= dwell_samples else None),
    )
    if actual_shift_time is None:
        return result

    event_tick = int(round(float(actual_shift_time) * control_hz))
    if abs(event_tick / control_hz - actual_shift_time) > 1e-9:
        raise ValueError("Actual shift time must be on the control grid")
    before = (ticks >= event_tick - dwell_ticks) & (ticks <= event_tick)
    post = ticks > event_tick
    ready = bool(np.count_nonzero(before) == dwell_samples and np.all(inside[before]))
    if np.any(before):
        result["pre_shift_max_error_m"] = float(np.max(error[before]))
        result["pre_shift_max_speed_m_s"] = float(np.max(speed[before]))
    result["ready_before_shift"] = ready

    post_inside = inside[post]
    post_ticks = ticks[post]
    enough_post = len(post_ticks) >= dwell_samples
    recovered = bool(ready and survived and settled and enough_post)
    result["recovered"] = recovered
    if np.any(post):
        result["peak_post_shift_tilt_deg"] = float(np.max(tilt_deg[post]))
        result["max_horizontal_error_post_shift_m"] = float(np.max(
            np.linalg.norm(error_vector[post, :2], axis=1)))
    if enough_post:
        result["never_left_tolerance_after_shift"] = bool(np.all(post_inside))
    if not recovered:
        return result
    violations = np.flatnonzero(~post_inside)
    if len(violations) == 0:
        result["recovery_time_s"] = 0.0
        return result

    # Start searching AFTER the first violation, so an initial good sample
    # cannot conceal a later disturbance response.
    first_candidate = int(violations[0]) + 1
    counts = np.convolve(post_inside.astype(int),
                         np.ones(dwell_samples, dtype=int), mode="valid")
    candidates = np.flatnonzero(counts == dwell_samples)
    candidates = candidates[candidates >= first_candidate]
    if len(candidates):
        start_tick = int(post_ticks[int(candidates[0])])
        result["recovery_time_s"] = float((start_tick - event_tick) / control_hz)
    return result
