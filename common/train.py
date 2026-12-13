"""Shared PPO/SAC/PQN training entry point for the payload-control environment."""

import argparse
import csv
from copy import deepcopy
import json
import math
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CheckpointCallback,
    EvalCallback,
)
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.torch_layers import FlattenExtractor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from batched_vec_env import BatchedSubprocVecEnv

from drone_env import DronePayloadEnv
from policy_features import FineError
from pqn import PQN, PQNRolloutBuffer
from experiment_protocol import (
    PROTOCOL_VERSION,
    EVALUATION_DURATION_S,
    TRAINING_SCENARIOS_VERSION,
    TRAIN_PAYLOAD_MASS_KG,
    TRAIN_SHIFT_PROBABILITY,
    TRAIN_SHIFT_TIME_S,
    TRAIN_HORIZONTAL_SHIFT_MM,
    TRAIN_VERTICAL_SHIFT_MM,
    VALIDATION_SHIFT_TIME_S,
    VALIDATION_EVERY_STEPS,
    VALIDATION_START_S,
    MAX_POSITION_ERROR_M,
    DWELL_S,
    hover_validation_cases,
    hover_recovery_metrics,
    balanced_hover_validation,
    REWARD_VERSIONS,
    reward_configuration,
    VALIDATION_SUITES,
    BASE_OBSERVATION_SIZE,
    observation_configuration,
    R4_AUDITED_MAX_GAMMA,
    HOVER_SHIFT_TIME_S,
    POSITION_TOL_M,
    SPEED_TOL_M_S,
    compute_control_reward,
)

# Figure-eight checkpoint rules. 'physical' is the shared default; 'original_reward'
# reproduces the report's SAC rule: the highest original-reward (R1) return on the
# centered figure-eight validation flight, whatever reward is used for training.
FIGURE8_SELECTION_RULES = ("physical", "original_reward", "shifted_reward")
# Shifted validation flights for 'shifted_reward' (size mm, direction deg, shift time s), as in the SAC tests.
SHIFT_SELECTION_CASES = ((10, 20, 3), (20, 110, 5), (30, 200, 7), (40, 290, 9))


# PPO defaults; named experiments can explicitly override training settings.
# The supplied original PPO weights were trained with 0.0001 and 10 epochs.
PPO_SETTINGS = dict(
    learning_rate=0.00003,
    n_epochs=5,
    n_steps=1024,
    batch_size=256,
    gamma=0.995,
    gae_lambda=0.95,
    clip_range=0.2,
    ent_coef=0.0,
    policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64]), log_std_init=-2.5),
)

# Starting values for SAC in the shared trainer; their flight performance is untested.
# The reported SAC models were trained with sac/code/train.py.
SAC_SETTINGS = dict(
    learning_rate=0.0003,
    buffer_size=200000,
    learning_starts=10000,
    batch_size=256,
    tau=0.005,
    gamma=0.995,
    train_freq=1,
    # One gradient update per collected transition, including with multiple envs.
    gradient_steps=-1,
    ent_coef="auto",
    policy_kwargs=dict(net_arch=[64, 64]),
)


# Continuous PQN pilot defaults. These have not established reliable drone flight.
# One critic, LayerNorm and RAdam are fixed architectural choices in pqn.py.
PQN_SETTINGS = dict(
    learning_rate=0.0003,
    n_steps=64,
    batch_size=256,
    n_epochs=4,
    gamma=0.995,
    q_lambda=0.95,
    noise_start=0.05,
    noise_end=0.01,
    noise_decay_fraction=0.5,
    actor_penalty_coefficient=1.0,
    actor_change_threshold=0.05,
    max_grad_norm=0.5,
    common_noise_scale=0.0,
    noise_hold_steps=1,
    actor_delay_steps=0,
    actor_anchor_coefficient=0.0,
    policy_kwargs=dict(net_arch=[64, 64], zero_init_actor=True),
)

# Six PQN-specific controls, plus familiar rollout/optimization settings.
PQN_OPTIONS = {
    "pqn_lambda": "q_lambda",
    "pqn_noise_start": "noise_start",
    "pqn_noise_end": "noise_end",
    "pqn_noise_decay_fraction": "noise_decay_fraction",
    "pqn_actor_penalty_coefficient": "actor_penalty_coefficient",
    "pqn_actor_change_threshold": "actor_change_threshold",
    "pqn_steps_per_env": "n_steps",
    "pqn_batch_size": "batch_size",
    "pqn_epochs": "n_epochs",
    "pqn_gamma": "gamma",
    "pqn_common_noise_scale": "common_noise_scale",
    "pqn_noise_hold_steps": "noise_hold_steps",
    "pqn_actor_delay_steps": "actor_delay_steps",
    "pqn_actor_anchor_coefficient": "actor_anchor_coefficient",
}


def get_algorithm_settings(args):
    """Copy one algorithm's defaults, then apply explicit command-line overrides."""
    algorithm = getattr(args, "algorithm", "ppo")
    if algorithm not in ("ppo", "sac", "pqn"):
        raise ValueError("algorithm must be ppo, sac or pqn")
    settings = deepcopy(
        {"ppo": PPO_SETTINGS, "sac": SAC_SETTINGS, "pqn": PQN_SETTINGS}[algorithm]
    )
    for option, name in PQN_OPTIONS.items():
        value = getattr(args, option, None)
        if value is not None:
            if algorithm != "pqn":
                raise ValueError(
                    "--" + option.replace("_", "-") + " applies only to PQN"
                )
            settings[name] = value
    if args.learning_rate is not None:
        settings["learning_rate"] = args.learning_rate
    ppo_epochs = getattr(args, "ppo_epochs", None)
    if ppo_epochs is not None:
        if algorithm != "ppo":
            raise ValueError("--ppo-epochs applies only to PPO")
        settings["n_epochs"] = ppo_epochs
    ppo_gamma = getattr(args, "ppo_gamma", None)
    if ppo_gamma is not None:
        if algorithm != "ppo":
            raise ValueError("--ppo-gamma applies only to PPO")
        settings["gamma"] = ppo_gamma
    ppo_gae_lambda = getattr(args, "ppo_gae_lambda", None)
    if ppo_gae_lambda is not None:
        if algorithm != "ppo":
            raise ValueError("--ppo-gae-lambda applies only to PPO")
        settings["gae_lambda"] = ppo_gae_lambda
    if not math.isfinite(settings["learning_rate"]) or settings["learning_rate"] <= 0:
        raise ValueError("learning rate must be finite and positive")
    if algorithm == "ppo" and settings["n_epochs"] <= 0:
        raise ValueError("PPO epochs must be positive")
    if not math.isfinite(settings["gamma"]) or not 0 < settings["gamma"] <= 1:
        raise ValueError("gamma must be finite and in (0, 1]")
    if algorithm == "ppo" and (
        not math.isfinite(settings["gae_lambda"])
        or not 0 <= settings["gae_lambda"] <= 1
    ):
        raise ValueError("PPO GAE lambda must be finite and in [0, 1]")
    validate_fine_error_options(args)
    if getattr(args, "fine_error", None) is not None:
        settings["policy_kwargs"].update(
            features_extractor_class=FineError,
            features_extractor_kwargs=dict(gain=float(args.fine_error)),
        )
    if algorithm == "pqn":
        # Validate without creating networks or opening a simulation.
        PQN(env=None, _init_setup_model=False, **settings)
    return settings


def validate_fine_error_options(args):
    """Require explicit conversion rather than silently ignoring new features."""
    gain = getattr(args, "fine_error", None)
    expand = getattr(args, "expand_fine_error_inputs", False)
    if gain is not None and (not math.isfinite(gain) or gain <= 0):
        raise ValueError("--fine-error must be finite and positive")
    if expand and (
        getattr(args, "algorithm", "ppo") != "ppo" or not args.resume or gain is None
    ):
        raise ValueError(
            "--expand-fine-error-inputs requires --algorithm ppo, --resume "
            "and --fine-error"
        )
    if getattr(args, "expand_payload_inputs", False) and gain is not None:
        raise ValueError(
            "Convert payload inputs and fine-error features in separate runs"
        )


def fine_error_configuration(model):
    """Record effective features, including when inherited from a checkpoint."""
    policy = getattr(model, "actor", model.policy)
    extractor = policy.features_extractor
    enabled = isinstance(extractor, FineError)
    return dict(
        version="fine_error_tanh_v1" if enabled else "original_flat_v1",
        fine_error_gain=float(extractor.gain) if enabled else None,
        observation_size=int(model.observation_space.shape[0]),
        feature_size=int(extractor.features_dim),
    )


def training_reset_configuration(args):
    """Validate and record the optional training distribution change."""
    probability = float(getattr(args, "near_target_probability", 0.0))
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("--near-target-probability must be finite and in [0, 1]")
    if probability and (args.trajectory != "hover" or not args.shift):
        raise ValueError(
            "--near-target-probability requires --trajectory hover --shift"
        )
    return dict(
        version="near_target_offset_mix_v1"
        if probability
        else "original_ground_starts_v1",
        normal_episode_probability=1.0 - probability,
        near_target_episode_probability=probability,
        normal_episode_shift_probability=TRAIN_SHIFT_PROBABILITY if args.shift else 0.0,
        near_target_payload_already_offset=True if probability else None,
        near_target_position_offset_per_axis_m=[-0.05, 0.05] if probability else None,
        near_target_linear_velocity_per_axis_m_s=[-0.05, 0.05] if probability else None,
        near_target_rpy_per_axis_deg=[-3.0, 3.0] if probability else None,
        near_target_angular_velocity_per_axis_rad_s=[-0.1, 0.1]
        if probability
        else None,
        near_target_previous_action="zero (loaded hover trim)" if probability else None,
        official_evaluation_reset_unchanged=True,
    )


def restore_sac_replay(model, args, settings):
    """Continue SAC with saved experience, or warm up a fresh buffer."""
    model_path = Path(args.resume)
    sibling_replay = model_path.with_name(model_path.stem + "_replay_buffer.pkl")
    replay_option = getattr(args, "replay_buffer", None)
    replay_path = Path(replay_option) if replay_option else sibling_replay
    if replay_option or replay_path.exists():
        model.load_replay_buffer(replay_path)
        if model.replay_buffer.n_envs != args.envs:
            raise ValueError(
                f"Replay buffer requires --envs {model.replay_buffer.n_envs}; "
                f"the requested value is {args.envs}. "
                "A model-only checkpoint can start with fresh experience."
            )
        print(f"Loaded SAC replay experience from {replay_path}", flush=True)
    else:
        print("SAC fine-tuning starts with a fresh replay buffer.", flush=True)
        model.learning_starts = model.num_timesteps + settings["learning_starts"]


def validate_payload_transfer(args):
    """The explicit expansion option applies only to a resumed state-only PPO."""
    if getattr(args, "expand_payload_inputs", False) and (
        getattr(args, "algorithm", "ppo") != "ppo"
        or not args.resume
        or not getattr(args, "observe_payload", False)
    ):
        raise ValueError(
            "--expand-payload-inputs requires --algorithm ppo, --resume, "
            "and --observe-payload"
        )


def copy_expanded_ppo_optimizer(source, destination, expanded_names):
    """Retain Adam history, padding only the new columns' moments with zeros."""
    if (
        type(source.policy.optimizer) is not torch.optim.Adam
        or type(destination.policy.optimizer) is not torch.optim.Adam
    ):
        raise ValueError(
            "PPO input transfer currently supports the Adam optimizer only"
        )
    saved = deepcopy(source.policy.optimizer.state_dict())
    source_names = {
        id(parameter): name for name, parameter in source.policy.named_parameters()
    }
    destination_names = {
        id(parameter): name for name, parameter in destination.policy.named_parameters()
    }
    source_groups = source.policy.optimizer.param_groups
    destination_groups = destination.policy.optimizer.param_groups
    if len(source_groups) != len(destination_groups):
        raise ValueError("Optimizer parameter groups differ during payload transfer")
    for old_group, new_group, saved_group in zip(
        source_groups, destination_groups, saved["param_groups"]
    ):
        old_names = [source_names[id(parameter)] for parameter in old_group["params"]]
        new_names = [
            destination_names[id(parameter)] for parameter in new_group["params"]
        ]
        if old_names != new_names:
            raise ValueError(
                "Optimizer parameter order differs during payload transfer"
            )
        for name, old_parameter, new_parameter, parameter_id in zip(
            old_names, old_group["params"], new_group["params"], saved_group["params"]
        ):
            state = saved["state"].get(parameter_id, {})
            for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                if key not in state:
                    continue
                if state[key].shape != old_parameter.shape:
                    raise ValueError(f"Unexpected Adam {key} shape for {name}")
                if name in expanded_names:
                    padded = torch.zeros_like(new_parameter)
                    padded[:, : old_parameter.shape[1]] = state[key]
                    state[key] = padded
                elif new_parameter.shape != old_parameter.shape:
                    raise ValueError(
                        f"Unexpected optimizer parameter expansion: {name}"
                    )
    destination.policy.optimizer.load_state_dict(saved)


def check_ppo_input_transfer(source, destination, payload=False):
    """Check actor/critic equivalence before collecting any new experience."""
    rng = np.random.default_rng(0)
    size = source.observation_space.shape[0]
    original = rng.uniform(-0.25, 0.25, (32, size)).astype(np.float32)
    original[:, 9:18] = np.eye(3, dtype=np.float32).ravel()
    original[:, BASE_OBSERVATION_SIZE - 1] = rng.uniform(0.9, 1.05, len(original))
    original[0] = 0.0
    original[0, 9:18] = np.eye(3, dtype=np.float32).ravel()
    original[0, BASE_OBSERVATION_SIZE - 1] = 1.0
    original[1] = original[0]
    original[1, 2] = 0.475  # Ground-start target-height error / 2 m.
    expanded = original
    if payload:
        displacement = rng.uniform(-1.0, 1.0, (len(original), 3)).astype(np.float32)
        displacement[::2] = 0.0
        expanded = np.concatenate([original, displacement], axis=1)
    source.policy.set_training_mode(False)
    destination.policy.set_training_mode(False)
    with torch.no_grad():
        old_action, old_value, _ = source.policy(
            torch.as_tensor(original, device=source.device), deterministic=True
        )
        new_action, new_value, _ = destination.policy(
            torch.as_tensor(expanded, device=destination.device), deterministic=True
        )
    errors = {}
    for label, old, new in (
        ("action", old_action, new_action),
        ("value", old_value, new_value),
    ):
        if (
            not torch.isfinite(old).all()
            or not torch.isfinite(new).all()
            or not torch.allclose(old, new, rtol=1e-5, atol=1e-6)
        ):
            raise ValueError(f"Input transfer changed initial {label} outputs")
        errors[f"max_initial_{label}_difference"] = float(
            (old - new).abs().max().item()
        )
    return errors


def expand_ppo_inputs(args, env, output, settings, fine_error_gain=None):
    """Append payload observations or fine-error features to a flat PPO MLP.

    This creates the larger network, then transfers the learned policy, value
    function, exploration scale, Adam moments and training counters. It never
    reinitializes the motor-output layer. Only the appended input columns and
    their optimizer moments start at zero.
    """
    source = PPO.load(args.resume, device="cpu")
    is_fine_error = fine_error_gain is not None
    policy_kwargs = deepcopy(source.policy_kwargs)
    if is_fine_error:
        if (
            source.observation_space != env.observation_space
            or source.observation_space.shape not in ((26,), (29,))
        ):
            raise ValueError(
                "Fine-error transfer must preserve the 26/29-value observations"
            )
        policy_kwargs.update(
            features_extractor_class=FineError,
            features_extractor_kwargs=dict(gain=float(fine_error_gain)),
        )
    else:
        expected_size = observation_configuration(True)["observation_size"]
        if source.observation_space.shape != (BASE_OBSERVATION_SIZE,):
            raise ValueError(
                "--expand-payload-inputs needs a 26-input checkpoint; "
                "resume an existing 29-input policy without this flag"
            )
        if env.observation_space.shape != (expected_size,):
            raise ValueError(
                "Payload transfer requires a 29-input destination environment"
            )
    if source.action_space != env.action_space or source.action_space.shape != (4,):
        raise ValueError(
            "Input transfer must preserve the four motor actions and limits"
        )
    if not is_fine_error and (
        source.observation_space.dtype != env.observation_space.dtype
        or not np.array_equal(
            source.observation_space.low,
            env.observation_space.low[:BASE_OBSERVATION_SIZE],
        )
        or not np.array_equal(
            source.observation_space.high,
            env.observation_space.high[:BASE_OBSERVATION_SIZE],
        )
    ):
        raise ValueError(
            "Payload transfer must preserve the original observation bounds"
        )
    if (
        not isinstance(source.policy.features_extractor, FlattenExtractor)
        or source.use_sde
    ):
        raise ValueError(
            "Input transfer supports the original flat MLP without gSDE; "
            "resume an already converted policy without the expansion flag"
        )
    model = PPO(
        source.policy_class,
        env,
        seed=args.seed,
        device="cpu",
        learning_rate=settings["learning_rate"],
        n_epochs=settings["n_epochs"],
        n_steps=source.n_steps,
        batch_size=source.batch_size,
        gamma=(
            settings["gamma"]
            if getattr(args, "ppo_gamma", None) is not None
            else source.gamma
        ),
        gae_lambda=(
            settings["gae_lambda"]
            if getattr(args, "ppo_gae_lambda", None) is not None
            else source.gae_lambda
        ),
        clip_range=source.clip_range,
        clip_range_vf=source.clip_range_vf,
        normalize_advantage=source.normalize_advantage,
        ent_coef=source.ent_coef,
        vf_coef=source.vf_coef,
        max_grad_norm=source.max_grad_norm,
        use_sde=source.use_sde,
        sde_sample_freq=source.sde_sample_freq,
        rollout_buffer_class=source.rollout_buffer_class,
        rollout_buffer_kwargs=deepcopy(source.rollout_buffer_kwargs),
        target_kl=source.target_kl,
        stats_window_size=source._stats_window_size,
        policy_kwargs=policy_kwargs,
        verbose=source.verbose,
        tensorboard_log=str(output / "tensorboard"),
    )
    old_state = source.policy.state_dict()
    new_state = model.policy.state_dict()
    expanded_names = {
        "mlp_extractor.policy_net.0.weight",
        "mlp_extractor.value_net.0.weight",
    }
    old_size = source.policy.features_dim
    expected_size = model.policy.features_dim
    if old_state.keys() != new_state.keys() or not expanded_names <= old_state.keys():
        raise ValueError("Unsupported PPO policy layout for input transfer")
    for name, old in old_state.items():
        new = new_state[name]
        if name in expanded_names:
            if (
                old.ndim != 2
                or old.shape[1] != old_size
                or new.shape != (old.shape[0], expected_size)
            ):
                raise ValueError(f"Unexpected input-layer shape: {name}")
            new.zero_()
            new[:, :old_size].copy_(old)
        elif old.shape != new.shape:
            raise ValueError(f"Unexpected policy shape change: {name}")
        else:
            new.copy_(old)
    model.policy.load_state_dict(new_state, strict=True)
    copy_expanded_ppo_optimizer(source, model, expanded_names)
    for group in model.policy.optimizer.param_groups:
        group["lr"] = settings["learning_rate"]
    for name in (
        "num_timesteps",
        "_n_updates",
        "_episode_num",
        "_current_progress_remaining",
        "_total_timesteps",
        "ep_info_buffer",
        "ep_success_buffer",
    ):
        if hasattr(source, name):
            setattr(model, name, deepcopy(getattr(source, name)))
    for name, value in vars(source).items():
        if name.startswith("experiment_"):
            setattr(model, name, deepcopy(value))
    verification = check_ppo_input_transfer(source, model, payload=not is_fine_error)
    transfer = dict(
        version=(
            "ppo_fine_error_transfer_v1"
            if is_fine_error
            else "ppo_state26_to_displacement29_v1"
        ),
        source_checkpoint=str(args.resume),
        source_global_steps=int(source.num_timesteps),
        source_observation_size=source.observation_space.shape[0],
        destination_observation_size=env.observation_space.shape[0],
        source_feature_size=old_size,
        destination_feature_size=expected_size,
        actor_and_critic_preserved=True,
        optimizer_state_preserved=True,
        new_input_weights="zero",
        new_input_optimizer_moments="zero",
        **verification,
    )
    if is_fine_error:
        transfer["fine_error_gain"] = float(fine_error_gain)
        model.experiment_fine_error_input_transfer = transfer
    else:
        model.experiment_payload_input_transfer = transfer
    print(
        f"PPO {'fine-error' if is_fine_error else 'payload'} transfer: "
        f"{old_size} -> {expected_size} features; actor/critic/Adam history preserved; "
        f"max initial action difference={verification['max_initial_action_difference']:.3g}",
        flush=True,
    )
    return model


def expand_ppo_payload_inputs(args, env, output, settings):
    return expand_ppo_inputs(args, env, output, settings)


def create_or_load_model(args, env, output, settings):
    """Create a policy, or restore it and apply the supported tuning overrides.

    Resume applies the selected learning rate and PPO epoch count. Gamma and
    GAE lambda change only with their explicit command-line overrides. Other
    settings, including architecture, come from the checkpoint when resuming.
    """
    algorithm = getattr(args, "algorithm", "ppo")
    validate_payload_transfer(args)
    validate_fine_error_options(args)
    algorithm_class = {"ppo": PPO, "sac": SAC, "pqn": PQN}[algorithm]
    reward_version = getattr(args, "reward_version", "R1")
    reward_configuration(reward_version)
    if algorithm == "pqn":
        model = create_or_load_pqn(args, env, output, settings)
    elif args.resume:
        if getattr(args, "expand_payload_inputs", False):
            model = expand_ppo_payload_inputs(args, env, output, settings)
        elif getattr(args, "expand_fine_error_inputs", False):
            model = expand_ppo_inputs(args, env, output, settings, args.fine_error)
        else:
            model = algorithm_class.load(args.resume, env=env, device="cpu")
        requested_gain = getattr(args, "fine_error", None)
        if requested_gain is not None and (
            fine_error_configuration(model)["fine_error_gain"] != float(requested_gain)
        ):
            raise ValueError(
                "--fine-error cannot silently change a resumed policy; "
                "convert an original flat PPO with --expand-fine-error-inputs, "
                "or resume using its saved gain"
            )
        # SB3 reseeds generators but does not update the saved seed attribute.
        model.seed = args.seed
        model.set_random_seed(args.seed)
        model.tensorboard_log = str(output / "tensorboard")
        model.learning_rate = settings["learning_rate"]
        model.lr_schedule = lambda _: settings["learning_rate"]
        if algorithm == "ppo":
            model.n_epochs = settings["n_epochs"]
            if getattr(args, "ppo_gamma", None) is not None:
                # SB3's rollout buffer owns the gamma used by GAE/returns too.
                model.gamma = settings["gamma"]
                model.rollout_buffer.gamma = settings["gamma"]
            if getattr(args, "ppo_gae_lambda", None) is not None:
                # Updating only the model would leave return estimation unchanged.
                model.gae_lambda = settings["gae_lambda"]
                model.rollout_buffer.gae_lambda = settings["gae_lambda"]
        else:
            previous_reward = getattr(model, "experiment_reward_version", "R1")
            if previous_reward != reward_version:
                if getattr(args, "replay_buffer", None):
                    raise ValueError(
                        "A SAC replay buffer from a different reward cannot be reused"
                    )
                # Model loading starts with an empty buffer. Ignore old siblings
                # containing rewards from the previous experiment.
                model.learning_starts = (
                    model.num_timesteps + settings["learning_starts"]
                )
                print(
                    "SAC reward changed: starting fresh replay experience.", flush=True
                )
            else:
                restore_sac_replay(model, args, settings)
    else:
        model = algorithm_class(
            "MlpPolicy",
            env,
            seed=args.seed,
            device="cpu",
            verbose=1,
            tensorboard_log=str(output / "tensorboard"),
            **settings,
        )
        if algorithm == "ppo":
            # Start PPO's mean action at the known loaded hover trim.
            with torch.no_grad():
                model.policy.action_net.weight.zero_()
                model.policy.action_net.bias.zero_()
        if getattr(args, "observe_payload", False):
            initialize_displacement_inputs(model, algorithm)
    if reward_version in ("R4", "R4_scaled") and model.gamma > R4_AUDITED_MAX_GAMMA:
        raise ValueError(
            f"{reward_version} requires gamma <= {R4_AUDITED_MAX_GAMMA} for its calibrated "
            "failure-cost bound. For PPO, supply --ppo-gamma 0.9995 or lower."
        )
    # SB3 saves this plain metadata attribute alongside the model parameters.
    model.experiment_reward_version = reward_version
    model.experiment_observe_payload = bool(getattr(args, "observe_payload", False))
    model.experiment_observation_version = observation_configuration(
        model.experiment_observe_payload
    )["observation_version"]
    model.experiment_policy_features = fine_error_configuration(model)
    return model


def create_or_load_pqn(args, env, output, settings):
    """Use PQN checkpoints with the same validation and accounting interfaces."""
    if args.resume:
        model = PQN.load(args.resume, env=env, device="cpu")
        requested_gain = getattr(args, "fine_error", None)
        if requested_gain is not None and fine_error_configuration(model)[
            "fine_error_gain"
        ] != float(requested_gain):
            raise ValueError(
                "PQN --resume must use the saved FineError gain and observation layout"
            )
        for option, name in PQN_OPTIONS.items():
            if getattr(args, option, None) is not None:
                if (
                    name == "noise_decay_fraction"
                    and settings[name] != model.noise_decay_fraction
                ):
                    raise ValueError(
                        "PQN resume preserves its noise schedule; "
                        "noise_decay_fraction cannot change mid-run"
                    )
                setattr(model, name, settings[name])
        if args.learning_rate is not None:
            model.learning_rate = settings["learning_rate"]
            model.lr_schedule = lambda _: settings["learning_rate"]
        model.gae_lambda = model.q_lambda
        model.rollout_buffer = PQNRolloutBuffer(
            model.n_steps,
            model.observation_space,
            model.action_space,
            device=model.device,
            gamma=model.gamma,
            gae_lambda=model.q_lambda,
            n_envs=model.n_envs,
        )
        model.seed = args.seed
        model.set_random_seed(args.seed)
        model.tensorboard_log = str(output / "tensorboard")
    else:
        model = PQN(
            "MlpPolicy",
            env,
            seed=args.seed,
            device="cpu",
            verbose=1,
            tensorboard_log=str(output / "tensorboard"),
            **settings,
        )
        if getattr(args, "observe_payload", False):
            initialize_displacement_inputs(model, "pqn")
    return model


def initialize_displacement_inputs(model, algorithm):
    """Start fresh oracle inputs with zero weights; learn them after shifts.

    Centered warm-up always supplies zero displacement. Zero initialization avoids
    arbitrary untrained responses when these inputs first become nonzero. Never
    call this on a resumed model. SAC critic action columns remain untouched.
    """
    if algorithm == "ppo":
        networks = [
            model.policy.mlp_extractor.policy_net,
            model.policy.mlp_extractor.value_net,
        ]
    elif algorithm == "pqn":
        networks = [model.policy.actor, model.policy.critic]
    else:
        networks = [
            model.actor.latent_pi,
            *model.critic.q_networks,
            *model.critic_target.q_networks,
        ]
    with torch.no_grad():
        for network in networks:
            first_linear = next(
                layer
                for layer in network.modules()
                if isinstance(layer, torch.nn.Linear)
            )
            first_linear.weight[
                :, BASE_OBSERVATION_SIZE : BASE_OBSERVATION_SIZE + 3
            ].zero_()


def save_training_state(model, path, algorithm):
    """Save the policy/optimizer and, for SAC, its replay experience."""
    model.save(path)
    if algorithm == "sac":
        replay_path = path.with_name(path.name + "_replay_buffer.pkl")
        model.save_replay_buffer(replay_path)


def validation_hover_rmse(df, duration_s, control_hz):
    """Position RMSE over seconds 2 through the horizon, including failure tails.

    Missing samples after an early termination are assigned 5 m error. This
    prevents an early crash from receiving a favorable short-flight average.
    It changes checkpoint assessment, not the environment's training reward.
    """
    first_tick = int(np.ceil(VALIDATION_START_S * control_hz))
    last_tick = int(np.ceil(duration_s * control_hz))
    expected = last_tick - first_tick + 1
    if expected <= 0:
        raise ValueError("Validation duration must exceed its RMSE start time")
    ticks = np.rint(df["time"].to_numpy() * control_hz).astype(int)
    mask = (ticks >= first_tick) & (ticks <= last_tick)
    positions = df.loc[mask, ["x", "y", "z"]].to_numpy()
    targets = df.loc[mask, ["target_x", "target_y", "target_z"]].to_numpy()
    squared_error = float(np.sum((positions - targets) ** 2))
    missing = max(0, expected - int(np.count_nonzero(mask)))
    return float(
        np.sqrt((squared_error + missing * MAX_POSITION_ERROR_M**2) / expected)
    )


def figure8_validation_configuration(
    duration_s, hover_suite="mixed", selection="physical"
):
    """Keep the reference geometry and an explicit selection rule."""
    from PID_delta_CoG import TAKEOFF_TIME, FLIGHT_DURATION

    if (
        not math.isfinite(duration_s)
        or duration_s < TAKEOFF_TIME + FLIGHT_DURATION + DWELL_S
    ):
        raise ValueError("Figure-eight validation needs the full path and final dwell")
    if selection not in FIGURE8_SELECTION_RULES:
        raise ValueError(f"selection must be one of {FIGURE8_SELECTION_RULES}")
    if selection == "original_reward":
        rule = [
            "maximize the original-reward (R1) return of the centered figure-eight "
            "validation flight, failure penalty included (report SAC rule)"
        ]
    elif selection == "shifted_reward":
        rule = [
            "maximize the mean original-reward (R1) return of the shifted figure-eight "
            "validation flights (sizes, directions and times of SHIFT_SELECTION_CASES)"
        ]
    else:
        rule = [
            "maximize survival across all validation cases",
            "then minimize centered figure-eight moving-path RMSE",
        ]
    cases = [
        dict(
            case_id="figure8_centered",
            role="primary",
            trajectory="figure8",
            payload_mass=0.008,
            shift=False,
            shift_time=HOVER_SHIFT_TIME_S,
            payload_displacement=[0.0, -0.0075, -0.006],
        ),
        dict(
            case_id="figure8_shifted",
            role="shift_check",
            trajectory="figure8",
            payload_mass=0.008,
            shift=True,
            shift_time=HOVER_SHIFT_TIME_S,
            payload_displacement=[0.0, -0.0075, -0.006],
        ),
    ]
    if selection == "shifted_reward":
        for (
            size,
            angle,
            time_s,
        ) in SHIFT_SELECTION_CASES:  # 6.5 g, SAC's validation mass
            direction = math.radians(angle)
            cases.append(
                dict(
                    case_id=f"figure8_shift_{size}mm_{angle}deg",
                    role="shift_selection",
                    trajectory="figure8",
                    payload_mass=0.0065,
                    shift=True,
                    shift_time=float(time_s),
                    payload_displacement=[
                        size / 1000 * math.cos(direction),
                        size / 1000 * math.sin(direction),
                        -0.006,
                    ],
                )
            )
    for case in hover_validation_cases(hover_suite):
        cases.append(
            dict(
                case,
                case_id="hover_" + case["case_id"],
                role="hover_retention",
                trajectory="hover",
            )
        )
    return dict(
        version="figure8_centered_tracking_v1",
        seed=10000,
        primary_case_id="figure8_centered",
        hover_validation_suite=hover_suite,
        moving_interval_s=[TAKEOFF_TIME, TAKEOFF_TIME + FLIGHT_DURATION],
        moving_interval_end_exclusive=True,
        missing_tracking_sample_error_m=MAX_POSITION_ERROR_M,
        selection_rule=selection,
        checkpoint_selection=rule,
        hover_accuracy_is_monitored_not_a_selection_constraint=True,
        cases=cases,
    )


def validation_tracking_rmse(df, control_hz):
    """Use the full moving interval; missing samples carry the 5 m error cap."""
    from PID_delta_CoG import TAKEOFF_TIME, FLIGHT_DURATION

    first_tick = int(np.ceil(TAKEOFF_TIME * control_hz - 1e-9))
    last_tick = int(np.ceil((TAKEOFF_TIME + FLIGHT_DURATION) * control_hz - 1e-9))
    expected = last_tick - first_tick
    if expected <= 0:
        raise ValueError("Moving path must contain control samples")
    ticks = np.rint(df["time"].to_numpy() * control_hz).astype(int)
    mask = (ticks >= first_tick) & (ticks < last_tick)
    error = (
        df.loc[mask, ["x", "y", "z"]].to_numpy()
        - df.loc[mask, ["target_x", "target_y", "target_z"]].to_numpy()
    )
    missing = max(0, expected - int(np.count_nonzero(mask)))
    return float(
        np.sqrt(
            (float(np.sum(error**2)) + missing * MAX_POSITION_ERROR_M**2) / expected
        )
    )


class HoverValidationCallback(BaseCallback):
    """Evaluate the selected fixed suite and retain its best policy."""

    def __init__(
        self,
        output,
        duration_s,
        eval_every=VALIDATION_EVERY_STEPS,
        reward_version="R1",
        observe_payload=False,
        validation_suite="mixed",
        keep_validated_models=False,
    ):
        super().__init__(verbose=1)
        # Keep a copy of every validated policy, so the best one up to any step
        # can be chosen afterwards (select_checkpoint.py).
        self.keep_validated_models = bool(keep_validated_models)
        self.output = Path(output)
        self.duration_s = duration_s
        self.reward_version = reward_version
        self.observe_payload = bool(observe_payload)
        self.validation_suite = validation_suite
        reward_configuration(reward_version)
        self.eval_every = eval_every
        self.cases = hover_validation_cases(validation_suite)
        self.best_key = None
        self.start_step = 0
        self.last_eval_step = 0
        self.validation_interactions = 0

    def _on_training_start(self):
        self.start_step = int(self.model.num_timesteps)
        self.last_eval_step = self.start_step
        # The incoming checkpoint is eligible to remain best if training degrades.
        self._validate("initial")

    def _on_step(self):
        if self.num_timesteps - self.last_eval_step >= self.eval_every:
            self._validate("periodic")
            self.last_eval_step = int(self.num_timesteps)
        return True

    def _on_training_end(self):
        # PPO's last policy update occurs after its last on-step evaluation.
        self._validate("final")

    def _keep_validated_model(self, step, phase):
        if self.keep_validated_models:
            destination = self.output / "validated_models"
            destination.mkdir(parents=True, exist_ok=True)
            # The phase keeps a final policy from overwriting a periodic one at the same step.
            self.model.save(destination / f"step_{step}_{phase}")

    @staticmethod
    def _append_csv(path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        needs_header = not path.exists() or path.stat().st_size == 0
        with path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            if needs_header:
                writer.writeheader()
            writer.writerows(rows)

    def _validate(self, phase):
        step = int(self.model.num_timesteps)
        rows = []
        for case in self.cases:
            kwargs = {k: v for k, v in case.items() if k != "case_id"}
            env = DronePayloadEnv(
                trajectory="hover",
                training=False,
                duration=self.duration_s,
                reward_version=self.reward_version,
                observe_payload=self.observe_payload,
                **kwargs,
            )
            telemetry = []
            episode_return = 0.0
            try:
                observation, info = env.reset(seed=10000)
                while True:
                    action, _ = self.model.predict(observation, deterministic=True)
                    observation, reward, terminated, truncated, info = env.step(action)
                    state, target = info["state"], info["target"]
                    telemetry.append(
                        dict(
                            time=info["time"],
                            x=state[0],
                            y=state[1],
                            z=state[2],
                            target_x=target[0],
                            target_y=target[1],
                            target_z=target[2],
                            vx=state[10],
                            vy=state[11],
                            vz=state[12],
                            roll=state[7],
                            pitch=state[8],
                        )
                    )
                    episode_return += reward
                    if terminated or truncated:
                        break
                df = pd.DataFrame(telemetry)
                self.validation_interactions += len(df)
                metrics = hover_recovery_metrics(
                    df,
                    actual_shift_time=env.actual_shift_time,
                    duration_s=self.duration_s,
                    failed=info["failed"],
                    control_hz=env.control_hz,
                )
                rows.append(
                    dict(
                        global_steps=step,
                        additional_steps=step - self.start_step,
                        phase=phase,
                        reward_version=self.reward_version,
                        validation_suite=self.validation_suite,
                        **observation_configuration(self.observe_payload),
                        case_id=case["case_id"],
                        shift=case["shift"],
                        payload_mass_kg=case["payload_mass"],
                        payload_displacement_m=case["payload_displacement"],
                        scheduled_shift_time_s=case["shift_time"],
                        actual_shift_time_s=env.actual_shift_time,
                        episode_return=float(episode_return),
                        failed=bool(info["failed"]),
                        duration_s=float(df.time.iloc[-1]),
                        final_error_m=float(info["position_error"]),
                        validation_rmse_m=validation_hover_rmse(
                            df, self.duration_s, env.control_hz
                        ),
                        **metrics,
                    )
                )
            finally:
                env.close()
        aggregate = balanced_hover_validation(rows, self.validation_suite)
        report = dict(
            global_steps=step,
            additional_steps=step - self.start_step,
            phase=phase,
            reward_version=self.reward_version,
            validation_suite=self.validation_suite,
            **observation_configuration(self.observe_payload),
            **aggregate,
        )
        self._append_csv(self.output / "evaluation" / "validation_cases.csv", rows)
        self._append_csv(
            self.output / "evaluation" / "validation_summary.csv", [report]
        )
        self._keep_validated_model(step, phase)
        for key in (
            "centered_success_rate",
            "shifted_recovery_rate",
            "balanced_success_rate",
            "balanced_validation_rmse_m",
        ):
            if aggregate[key] is not None:
                self.logger.record("validation/" + key, aggregate[key])
        key = tuple(aggregate["selection_key"])
        if self.best_key is None or key > self.best_key:
            self.best_key = key
            best = self.output / "best"
            best.mkdir(parents=True, exist_ok=True)
            self.model.save(best / "best_model")
            with (best / "validation.json").open("w", encoding="utf-8") as file:
                json.dump(dict(report, cases=rows), file, indent=2, allow_nan=False)
            print(
                f"Saved best model on the {self.validation_suite} hover suite.",
                flush=True,
            )
        print("HOVER VALIDATION " + json.dumps(report), flush=True)


class Figure8ValidationCallback(HoverValidationCallback):
    """Select by physical trajectory metrics and report hover retention."""

    def __init__(
        self,
        output,
        duration_s,
        reward_version="R5",
        observe_payload=False,
        validation_suite="mixed",
        eval_every=VALIDATION_EVERY_STEPS,
        selection="physical",
        keep_validated_models=False,
    ):
        super().__init__(
            output,
            duration_s,
            eval_every=eval_every,
            reward_version=reward_version,
            observe_payload=observe_payload,
            validation_suite=validation_suite,
            keep_validated_models=keep_validated_models,
        )
        self.configuration = figure8_validation_configuration(
            duration_s, validation_suite, selection
        )
        self.selection = selection
        self.cases = self.configuration["cases"]
        self.trajectory_validation_interactions = 0

    def _rollout_case(self, case, phase):
        from PID_delta_CoG import get_trajectory_velocity

        env = DronePayloadEnv(
            trajectory=case["trajectory"],
            training=False,
            duration=self.duration_s,
            reward_version=self.reward_version,
            observe_payload=self.observe_payload,
            **{
                key: case[key]
                for key in (
                    "payload_mass",
                    "shift",
                    "shift_time",
                    "payload_displacement",
                )
            },
        )
        telemetry = []
        episode_return = 0.0
        # The reward does not affect the flight, so the R1 return of the same flight
        # is recomputed from its samples exactly as DronePayloadEnv.step does.
        original_reward_return = 0.0
        try:
            observation, info = env.reset(seed=self.configuration["seed"])
            while True:
                action, _ = self.model.predict(observation, deterministic=True)
                observation, reward, terminated, truncated, info = env.step(action)
                state, target = info["state"], info["target"]
                telemetry.append(
                    dict(
                        time=info["time"],
                        x=state[0],
                        y=state[1],
                        z=state[2],
                        target_x=target[0],
                        target_y=target[1],
                        target_z=target[2],
                        vx=state[10],
                        vy=state[11],
                        vz=state[12],
                        roll=state[7],
                        pitch=state[8],
                    )
                )
                episode_return += reward
                original_reward_return += compute_control_reward(
                    state[:3] - target,
                    state[10:13]
                    - get_trajectory_velocity(case["trajectory"], info["time"]),
                    state[7:9],
                    np.clip(np.asarray(action, dtype=float), -1, 1),
                    env.dt,
                    reward_version="R1",
                ) - (1.0 if info["failed"] else 0.0)
                if terminated or truncated:
                    break
            df = pd.DataFrame(telemetry)
            self.validation_interactions += len(df)
            is_hover = case["trajectory"] == "hover"
            if not is_hover:
                self.trajectory_validation_interactions += len(df)
            error = np.linalg.norm(
                df[["x", "y", "z"]].to_numpy()
                - df[["target_x", "target_y", "target_z"]].to_numpy(),
                axis=1,
            )
            speed = np.linalg.norm(df[["vx", "vy", "vz"]].to_numpy(), axis=1)
            dwell = int(np.ceil(DWELL_S * env.control_hz - 1e-9)) + 1
            survived = bool(
                not info["failed"] and df.time.iloc[-1] >= self.duration_s - 1e-9
            )
            row = dict(
                global_steps=int(self.model.num_timesteps),
                additional_steps=int(self.model.num_timesteps) - self.start_step,
                phase=phase,
                reward_version=self.reward_version,
                validation_suite=self.configuration["version"],
                **observation_configuration(self.observe_payload),
                case_id=case["case_id"],
                role=case["role"],
                trajectory=case["trajectory"],
                shift=case["shift"],
                payload_mass_kg=case["payload_mass"],
                payload_displacement_m=case["payload_displacement"],
                scheduled_shift_time_s=case["shift_time"],
                actual_shift_time_s=env.actual_shift_time,
                episode_return=float(episode_return),
                original_reward_return=float(original_reward_return),
                failed=bool(info["failed"]),
                duration_s=float(df.time.iloc[-1]),
                survived=survived,
                final_error_m=float(error[-1]),
                final_speed_m_s=float(speed[-1]),
                final_settled=bool(
                    survived
                    and len(df) >= dwell
                    and np.all(error[-dwell:] < POSITION_TOL_M)
                    and np.all(speed[-dwell:] < SPEED_TOL_M_S)
                ),
                tracking_rmse_m=None
                if is_hover
                else validation_tracking_rmse(df, env.control_hz),
                validation_rmse_m=(
                    validation_hover_rmse(df, self.duration_s, env.control_hz)
                    if is_hover
                    else None
                ),
            )
            if is_hover:
                row.update(
                    hover_recovery_metrics(
                        df,
                        actual_shift_time=env.actual_shift_time,
                        duration_s=self.duration_s,
                        failed=info["failed"],
                        control_hz=env.control_hz,
                    )
                )
            return row
        finally:
            env.close()

    def _validate(self, phase):
        rows = [self._rollout_case(case, phase) for case in self.cases]
        primary = next(row for row in rows if row["role"] == "primary")
        shifted = next(row for row in rows if row["role"] == "shift_check")
        hover = balanced_hover_validation(
            [row for row in rows if row["role"] == "hover_retention"],
            self.validation_suite,
        )
        survival = float(np.mean([row["survived"] for row in rows]))
        if self.selection == "original_reward":
            key = (primary["original_reward_return"],)
        elif self.selection == "shifted_reward":
            key = (
                float(
                    np.mean(
                        [
                            row["original_reward_return"]
                            for row in rows
                            if row["role"] == "shift_selection"
                        ]
                    )
                ),
            )
        else:
            key = (survival, -primary["tracking_rmse_m"])
        report = dict(
            global_steps=int(self.model.num_timesteps),
            additional_steps=int(self.model.num_timesteps) - self.start_step,
            phase=phase,
            reward_version=self.reward_version,
            validation_suite=self.configuration["version"],
            **observation_configuration(self.observe_payload),
            evaluated_cases=len(rows),
            suite_survival_rate=survival,
            primary_tracking_rmse_m=primary["tracking_rmse_m"],
            primary_original_reward_return=primary["original_reward_return"],
            primary_episode_return=primary["episode_return"],
            selection_rule=self.selection,
            primary_final_error_m=primary["final_error_m"],
            primary_final_settled=primary["final_settled"],
            shifted_tracking_rmse_m=shifted["tracking_rmse_m"],
            shifted_final_error_m=shifted["final_error_m"],
            shifted_final_settled=shifted["final_settled"],
            hover_centered_success_rate=hover["centered_success_rate"],
            hover_shifted_recovery_rate=hover["shifted_recovery_rate"],
            hover_balanced_validation_rmse_m=hover["balanced_validation_rmse_m"],
            selection_key=list(key),
        )
        # Hover rows have additional recovery fields; retain their complete
        # schema without pretending those recovery metrics apply to tracking.
        fields = list(dict.fromkeys(field for row in rows for field in row))
        complete_rows = [{field: row.get(field) for field in fields} for row in rows]
        self._append_csv(self.output / "evaluation/validation_cases.csv", complete_rows)
        self._append_csv(self.output / "evaluation/validation_summary.csv", [report])
        self._keep_validated_model(int(self.model.num_timesteps), phase)
        self.logger.record(
            "validation/figure8_centered_tracking_rmse_m", primary["tracking_rmse_m"]
        )
        self.logger.record(
            "validation/figure8_centered_original_reward_return",
            primary["original_reward_return"],
        )
        self.logger.record("validation/suite_survival_rate", survival)
        self.logger.record(
            "validation/hover_centered_success_rate", hover["centered_success_rate"]
        )
        if hover["shifted_recovery_rate"] is not None:
            self.logger.record(
                "validation/hover_shifted_recovery_rate", hover["shifted_recovery_rate"]
            )
        if self.best_key is None or key > self.best_key:
            self.best_key = key
            destination = self.output / "best"
            destination.mkdir(parents=True, exist_ok=True)
            self.model.save(destination / "best_model")
            with (destination / "validation.json").open("w", encoding="utf-8") as file:
                json.dump(
                    dict(
                        report,
                        validation_configuration=self.configuration,
                        cases=complete_rows,
                    ),
                    file,
                    indent=2,
                    allow_nan=False,
                )
            print(
                "Saved best model using "
                + {
                    "original_reward": "the centered figure-eight original-reward return.",
                    "shifted_reward": "the mean original-reward return of the shifted figure-eights.",
                }.get(self.selection, "figure-eight survival and moving-path RMSE."),
                flush=True,
            )
        print("FIGURE8 VALIDATION " + json.dumps(report), flush=True)


def train(args):
    algorithm = getattr(args, "algorithm", "ppo")
    validate_payload_transfer(args)
    reset_configuration = training_reset_configuration(args)
    settings = get_algorithm_settings(args)
    reward_version = getattr(args, "reward_version", "R1")
    reward_configuration(reward_version)
    observe_payload = bool(getattr(args, "observe_payload", False))
    validation_suite = getattr(args, "validation_suite", "mixed")
    hover_validation_cases(validation_suite)
    selection = getattr(args, "selection", "physical")
    figure8_validation = (
        figure8_validation_configuration(args.duration, validation_suite, selection)
        if args.trajectory == "figure8"
        else None
    )
    replay_option = getattr(args, "replay_buffer", None)
    if replay_option and (algorithm != "sac" or not args.resume):
        raise ValueError("--replay-buffer requires --algorithm sac and --resume")
    # Training threads for the network updates (environment stepping is unaffected).
    torch.set_num_threads(getattr(args, "torch_threads", 1))
    if args.output is None:
        args.output = f"runs/{algorithm}_{args.trajectory}"
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if args.trajectory == "hover":
        minimum = (
            TRAIN_SHIFT_TIME_S[1] + DWELL_S
            if args.shift
            else VALIDATION_SHIFT_TIME_S + DWELL_S
        )
        if args.duration <= minimum:
            raise ValueError(
                f"Hover training/validation requires --duration >{minimum:g}"
            )
    env = make_vec_env(
        DronePayloadEnv,
        n_envs=args.envs,
        seed=args.seed,
        env_kwargs=dict(
            trajectory=args.trajectory,
            training=True,
            shift=args.shift,
            duration=args.duration,
            reward_version=reward_version,
            observe_payload=observe_payload,
            near_target_probability=reset_configuration[
                "near_target_episode_probability"
            ],
            random_shift_mm=getattr(args, "random_shift_mm", 0.0),
            training_scenarios=(
                TRAINING_SCENARIOS_VERSION if args.trajectory == "hover" else "legacy"
            ),
        ),
        monitor_dir=str(output / "monitor"),
        # 'subproc': one process per environment. 'batched': --workers processes,
        # each stepping a group of environments. 'dummy': all in this process.
        vec_env_cls={
            "dummy": DummyVecEnv,
            "subproc": SubprocVecEnv,
            "batched": BatchedSubprocVecEnv,
        }[getattr(args, "vec_env", "dummy")],
        vec_env_kwargs=(
            dict(n_workers=getattr(args, "workers", None))
            if getattr(args, "vec_env", "dummy") == "batched"
            else None
        ),
    )
    evaluation = None
    model = None
    try:
        if args.trajectory == "line":
            evaluation = Monitor(
                DronePayloadEnv(
                    trajectory=args.trajectory,
                    shift=args.shift,
                    duration=args.duration,
                    reward_version=reward_version,
                    observe_payload=observe_payload,
                )
            )
            evaluation.reset(seed=10000)
        model = create_or_load_model(args, env, output, settings)
        model.experiment_training_resets = reset_configuration
        model.experiment_trajectory_validation = figure8_validation
        message = (
            f"{algorithm.upper()} | learning_rate={model.learning_rate}"
            f" | reward={reward_version}"
            f" | observations={observation_configuration(observe_payload)['observation_size']}"
        )
        if algorithm == "ppo":
            message += (
                f" | n_epochs={model.n_epochs} | gamma={model.gamma}"
                f" | gae_lambda={model.gae_lambda}"
            )
        elif algorithm == "pqn":
            message += (
                f" | n_epochs={model.n_epochs} | gamma={model.gamma}"
                f" | q_lambda={model.q_lambda} | rollout={model.n_steps}x{args.envs}"
            )
        message += (
            f" | fine_error_gain={fine_error_configuration(model)['fine_error_gain']}"
        )
        print(message, flush=True)
        if args.trajectory == "hover":
            probability = TRAIN_SHIFT_PROBABILITY if args.shift else 0.0
            print(
                f"Hover recipe: {TRAINING_SCENARIOS_VERSION} | "
                f"shift probability={probability:.0%} | "
                f"validation suite={validation_suite} | "
                f"validation cases={len(hover_validation_cases(validation_suite))}",
                flush=True,
            )
            if reset_configuration["near_target_episode_probability"]:
                print(
                    "Training reset mix: "
                    f"{reset_configuration['normal_episode_probability']:.0%} normal episodes, "
                    f"{reset_configuration['near_target_episode_probability']:.0%} "
                    "near-target episodes with an already-offset payload. "
                    "Validation keeps standard ground starts.",
                    flush=True,
                )
        elif figure8_validation is not None and selection == "original_reward":
            print(
                "Figure-eight validation: highest original-reward (R1) return on the "
                "centered 8 g figure-eight (report SAC rule); shifted trajectory and "
                "hover retention are also recorded. Incoming and final policies are "
                "evaluated.",
                flush=True,
            )
        elif figure8_validation is not None and selection == "shifted_reward":
            print(
                "Figure-eight validation: highest mean original-reward (R1) return on the "
                f"{len(SHIFT_SELECTION_CASES)} shifted 6.5 g figure-eights (size, direction, time: "
                f"{SHIFT_SELECTION_CASES}); centered and hover flights are also recorded.",
                flush=True,
            )
        elif figure8_validation is not None:
            print(
                "Figure-eight validation: survival across all cases, then centered "
                "moving-path RMSE at 8 g; shifted trajectory and hover retention "
                "are also recorded. Incoming and final policies are evaluated.",
                flush=True,
            )

        configuration = dict(
            vars(args), algorithm=algorithm, algorithm_settings=settings
        )
        configuration["effective_model_settings"] = {
            name: getattr(model, name) for name in settings if name != "policy_kwargs"
        }
        configuration["effective_model_settings"]["policy_kwargs"] = model.policy_kwargs
        if algorithm == "pqn":
            configuration["pqn_implementation"] = dict(
                version="continuous_pqn_pytorch_pilot_v1",
                critics=1,
                normalization="LayerNorm",
                optimizer="RAdam",
                target_networks=False,
                replay_buffer=False,
                bootstrap="sampled_behavior_Q_lambda",
                time_limits="bootstrap_terminal_observation_and_cut_trace",
                exploration_schedule="saved_absolute_interaction_horizon",
                source="https://mttga.github.io/posts/pqn_continuous/",
                performance_status="pilot; drone learning performance unestablished",
            )
        configuration["effective_learning_starts"] = getattr(
            model, "learning_starts", None
        )
        configuration["protocol_version"] = PROTOCOL_VERSION
        configuration["reward_version"] = reward_version
        configuration["reward_configuration"] = reward_configuration(reward_version)
        configuration["observation_configuration"] = observation_configuration(
            observe_payload
        )
        configuration["payload_input_transfer"] = getattr(
            model, "experiment_payload_input_transfer", None
        )
        configuration["policy_feature_configuration"] = fine_error_configuration(model)
        configuration["fine_error_input_transfer"] = getattr(
            model, "experiment_fine_error_input_transfer", None
        )
        configuration["training_resets"] = reset_configuration
        if figure8_validation is not None:
            configuration["trajectory_validation"] = figure8_validation
            configuration["checkpoint_selection"] = figure8_validation[
                "checkpoint_selection"
            ]
            configuration["training_distribution"] = dict(
                payload_mass_kg=TRAIN_PAYLOAD_MASS_KG,
                shift_probability=0.75 if args.shift else 0.0,
                training_scenarios_version="legacy_nonhover_v1",
                near_target_episode_probability=0.0,
            )
        if args.trajectory == "hover":
            configuration["training_scenarios_version"] = TRAINING_SCENARIOS_VERSION
            configuration["training_distribution"] = dict(
                payload_mass_kg=TRAIN_PAYLOAD_MASS_KG,
                shift_probability=TRAIN_SHIFT_PROBABILITY if args.shift else 0.0,
                shift_time_s=TRAIN_SHIFT_TIME_S,
                horizontal_shift_mm=TRAIN_HORIZONTAL_SHIFT_MM,
                directions=["plus_x", "minus_x", "plus_y", "minus_y"],
                vertical_shift_mm=TRAIN_VERTICAL_SHIFT_MM,
            )
            if reset_configuration["near_target_episode_probability"]:
                configuration["training_distribution"]["shift_probability_scope"] = (
                    "normal ground-start episodes; near-target episodes are already offset"
                )
            configuration["validation_suite"] = validation_suite
            configuration["validation_cases"] = hover_validation_cases(validation_suite)
            configuration["checkpoint_selection"] = [
                (
                    "maximize balanced centered-success/shifted-recovery rate"
                    if validation_suite == "mixed"
                    else "maximize centered success rate"
                ),
                "then maximize suite survival rate",
                "then minimize suite fixed-horizon hover RMSE",
            ]
        with (output / "training_config.json").open("w") as file:
            json.dump(configuration, file, indent=2, default=str)
        callbacks = [
            CheckpointCallback(
                save_freq=max(1, 100000 // args.envs),
                save_path=str(output / "checkpoints"),
                name_prefix=algorithm,
                save_replay_buffer=algorithm == "sac",
            ),
            (
                HoverValidationCallback(
                    output,
                    args.duration,
                    reward_version=reward_version,
                    observe_payload=observe_payload,
                    validation_suite=validation_suite,
                    eval_every=getattr(
                        args, "validation_every", VALIDATION_EVERY_STEPS
                    ),
                    keep_validated_models=getattr(args, "keep_validated_models", False),
                )
                if args.trajectory == "hover"
                else Figure8ValidationCallback(
                    output,
                    args.duration,
                    reward_version=reward_version,
                    observe_payload=observe_payload,
                    validation_suite=validation_suite,
                    selection=selection,
                    eval_every=getattr(
                        args, "validation_every", VALIDATION_EVERY_STEPS
                    ),
                    keep_validated_models=getattr(args, "keep_validated_models", False),
                )
                if args.trajectory == "figure8"
                else EvalCallback(
                    evaluation,
                    best_model_save_path=str(output / "best"),
                    log_path=str(output / "evaluation"),
                    eval_freq=max(1, 50000 // args.envs),
                    n_eval_episodes=1,
                    deterministic=True,
                )
            ),
        ]
        start_counter = int(model.num_timesteps)
        start_clock = time.perf_counter()
        model.learn(
            total_timesteps=args.steps,
            callback=callbacks,
            reset_num_timesteps=not bool(args.resume),
            tb_log_name=args.trajectory,
        )
        elapsed_s = time.perf_counter() - start_clock
        save_training_state(model, output / "final_model", algorithm)
        validation_steps = sum(
            getattr(callback, "validation_interactions", 0) for callback in callbacks
        )
        trajectory_validation_steps = sum(
            getattr(callback, "trajectory_validation_interactions", 0)
            for callback in callbacks
        )
        with (output / "training_summary.json").open("w") as file:
            json.dump(
                dict(
                    reward_version=reward_version,
                    **observation_configuration(observe_payload),
                    payload_input_transfer=getattr(
                        model, "experiment_payload_input_transfer", None
                    ),
                    policy_feature_configuration=fine_error_configuration(model),
                    fine_error_input_transfer=getattr(
                        model, "experiment_fine_error_input_transfer", None
                    ),
                    training_resets=reset_configuration,
                    training_reset_counts_per_env=env.get_attr("training_reset_counts"),
                    validation_suite=(
                        figure8_validation["version"]
                        if figure8_validation is not None
                        else validation_suite
                        if args.trajectory == "hover"
                        else None
                    ),
                    trajectory_validation=figure8_validation,
                    training_wall_time_s_including_validation=elapsed_s,
                    actual_additional_training_steps=int(model.num_timesteps)
                    - start_counter,
                    final_global_step=int(model.num_timesteps),
                    pqn_training_metrics=(
                        model.last_train_metrics if algorithm == "pqn" else None
                    ),
                    validation_interactions=validation_steps,
                    trajectory_validation_interactions=trajectory_validation_steps,
                    hover_validation_interactions=validation_steps
                    - trajectory_validation_steps,
                ),
                file,
                indent=2,
            )
    except KeyboardInterrupt:
        if model is not None:
            save_training_state(model, output / "interrupted_model", algorithm)
            print("Saved interrupted training state.", flush=True)
    finally:
        env.close()
        if evaluation is not None:
            evaluation.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=["ppo", "sac", "pqn"], default="ppo")
    parser.add_argument(
        "--trajectory", choices=["hover", "line", "figure8"], default="hover"
    )
    parser.add_argument("--steps", type=int, default=600000)
    parser.add_argument("--envs", type=int, default=4)
    parser.add_argument("--duration", type=float, default=EVALUATION_DURATION_S)
    parser.add_argument(
        "--shift",
        action="store_true",
        help="Enable disturbances; hover uses 50%% randomized shifted episodes",
    )
    parser.add_argument(
        "--near-target-probability",
        type=float,
        default=0.0,
        help="Training-only fraction of perturbed airborne hover starts with "
        "already-offset payloads; requires --trajectory hover --shift",
    )
    parser.add_argument(
        "--vec-env",
        choices=["dummy", "subproc", "batched"],
        default="dummy",
        help="subproc: one process per environment; batched: --workers "
        "processes, each stepping a group of environments",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Worker processes for --vec-env batched; default: CPU count",
    )
    parser.add_argument(
        "--validation-every",
        type=int,
        default=VALIDATION_EVERY_STEPS,
        help="Training steps between validations; default %(default)s",
    )
    parser.add_argument(
        "--torch-threads",
        type=int,
        default=1,
        help="PyTorch threads for network updates; default 1",
    )
    parser.add_argument(
        "--keep-validated-models",
        action="store_true",
        help="Save every validated policy under validated_models/ "
        "(about 0.1 MB each) for select_checkpoint.py",
    )
    parser.add_argument(
        "--random-shift-mm",
        type=float,
        default=0.0,
        help="Line or figure-eight training: every episode shifts the payload sideways by "
        "0 to this many mm in a random direction (6 mm down) at a random time in 0.5-10.5 s",
    )
    parser.add_argument(
        "--selection",
        choices=FIGURE8_SELECTION_RULES,
        default="physical",
        help="Figure-eight checkpoint rule; original_reward is the report SAC rule",
    )
    parser.add_argument("--resume", help="Checkpoint from the selected algorithm")
    parser.add_argument(
        "--replay-buffer", help="Optional SAC replay buffer for --resume"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Override learning_rate for the selected algorithm",
    )
    parser.add_argument(
        "--ppo-epochs",
        type=int,
        default=None,
        help="Override PPO n_epochs, including when resuming",
    )
    parser.add_argument(
        "--ppo-gamma",
        type=float,
        default=None,
        help="Override PPO discount factor; fresh default remains 0.995",
    )
    parser.add_argument(
        "--ppo-gae-lambda",
        type=float,
        default=None,
        help="Override PPO GAE lambda in [0, 1], including when resuming; fresh default remains 0.95",
    )
    pqn_options = parser.add_argument_group("Continuous PQN pilot settings")
    pqn_options.add_argument(
        "--pqn-lambda",
        type=float,
        default=None,
        help="Q(lambda) return mixing in [0, 1]; default 0.95",
    )
    pqn_options.add_argument(
        "--pqn-noise-start",
        type=float,
        default=None,
        help="Initial Gaussian exploration std in normalized action units; default 0.05",
    )
    pqn_options.add_argument(
        "--pqn-noise-end",
        type=float,
        default=None,
        help="Final exploration std; default 0.01",
    )
    pqn_options.add_argument(
        "--pqn-noise-decay-fraction",
        type=float,
        default=None,
        help="Fraction of the initial budget used to decay noise; default 0.5",
    )
    pqn_options.add_argument(
        "--pqn-actor-penalty-coefficient",
        type=float,
        default=None,
        help="Penalty strength for changes from rollout actor commands; default 1",
    )
    pqn_options.add_argument(
        "--pqn-actor-change-threshold",
        type=float,
        default=None,
        help="Mean normalized action change before the penalty applies; default 0.05",
    )
    pqn_options.add_argument(
        "--pqn-steps-per-env",
        type=int,
        default=None,
        help="Steps per environment in each rollout; default 64",
    )
    pqn_options.add_argument(
        "--pqn-batch-size",
        type=int,
        default=None,
        help="Optimization minibatch size; default 256",
    )
    pqn_options.add_argument(
        "--pqn-epochs",
        type=int,
        default=None,
        help="Updates over each recent rollout; default 4",
    )
    pqn_options.add_argument(
        "--pqn-gamma",
        type=float,
        default=None,
        help="PQN discount factor; default 0.995",
    )
    pqn_options.add_argument(
        "--pqn-common-noise-scale",
        type=float,
        default=None,
        help="Std of noise shared by all motors, as a multiple of the "
        "current noise std; default 0 (off)",
    )
    pqn_options.add_argument(
        "--pqn-noise-hold-steps",
        type=int,
        default=None,
        help="Control steps each shared-noise value is held; default 1",
    )
    pqn_options.add_argument(
        "--pqn-actor-delay-steps",
        type=int,
        default=None,
        help="Critic-only updates until this global step; default 0",
    )
    pqn_options.add_argument(
        "--pqn-actor-anchor-coefficient",
        type=float,
        default=None,
        help="Pull the actor toward a frozen copy of itself taken at the "
        "first update (e.g. a warm start); default 0 (off)",
    )
    parser.add_argument(
        "--reward-version",
        choices=REWARD_VERSIONS,
        default="R1",
        help="R1: original; R2/R3: position bonus; R4: tracking costs; R4_scaled: all R4 rewards times 0.01",
    )
    parser.add_argument(
        "--observe-payload",
        action="store_true",
        help="Append three current payload-displacement inputs (29 total)",
    )
    parser.add_argument(
        "--expand-payload-inputs",
        action="store_true",
        help="Transfer a resumed 26-input PPO into the 29-input payload policy",
    )
    parser.add_argument(
        "--fine-error",
        type=float,
        default=None,
        metavar="GAIN",
        help="Append tanh(GAIN * position error in metres) as policy features",
    )
    parser.add_argument(
        "--expand-fine-error-inputs",
        action="store_true",
        help="Convert a resumed flat PPO while preserving initial actor/critic outputs",
    )
    parser.add_argument(
        "--validation-suite",
        choices=VALIDATION_SUITES,
        default="mixed",
        help="centered for warm-up; mixed for the nine-case recovery suite",
    )
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    if args.steps <= 0 or args.envs <= 0:
        parser.error("steps and envs must be positive")
    if (
        args.validation_every <= 0
        or args.torch_threads <= 0
        or (args.workers is not None and args.workers <= 0)
    ):
        parser.error(
            "--validation-every, --torch-threads and --workers must be positive"
        )
    if args.workers is not None and args.vec_env != "batched":
        parser.error("--workers applies only to --vec-env batched")
    if args.replay_buffer and (args.algorithm != "sac" or not args.resume):
        parser.error("--replay-buffer requires --algorithm sac and --resume")
    try:
        get_algorithm_settings(args)
        validate_payload_transfer(args)
        training_reset_configuration(args)
    except ValueError as error:
        parser.error(str(error))
    train(args)


if __name__ == "__main__":
    main()
