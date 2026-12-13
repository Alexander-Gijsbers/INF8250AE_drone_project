"""Fly a saved SAC model (and the PID) on a list of test cases, without editing the team's files.

usage:   python test_case.py <model.zip> <output root> <cases.json>
example: python sac/code/test_case.py sac/models/reported_s10.zip results/sac/tests_reported_s10 sac/models/test_cases.json

Each case is a dictionary; every key but `name` is optional:
  name         output folder under the root (skipped when its comparison.csv already exists)
  trajectory   'all' (default), 'hover', 'line' or 'figure8'
  angle        direction of the sideways shift, degrees from +x in the drone's frame (standard 270)
  size         size of the sideways shift in mm (standard 7.5); the package still ends 20 mm below the drone
  moment       moment of the shift in s, 'std' (0.8 s on hover, 3.5 s on line and figure-8), or one value
               per trajectory: {"hover": .., "line": .., "figure8": ..}
  shift        false = the package stays centred
  mass         package mass in g (standard 6.5)
  duration     flight length in s (standard 14)
  path_time    seconds to fly the line and figure-8 paths (standard 8)
  pid_limit    PID correction limit (its default is 6000)
  input_factor informed models only: multiplies the displacement input (0 = input held at zero)
  mass_kg, position_m   exact package mass (kg) and position after the shift (m, 3 numbers); they
               replace mass, angle and size, and are used by the random scenarios
A model trained with --payload-obs (29 inputs) also receives the package displacement, computed by
train.payload_displacement exactly as in training. Everything else is evaluate.py unchanged.
"""

import json
import sys
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC

import drone_env
import evaluate
import PID_delta_CoG

model, root, cases = sys.argv[1], Path(sys.argv[2]), json.load(open(sys.argv[3]))
STANDARD_TIMES = dict(PID_delta_CoG.BREAK_TIMES)
STANDARD_PATH_TIME = PID_delta_CoG.FLIGHT_DURATION
STANDARD_PID = PID_delta_CoG.PayloadPIDControl
shifted = dict(position=PID_delta_CoG.POST_BREAK_PKG_POS.copy(), input_factor=1.0)
original_reset = drone_env.DronePayloadEnv.reset


def reset(self, *a, **k):
    result = original_reset(self, *a, **k)
    self.plant.post_break_pkg_pos = np.array(shifted["position"])
    return result


drone_env.DronePayloadEnv.reset = reset
if SAC.load(model, device="cpu").observation_space.shape[0] == 29:
    from train import payload_displacement

    blind_observation = drone_env.DronePayloadEnv._observation
    drone_env.DronePayloadEnv._observation = lambda self: np.concatenate(
        [blind_observation(self), shifted["input_factor"] * payload_displacement(self)]
    ).astype(np.float32)

for case in cases:
    out = root / case["name"]
    if (out / "comparison.csv").exists():
        continue
    out.mkdir(parents=True, exist_ok=True)
    PID_delta_CoG.BREAK_TIMES.update(
        STANDARD_TIMES
    )  # the dictionary drone_env.py reads at each reset
    PID_delta_CoG.FLIGHT_DURATION = float(case.get("path_time", STANDARD_PATH_TIME))
    shifted["input_factor"] = float(case.get("input_factor", 1.0))
    mass = case["mass_kg"] if "mass_kg" in case else case.get("mass", 6.5) / 1000.0
    if "position_m" in case:
        shifted["position"] = np.array(case["position_m"])
    else:
        angle, size = case.get("angle", 270), case.get("size", 7.5)
        offset = np.round(
            np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
            * size
            / 1000.0,
            9,
        )
        shifted["position"] = np.array([offset[0], offset[1], -0.020])
    moment = case.get("moment", "std")
    if moment != "std":
        for flight in PID_delta_CoG.BREAK_TIMES:
            PID_delta_CoG.BREAK_TIMES[flight] = float(
                moment[flight] if isinstance(moment, dict) else moment
            )
    limit = case.get("pid_limit")
    evaluate.PayloadPIDControl = (
        (lambda limit: lambda **kw: STANDARD_PID(correction_limit=limit, **kw))(limit)
        if limit
        else STANDARD_PID
    )
    json.dump(case, open(out / "case.json", "w"))
    evaluate.evaluate(
        model,
        str(out),
        trajectory=case.get("trajectory", "all"),
        algorithm="sac",
        duration=case.get("duration", 14),
        shift=case.get("shift", True),
        payload_mass=mass,
    )
