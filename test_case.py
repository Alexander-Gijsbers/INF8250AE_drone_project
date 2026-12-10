"""Fly a saved SAC model (and the PID) on a list of test cases, without editing the team's files.

usage:   python test_case.py <model.zip> <output root> <cases.json>
example: python test_case.py sac_models/reported_s10.zip results/tests_reported_s10 sac_models/test_cases.json

Each case is a dictionary; every key but `name` is optional:
  name        output folder under the root (skipped when its comparison.csv already exists)
  trajectory  'all' (default), 'hover', 'line' or 'figure8'
  angle       direction of the sideways shift, degrees from +x in the drone's frame (standard 270)
  size        size of the sideways shift in mm (standard 7.5); the package still ends 20 mm below the drone
  moment      moment of the shift in s, or 'std' (0.8 s on hover, 3.5 s on line and figure-8)
  shift       false = the package stays centred
  mass        package mass in g (standard 6.5)
  duration    flight length in s (standard 14)
  pid_limit   PID correction limit (its default is 6000)
  scenario    seed of one of the team's random scenarios (PID_delta_CoG.randomize_scenario, commit
              989e5c9; run with PYTHONPATH=<folder with that file>:<repository>); sets mass, shift and moment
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
STANDARD_PID = PID_delta_CoG.PayloadPIDControl
shifted = dict(position=PID_delta_CoG.POST_BREAK_PKG_POS.copy())
original_reset = drone_env.DronePayloadEnv.reset


def reset(self, *a, **k):
    result = original_reset(self, *a, **k)
    self.plant.post_break_pkg_pos = np.array(shifted['position'])
    return result


drone_env.DronePayloadEnv.reset = reset
if SAC.load(model, device='cpu').observation_space.shape[0] == 29:
    from train import payload_displacement
    blind_observation = drone_env.DronePayloadEnv._observation
    drone_env.DronePayloadEnv._observation = lambda self: np.concatenate(
        [blind_observation(self), payload_displacement(self)]).astype(np.float32)

for case in cases:
    out = root / case['name']
    if (out / 'comparison.csv').exists():
        continue
    out.mkdir(parents=True, exist_ok=True)
    PID_delta_CoG.BREAK_TIMES.update(STANDARD_TIMES)  # the dictionary drone_env.py reads at each reset
    mass = case.get('mass', 6.5) / 1000.0
    if 'scenario' in case:
        scenario = {}
        for flight in ('hover', 'line', 'figure8'):
            PID_delta_CoG._SEEDED_RNGS.clear()  # each flight starts from a fresh generator, as a separate run of the PID script does
            m, position, moment = PID_delta_CoG.randomize_scenario(seed=case['scenario'], traj_type=flight, duration=14.0)
            scenario[flight] = dict(payload_mass_kg=m, post_break_pkg_pos_m=position.tolist(), break_time_s=moment)
            PID_delta_CoG.BREAK_TIMES[flight] = moment
        first = scenario['hover']
        assert all(s['payload_mass_kg'] == first['payload_mass_kg'] and s['post_break_pkg_pos_m'] == first['post_break_pkg_pos_m'] for s in scenario.values())
        mass, shifted['position'] = first['payload_mass_kg'], np.array(first['post_break_pkg_pos_m'])
        json.dump(dict(seed=case['scenario'], **scenario), open(out / 'scenario.json', 'w'), indent=1)
    else:
        angle, size = case.get('angle', 270), case.get('size', 7.5)
        offset = np.round(np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))]) * size / 1000.0, 9)
        shifted['position'] = np.array([offset[0], offset[1], -0.020])
        if case.get('moment', 'std') != 'std':
            for flight in PID_delta_CoG.BREAK_TIMES:
                PID_delta_CoG.BREAK_TIMES[flight] = float(case['moment'])
    limit = case.get('pid_limit')
    evaluate.PayloadPIDControl = (lambda limit: lambda **kw: STANDARD_PID(correction_limit=limit, **kw))(limit) if limit else STANDARD_PID
    json.dump(case, open(out / 'case.json', 'w'))
    evaluate.evaluate(model, str(out), trajectory=case.get('trajectory', 'all'), algorithm='sac',
                      duration=case.get('duration', 14), shift=case.get('shift', True), payload_mass=mass)
