"""Tables of the SAC and PID tests: one row per flight, then the numbers quoted in the report.

    python sac_tests/tables.py [--results results/sac_report] [--compare sac_tests/reference_flights.csv]

Reads the folders written by run_tests.py, writes <results>/flights.csv and prints the tables.
--compare lists the flights that differ from a reference table; the one in this folder holds the
flights behind the report. Measures, per flight:
  rmse_cm        distance to the target from the shift to the end, root mean square (evaluate.py)
  final_cm, peak_cm, recovery_s, tracking_cm, settled    as computed by evaluate.py
  end_cm         distance to the target at the last sample
  same_window_cm RMSE of the same model without the shift, over the same window
  deviation_cm   largest distance to the same flight without the shift, after the shift
  tilt_deg       largest tilt after the shift
  motor_pct      mean change of a motor command per control step after 2 s, in % of its range
  ready          benchmark hover cases: within 5 cm and 5 cm/s during the 0.5 s before the shift
A statistic is the mean over completed flights, +/- the 95% Student t half-width, (failed flights).
"""
import argparse
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings('ignore')
HERE = Path(__file__).resolve().parent
T = ['hover', 'line', 'figure8']
SPAN = 0.2685 * (65535 - 20000)
LISTS = {c['name']: (name, c) for name in ('main', 'scenarios', 'benchmark', 'diagnostic', 'pid_limit')
         for c in json.load(open(HERE / f'cases_{name}.json'))}
parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
parser.add_argument('--results', default='results/sac_report')
parser.add_argument('--compare', default=None)
args = parser.parse_args()
ROOT = Path(args.results)


def log(path):
    d = pd.read_csv(path)
    d['err'] = np.linalg.norm(d[['x', 'y', 'z']].values - d[['target_x', 'target_y', 'target_z']].values, axis=1)
    return d


def flights(folder, twin):
    """Rows for the flights of one case folder; `twin` is the same model's folder without the shift."""
    case_list, case = LISTS[folder.name]
    for _, s in pd.read_csv(folder / 'comparison.csv').iterrows():
        a = log(folder / s.controller / s.trajectory / 'flight.csv')
        after = a.arms_broken.astype(bool).values
        late = a.time.values > 2
        row = dict(list=case_list, case=folder.name, controller=s.controller, trajectory=s.trajectory, failed=bool(s.failed),
                   duration_s=float(s.duration_s), rmse_cm=100 * s.post_break_rmse, final_cm=100 * s.final_error_m,
                   peak_cm=100 * s.peak_post_err, recovery_s=s.recovery_time_s, tracking_cm=100 * s.tracking_rmse,
                   settled=bool(s.final_settled), end_cm=100 * a.err.values[-1], same_window_cm=np.nan, deviation_cm=np.nan,
                   tilt_deg=np.nan, ready=np.nan,
                   motor_pct=100 * np.abs(np.diff(a[late][['rpm_0', 'rpm_1', 'rpm_2', 'rpm_3']].values, axis=0)).mean() / SPAN if late.sum() > 1 else np.nan)
        if after.any() and not s.failed:
            row['tilt_deg'] = float(np.degrees(np.arccos(np.cos(a.roll[after]) * np.cos(a.pitch[after]))).max())
            other = twin / s.controller / s.trajectory / 'flight.csv' if twin is not None else None
            if other is not None and other.exists():
                b = log(other)
                if len(b) == len(a):
                    row['same_window_cm'] = float(100 * np.sqrt((b.err[after] ** 2).mean()))
                    row['deviation_cm'] = float(100 * np.linalg.norm(a[['x', 'y', 'z']].values - b[['x', 'y', 'z']].values, axis=1)[after].max())
        if case_list == 'benchmark' and case.get('shift', True) and s.trajectory == 'hover':
            before = (a.time.values > case['moment'] - .5) & ~after
            speed = np.linalg.norm(a[['vx', 'vy', 'vz']].values, axis=1)
            row['ready'] = bool(before.sum() >= 55 and np.all(a.err.values[before] < .05) and np.all(speed[before] < .05))
        yield row


rows, pid_seen = [], set()
for model in sorted(p for p in ROOT.iterdir() if re.fullmatch(r'pid_limit|\w+_s\d+', p.name)):
    version, seed = (('pid_limit', -1) if model.name == 'pid_limit' else (model.name.rsplit('_s', 1)[0], int(model.name.rsplit('_s', 1)[1])))
    for folder in sorted(p for p in model.iterdir() if (p / 'comparison.csv').exists() and p.name in LISTS):
        twinned = re.match(r'standard|size_|direction_|moment_|limit_48000_(size|direction|moment)', folder.name)
        twin = model / ('limit_48000_no_shift' if version == 'pid_limit' else 'no_shift') if twinned else None
        for row in flights(folder, twin):
            if row['controller'] == 'pid':  # the PID flight does not depend on the model flown next to it
                limit = LISTS[folder.name][1].get('pid_limit')
                if version != 'pid_limit' and limit is None and folder.name not in pid_seen:
                    rows.append(dict(version='pid', seed=-1, **row))
                elif version == 'pid_limit':
                    rows.append(dict(version=f'pid_{limit}', seed=-1, **row))
            elif version != 'pid_limit':
                rows.append(dict(version=version, seed=seed, **row))
        pid_seen.add(folder.name)
data = pd.DataFrame(rows)
data.to_csv(ROOT / 'flights.csv', index=False, float_format='%.6f')
print(f'{len(data)} flights in {ROOT / "flights.csv"}:', data.groupby('version').size().to_dict())
KEY = ['version', 'seed', 'case', 'controller', 'trajectory']
if args.compare:
    ref = pd.read_csv(args.compare)
    both = data.merge(ref, on=KEY, suffixes=('', '_ref'))
    numeric = [c for c in data.columns if c not in KEY + ['list', 'failed', 'settled', 'ready']]
    differ = (both.failed != both.failed_ref)
    for c in numeric:
        differ |= ~np.isclose(both[c].astype(float), both[c + '_ref'].astype(float), rtol=0, atol=2e-6, equal_nan=True)
    print(f'compared with {args.compare}: {len(both)} flights in common, {int(differ.sum())} differ, '
          f'{len(ref) - len(both)} of the reference not flown here, {len(data) - len(both)} not in the reference')
    if differ.any():
        print(both[differ][KEY + ['rmse_cm', 'rmse_cm_ref', 'failed', 'failed_ref']].head(20).to_string(index=False))


def half(values):
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    return stats.t.ppf(.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan


def cell(d, column='rmse_cm'):
    ok = d[~d.failed][column].dropna()
    if not len(ok):
        return f'      -- ({int(d.failed.sum())})'
    return f'{ok.mean():5.1f}' + (f' +/- {half(ok):4.1f}' if len(ok) > 1 else ' ' * 9) + f' ({int(d.failed.sum())})'


def table(title, d, groups, column='rmse_cm', versions=None):
    """One line per version and group value: a cell per trajectory."""
    print(f'\n=== {title}')
    for version in versions or [v for v in dict.fromkeys(data.version) if v in set(d.version)]:
        for value, g in d[d.version == version].groupby(groups) if groups else [('', d[d.version == version])]:
            print(f'  {version:13s} {str(value):24s}', ' | '.join(cell(g[g.trajectory == t], column) for t in T))


SAC = ['team', 'input_only', 'precision', 'reported', 'random_shift', 'informed']
main = data[data.list == 'main']
std = main[main.case == 'standard']
table('standard test, post-shift RMSE in cm: hover | line | figure-8', std, None, versions=SAC + ['pid'])
for column, label in (('final_cm', 'distance at the end (cm)'), ('tilt_deg', 'largest tilt (degrees)'), ('motor_pct', 'motor change per step (%)'),
                      ('same_window_cm', 'same window without the shift, RMSE (cm)'), ('deviation_cm', 'deviation caused by the shift (cm)')):
    table(f'standard test, {label}', std, None, column, ['precision', 'reported', 'pid'])
sizes = pd.concat([main[main.case.str.match('standard|size_')], data[(data.list == 'pid_limit') & (data.version == 'pid_48000') & data.case.str.contains('_size_')]])
sizes = sizes.assign(mm=sizes.case.map(lambda c: LISTS[c][1].get('size', 7.5)))
for column, label in (('rmse_cm', 'post-shift RMSE (cm)'), ('deviation_cm', 'deviation caused by the shift (cm)')):
    table(f'shift size in mm, {label}', sizes, 'mm', column, ['precision', 'reported', 'random_shift', 'informed', 'pid', 'pid_48000'])
moved = main[main.case.str.match('direction_|moment_')]
moved = moved.assign(test=moved.case.map(lambda c: c.split('_')[0] + 's, ' + c.rsplit('_', 1)[1]))
table('other directions and moments (all conditions pooled), post-shift RMSE (cm)', moved, 'test', versions=['precision', 'reported', 'random_shift', 'informed'])
large = main[main.case.str.match('(size|direction|moment)_.*(30|40|50|60)mm') & ~main.case.isin(['direction_270deg_30mm', 'direction_270deg_50mm'])]
print('\n=== shifts of 30 mm or more (sizes, directions and moments): failed flights, hover | line | figure-8')
for version in ('reported', 'random_shift', 'informed'):
    d = large[large.version == version]
    print(f'  {version:13s}', ' | '.join(f'{int(d[d.trajectory == t].failed.sum()):3d} of {len(d[d.trajectory == t])}' for t in T))
per_seed = lambda v: large[(large.version == v) & (large.trajectory == 'figure8')].groupby('seed').failed.sum()
if len(per_seed('reported')) and len(per_seed('random_shift')):
    print(f"  figure-8, reported against random_shift, failures per seed: Mann-Whitney p = {stats.mannwhitneyu(per_seed('reported'), per_seed('random_shift'), alternative='two-sided').pvalue:.3f}")
table('package mass, post-shift RMSE (cm)', main[main.case.str.match('mass_')], 'case', versions=['precision', 'reported', 'pid'])
table('faster paths, post-shift RMSE (cm)', main[main.case.str.match('path_')], 'case', versions=['precision', 'reported', 'pid'])
table('random scenarios (50), post-shift RMSE (cm)', data[data.list == 'scenarios'], None, versions=['precision', 'reported', 'random_shift', 'informed', 'pid'])
bench = data[(data.list == 'benchmark') & data.case.str.match(r'hover_\d+deg_')]
print('\n=== team hover benchmark, 40 shifted cases: distance at the end (cm) | recovered flights')
for version in ('reported', 'random_shift', 'informed', 'pid'):
    d = bench[bench.version == version]
    if len(d):
        recovered = (d.ready == True) & d.settled & ~d.failed
        print(f'  {version:13s} {d.groupby("seed").end_cm.mean().mean():6.2f} | {int(recovered.sum())} of {len(d)}')
diag = data[(data.list == 'diagnostic') & (data.version == 'informed')]
table('informed models, true displacement against input held at zero, post-shift RMSE (cm)', diag, 'case', versions=['informed'])
limits = data[data.version.str.startswith('pid_') & data.case.str.contains('_size_')]
if len(limits):
    limits = limits.assign(mm=limits.case.map(lambda c: LISTS[c][1]['size']), value=limits.apply(lambda r: 'fail' if r.failed else f'{r.rmse_cm:.1f}', axis=1))
    print('\n=== PID correction limit (rows) against shift size in mm (columns): post-shift RMSE in cm, or fail')
    for t in T:
        print(f'  {t}')
        print('   ' + limits[limits.trajectory == t].pivot(index='version', columns='mm', values='value').to_string().replace('\n', '\n   '))
