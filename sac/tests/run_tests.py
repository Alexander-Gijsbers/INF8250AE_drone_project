"""Fly every SAC and PID test of the report: the models of sac/models/ on the case lists of this folder.

    python sac/tests/run_tests.py [--jobs 4] [--versions reported,informed] [--seeds 10,11] [--lists main,scenarios]

Each flight is flown by test_case.py and written to results/sac/report/<version>_s<seed>/<case>/.
Finished cases are skipped, so an interrupted run can be restarted. Then run sac/tests/tables.py.
The whole plan is 5,303 cases, most of them 3 SAC and 3 PID flights of 14 s: about one hour with
12 jobs on a 2023 laptop.
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
SAC = HERE.parent
PLAN = [  # model versions, case list, cases flown (regular expression on the case name)
    (('reported',), 'main', r'.*'),
    (('precision',), 'main', r'standard|no_shift|(size|mass|path)_.*|(direction|moment)_.*_(7\.5|30)mm'),
    (('random_shift', 'informed'), 'main', r'standard|no_shift|size_.*|(direction|moment)_.*_(30|50)mm'),
    (('team', 'input_only'), 'main', r'standard|no_shift'),
    (('reported', 'precision', 'random_shift', 'informed'), 'scenarios', r'.*'),
    (('reported', 'random_shift', 'informed'), 'benchmark', r'.*'),
    (('informed',), 'diagnostic', r'.*'),
    (('pid',), 'pid_limit', r'.*'),  # PID only: flown once, next to reported_s10
]

parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
parser.add_argument('--jobs', type=int, default=4)
parser.add_argument('--versions', default=None, help='comma-separated, default all')
parser.add_argument('--seeds', default=','.join(str(s) for s in range(10, 20)))
parser.add_argument('--lists', default=None, help='comma-separated case lists, default all')
parser.add_argument('--output', default='results/sac/report')
args = parser.parse_args()
keep = lambda value, chosen: chosen is None or value in chosen.split(',')
jobs = []
scratch = Path(tempfile.mkdtemp())
for versions, name, pattern in PLAN:
    if not keep(name, args.lists):
        continue
    cases = [c for c in json.load(open(HERE / f'cases_{name}.json')) if re.fullmatch(pattern, c['name'])]
    for version in versions:
        if not keep(version, args.versions):
            continue
        for seed in ['10'] if version == 'pid' else args.seeds.split(','):
            model = SAC / 'models' / f"{'reported' if version == 'pid' else version}_s{seed}.zip"
            folder = Path(args.output).resolve() / ('pid_limit' if version == 'pid' else f'{version}_s{seed}')
            todo = [c for c in cases if not (folder / c['name'] / 'comparison.csv').exists()]
            if todo:
                listing = scratch / f'{version}_{seed}_{name}.json'
                listing.write_text(json.dumps(todo))
                jobs.append((model, folder, listing, len(todo)))


def run(job):
    model, folder, listing, count = job
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f'{listing.stem}.log', 'w') as log:
        code = subprocess.run([sys.executable, str(SAC / 'code' / 'test_case.py'), str(model), str(folder), str(listing)],
                              cwd=SAC / 'code', stdout=log, stderr=subprocess.STDOUT).returncode
    print(f"{'done  ' if code == 0 else 'FAILED'} {folder.name} {listing.stem} ({count} cases)", flush=True)
    return code


print(f'{sum(j[3] for j in jobs)} cases to fly in {len(jobs)} batches, {args.jobs} at a time', flush=True)
with ThreadPoolExecutor(args.jobs) as pool:
    failed = sum(code != 0 for code in pool.map(run, jobs))
sys.exit(1 if failed else 0)
