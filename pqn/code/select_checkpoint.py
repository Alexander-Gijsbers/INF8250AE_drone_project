"""Pick the best validated policy of a run up to a given training step.

Two rules, both reading the copies saved by train.py --keep-validated-models:
  --rule run (default): the run's own selection key, the same rule as during
      training, read from evaluation/validation_summary.csv.
  --rule survival_rmse: among validations whose centered figure-eight flight
      survived, the lowest tracking RMSE (if none survived: the longest flight),
      read from evaluation/validation_cases.csv.
Like the report's SAC rule, the candidates are the periodic validations; the
untrained starting policy (step 0) is excluded unless --include-initial is given
(use it when the run resumed a trained policy).

Example: python pqn/code/select_checkpoint.py runs/pqn/pqn_b_256x5m_s0 --max-steps 1000000 --rule survival_rmse
"""
import argparse
import ast
import shutil
from pathlib import Path

import pandas as pd


def select_checkpoint(run, max_steps, include_initial=False):
    """Return the selected validation row (a pandas Series) and its saved model path."""
    run = Path(run)
    summary = pd.read_csv(run / 'evaluation' / 'validation_summary.csv')
    summary = summary[summary.global_steps <= max_steps]
    if not include_initial:
        summary = summary[summary.phase != 'initial']
    if summary.empty:
        raise ValueError(f'{run}: no validation at or before step {max_steps}')
    keys = [tuple(ast.literal_eval(text)) for text in summary.selection_key]
    # max() keeps the first of equal keys, as training does (later must be strictly better).
    position = max(range(len(keys)), key=lambda index: keys[index])
    best = summary.iloc[position].copy()
    best['key'] = keys[position]
    best['candidates'] = len(summary)
    model = run / 'validated_models' / f'step_{int(best.global_steps)}_{best.phase}.zip'
    if not model.exists():
        raise FileNotFoundError(f'{model} is missing: train with --keep-validated-models')
    return best, model


def select_flying(run, max_steps, include_initial=False):
    """Survival first, then precision: among validations where the centered figure-eight
    survived the whole flight, the lowest figure-eight tracking RMSE. If none survived,
    the longest centered figure-eight flight (then the lowest RMSE).

    Returns the selected validation row (with `survived_figure8`) and its saved model path.
    """
    run = Path(run)
    cases = pd.read_csv(run / 'evaluation' / 'validation_cases.csv')
    cases = cases[(cases.case_id == 'figure8_centered') & (cases.global_steps <= max_steps)]
    if not include_initial:
        cases = cases[cases.phase != 'initial']
    if cases.empty:
        raise ValueError(f'{run}: no figure-eight validation at or before step {max_steps}')
    survived = cases[cases.survived.astype(bool)]
    if len(survived):
        best = survived.sort_values(['tracking_rmse_m', 'global_steps']).iloc[0].copy()
    else:
        best = cases.sort_values(['duration_s', 'tracking_rmse_m', 'global_steps'],
                                 ascending=[False, True, True]).iloc[0].copy()
    best['survived_figure8'] = bool(len(survived))
    best['candidates'] = len(cases)
    model = run / 'validated_models' / f'step_{int(best.global_steps)}_{best.phase}.zip'
    if not model.exists():
        raise FileNotFoundError(f'{model} is missing: train with --keep-validated-models')
    return best, model


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run', help='Training output folder')
    parser.add_argument('--max-steps', type=int, required=True)
    parser.add_argument('--include-initial', action='store_true')
    parser.add_argument('--copy-to', help='Optional path to copy the selected .zip to')
    parser.add_argument('--rule', choices=['run', 'survival_rmse'], default='run',
                        help="run: the run's own selection key (default); survival_rmse: "
                             'surviving centered figure-eight with the lowest tracking RMSE')
    args = parser.parse_args()
    select = select_flying if args.rule == 'survival_rmse' else select_checkpoint
    try:
        best, model = select(args.run, args.max_steps, args.include_initial)
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(str(error))
    print(f'{best.candidates} candidate validations up to step {args.max_steps}')
    print(f'selected: step {int(best.global_steps)} ({best.phase})'
          + (f', selection key {best.key}' if 'key' in best else ''))
    for column in ('primary_original_reward_return', 'primary_tracking_rmse_m', 'suite_survival_rate',
                   'survived_figure8', 'tracking_rmse_m', 'duration_s', 'original_reward_return'):
        if column in best:
            print(f'  {column} = {best[column]}')
    print(f'model: {model}')
    if args.copy_to:
        shutil.copyfile(model, args.copy_to)
        print(f'copied to {args.copy_to}')


if __name__ == '__main__':
    main()
