"""Summarize a training run: training-episode length and return from the console log,
and every figure-eight validation (R1 return, moving-path RMSE, survival).

Usage: python pqn/code/summarize_run.py <train log> [every_nth_row]
"""
import json
import sys


def read_log(path):
    raw = open(path, 'rb').read()
    # Windows PowerShell 5.1 redirection writes UTF-16 with a byte-order mark.
    encoding = 'utf-16' if raw[:2] in (b'\xff\xfe', b'\xfe\xff') else 'utf-8'
    return raw.decode(encoding, errors='replace')


def training_tables(text):
    """Stable-Baselines3 prints one table per update, with lines like
    '|    ep_len_mean     | 61       |' between lines of dashes."""
    tables, current = [], {}
    for line in text.splitlines():
        if line.startswith('---'):
            if 'total_timesteps' in current and 'ep_len_mean' in current:
                tables.append(current)
            current = {}
            continue
        cells = [cell.strip() for cell in line.split('|')]
        # A data line splits into ['', name, value, ''].
        if len(cells) == 4 and cells[1] and cells[2]:
            current[cells[1]] = cells[2]
    return tables


def main():
    text = read_log(sys.argv[1])
    every = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    tables = training_tables(text)
    print('steps      episode length (s)   episode return   q_mean   noise_std')
    for values in tables[::every] + tables[-1:]:
        print(f"{int(values['total_timesteps']):>8}   {float(values['ep_len_mean']) / 120:>10.2f}"
              f"           {float(values['ep_rew_mean']):>8.2f}     {values.get('q_mean', '-'):>7}"
              f"   {values.get('noise_std', '-')}")
    print('\nvalidation: steps, R1 return (centered 8 g figure-eight), moving-path RMSE (m), suite survival')
    for line in text.splitlines():
        if line.startswith('FIGURE8 VALIDATION '):
            report = json.loads(line[len('FIGURE8 VALIDATION '):])
            print(report['global_steps'], round(report.get('primary_original_reward_return', float('nan')), 2),
                  round(report['primary_tracking_rmse_m'], 3), round(report['suite_survival_rate'], 2))


if __name__ == '__main__':
    main()
