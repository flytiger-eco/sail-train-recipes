"""Extract one unrounded controller report per optimizer group."""
import csv
import math
import re

FIELDS = {'loss': 'loss_avg', 'max_loss': 'loss_max', 'grad_norm': 'grad_norm',
          'reward': 'reward_mean', 'reward_std': 'reward_std'}


def reports(controller, steps):
    rows = []
    for line in controller.splitlines():
        if 'Train report data from total 4 rollouts:' not in line:
            continue
        values = dict(re.findall(r'\btrain/(\w+): ([^,\s]+)', line))
        row = {'step': len(rows) + 1}
        for column, name in FIELDS.items():
            if name not in values or not math.isfinite(float(values[name])):
                raise ValueError(f'Invalid {name} at step {row["step"]}')
            row[column] = float(values[name])
        rows.append(row)
    if len(rows) != steps:
        raise ValueError(f'Expected {steps} reports, got {len(rows)}')
    return rows


def write_csv(path, rows):
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, ['step', *FIELDS])
        writer.writeheader()
        writer.writerows(rows)
