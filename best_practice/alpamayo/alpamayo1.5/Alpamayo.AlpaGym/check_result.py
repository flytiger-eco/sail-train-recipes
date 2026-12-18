#!/usr/bin/env python3
"""Validate complete steps, real control windows, GPU assignments and four-rank checkpoint precision."""
import argparse
import json
from pathlib import Path
import re

import yaml
import tomllib

import session_seeds
import metrics


HEAD = ('alpamayo1_5.expert.', 'alpamayo1_5.action_in_proj.', 'alpamayo1_5.action_out_proj.')


def tensors(value, prefix=''):
    import torch
    if isinstance(value, torch.Tensor):
        yield prefix, value
    elif isinstance(value, dict):
        for key, v in value.items():
            yield from tensors(v, str(key) if not prefix else prefix + '.' + str(key))
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            yield from tensors(v, prefix + '.' + str(i))


def precision(ckpt):
    import torch
    import torch.distributed.tensor  # Register DTensor types for the restricted checkpoint reader.
    report = []
    for rank in range(4):
        model = torch.load(ckpt / f'model_rank_{rank}.pth', mmap=True, map_location='cpu', weights_only=True)
        rows = list(tensors(model))
        head = [(n, t) for n, t in rows if n.startswith(HEAD)]
        vlm = [(n, t) for n, t in rows if n.startswith('alpamayo1_5.vlm.')]
        assert len(head) == 409 and len(vlm) == 750, (rank, len(head), len(vlm))
        assert all(t.dtype == torch.float32 for _, t in head)
        assert all(t.dtype == torch.bfloat16 for _, t in vlm)
        optimizer = torch.load(ckpt / f'optimizer_rank_{rank}.pth', mmap=True, map_location='cpu', weights_only=True)
        opt = list(tensors(optimizer))
        moments = [(n, t) for n, t in opt if n.endswith(('exp_avg', 'exp_avg_sq'))]
        assert len(moments) == 818 and all(t.dtype == torch.float32 for _, t in moments)
        assert all(bool(torch.isfinite(t).all()) for _, t in moments)
        counters = [int(t.item()) for n, t in opt if n.endswith('step') and t.numel() == 1]
        assert counters and min(counters) > 0
        report.append({'rank': rank, 'head_fp32': len(head), 'vlm_bf16': len(vlm),
                       'adam_fp32_moments': len(moments), 'optimizer_step_min': min(counters),
                       'optimizer_step_max': max(counters)})
    return report


def check(root, *, write=True):
    if not __debug__:
        raise RuntimeError('Result checks require Python assertions')
    if 'SOURCE_RENDERER /opt/alpamayo-alpagym/workspace/sources/nurec/' not in (root / 'services/renderer.log').read_text():
        raise RuntimeError('NuRec source provenance missing')
    configs = list((root / 'training').glob('*/resolved_config.yaml'))
    assert len(configs) == 1, configs
    run = configs[0].parent
    cfg = yaml.safe_load(configs[0].read_text())
    steps = cfg['cosmos']['train']['max_num_steps']
    policy = cfg['cosmos']['train']['train_policy']
    assert policy['on_policy'] and policy['allowed_outdated_steps'] == 0
    assert not cfg['cosmos']['rollout']['prefetch_rollout']
    ctrl = (run / 'logs/logs_latest/controller.log').read_text()
    completed = [int(n) for n in re.findall(r'INFO - Step: (\d+)/' + str(steps), ctrl)]
    assert completed == list(range(1, steps + 1)), completed
    rows = metrics.reports(ctrl, steps)
    rollout = (run / 'logs/logs_latest/rollout_0.log').read_text()
    seed = tomllib.loads((run / 'cosmos_config.toml').read_text())['train']['seed']
    sessions = session_seeds.audit(rollout, steps, cfg['cosmos']['rollout'], seed)
    windows = [json.loads(s) for s in re.findall(r'A15_GT_WINDOW (\{[^\n]+\})', rollout)]
    assert len(windows) >= steps * 4, len(windows)
    assert all(w['action_count'] == 40 and w['control_duration_us'] == 4000000
               and w.get('gt_terminal_included') == 1 for w in windows)
    launcher = (root / 'training.log').read_text()
    assignments = re.findall(r'with gpu devices: ([0-9]+(?:,[0-9]+)*)', launcher)
    assert set(assignments) == {'0,1,3,4', '5'}, assignments
    checkpoint_dirs = list((run / 'cosmos').glob(f'*/checkpoints/step_{steps}/policy'))
    assert len(checkpoint_dirs) == 1, checkpoint_dirs
    fp32 = precision(checkpoint_dirs[0])
    assert all(r['optimizer_step_min'] == r['optimizer_step_max'] == steps * 40 for r in fp32), fp32
    report = {'closed_loop_complete': True, 'steps': steps, 'episode_windows': len(windows),
              'session_seeds': sessions,
              'checkpoint': str(checkpoint_dirs[0]), 'precision': fp32, 'gpu_assignments': assignments,
              'full_load_verified': False, 'performance_improvement_confirmed': False,
              'learning_quality_confirmed': False}
    if write:
        metrics.write_csv(root / 'metrics.csv', rows)
        (root / 'acceptance.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('--read-only', action='store_true')
    args = p.parse_args()
    check(args.root.resolve(), write=not args.read_only)
