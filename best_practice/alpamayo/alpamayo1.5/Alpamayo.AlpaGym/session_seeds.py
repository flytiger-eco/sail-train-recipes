"""Reproducible session allocation for a single AlpaSim runtime per run."""
import re
import shutil

UPSTREAM = 'spec.random_seed + rollout_idx if spec.random_seed else 0'


def prepare_overlay(package, root, base):
    overlay = root / 'seed_overlay'
    source = package / 'daemon/engine.py'
    code = source.read_text()
    if code.count(UPSTREAM) != 1:
        raise RuntimeError('Unexpected AlpaSim session seed expression')
    code = code.replace(UPSTREAM, 'next(_recipe_session_seeds)')
    code += f'\nfrom itertools import count as _recipe_count\n_recipe_session_seeds = _recipe_count({base})\n'
    compile(code, str(source), 'exec')
    overlay.mkdir()
    target = overlay / 'alpasim_runtime'
    shutil.copytree(package, target, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (target / 'daemon/engine.py').write_text(code)
    return overlay


def audit(log, steps, rollout, base):
    width = rollout['batch_size'] * rollout['n_generation']
    required = steps * width
    events = re.findall(r'Started AlpaGym driver session=(\S+) seed=(\d+)\b', log)
    ids = {uid for uid, _ in events}
    seeds = sorted(int(seed) for _, seed in events)
    # The runner can launch one additional group during shutdown.
    if (width < 1 or steps < 1 or len(ids) != len(events)
            or not required <= len(events) <= required + width
            or seeds != list(range(base, base + len(events)))):
        raise ValueError(f'Invalid driver session sequence for {required} requested rollouts')
    return dict(base=base, sessions_started=len(events), requested=required,
                last_seed=seeds[-1], extra_starts=len(events) - required)
