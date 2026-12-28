"""Plot measured historical AMP results; never generate synthetic training frames."""
import argparse
import hashlib
import gzip
import json
import math
from pathlib import Path

NAME = 'EmbodiedAI.Humanoid-AMP-isaac-sim'
LOSS_TAGS = ('Loss / Policy loss', 'Loss / Value loss', 'Loss / Discriminator loss')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_losses(path, updates):
    """Stream only the three loss arrays from the large original result."""
    losses = {}
    active = None
    with Path(path).open() as stream:
        for line in stream:
            text = line.strip()
            tag = next((tag for tag in LOSS_TAGS if text == json.dumps(tag) + ': ['), None)
            if tag:
                assert active is None and tag not in losses, 'Duplicate or nested loss array'
                losses[tag] = []
                active = tag
            elif active:
                if text in (']', '],'):
                    active = None
                else:
                    value = json.loads(text.rstrip(','))
                    assert isinstance(value, (int, float)) and math.isfinite(value)
                    losses[active].append(value)
    assert active is None and set(losses) == set(LOSS_TAGS)
    assert all(len(values) == updates for values in losses.values()), 'Incomplete training curve'
    return losses


def read_trajectories(run, snapshot):
    """Load tensors on CPU only; preserve all seeds, environments, and alive masks."""
    import torch
    rows = []
    for arm in ('baseline', 'trained'):
        for seed in snapshot['evaluation']['seeds']:
            artifact = f'{arm}_{seed}/evaluation_trajectory.pt'
            path = Path(run) / artifact
            data = torch.load(path, map_location='cpu', weights_only=True)
            frames = []
            for frame in data['trajectory']:
                positions = frame['root_pos']
                alive = frame['alive']
                assert tuple(positions.shape) == (snapshot['evaluation']['num_envs_per_seed'], 3)
                assert tuple(alive.shape) == (snapshot['evaluation']['num_envs_per_seed'],)
                assert torch.isfinite(positions).all()
                frames.append({'step': frame['step'], 'alive': alive.tolist(), 'root_pos': positions.tolist()})
            assert frames and frames[0]['step'] == 0
            assert [frame['step'] for frame in frames] == list(range(0, frames[-1]['step'] + 1, 10))
            rows.append({'arm': arm, 'seed': seed, 'artifact': artifact, 'sha256': sha(path), 'frames': frames})
    return rows


def render(snapshot, visual, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'figure.facecolor': 'white'})
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    images = {}

    def save(fig, name, kind):
        path = out / name
        fig.savefig(path, dpi=150, metadata={'Title': kind, 'Source': snapshot['source_run_id'],
                    'Description': 'Historical measurements; effect_verified=false; not a new recipe acceptance run'})
        plt.close(fig)
        images[name] = {'sha256': sha(path), 'kind': kind}

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), layout='constrained')
    for ax, tag in zip(axes, LOSS_TAGS):
        values = visual['losses'][tag]
        x = np.arange(1, len(values) + 1)
        ax.plot(x, values, color='#b8c6d1', linewidth=0.5, alpha=0.65, label='Raw update loss')
        width = 100
        averaged = np.convolve(values, np.ones(width) / width, mode='valid')
        ax.plot(x[width - 1:], averaged, color='#166a91', linewidth=1.4, label='Trailing 100-update mean')
        ax.set(title=tag.split(' / ')[1], xlabel='AMP update', ylabel='Recorded loss')
        ax.xaxis.set_major_formatter(lambda x, _: f"{x / 1000:g}k")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle('Historical full-budget training | 4096 environments x 80000 sampling steps\n'
                 'Baseline updates | Walking quality requires evaluation episodes', fontsize=13)
    save(fig, 'training-losses.png', 'Recorded policy, value, and discriminator losses')

    metrics = [('falls', 'Falls (48 first episodes)', 'Episodes'),
               ('survival_seconds', 'Mean survival time', 'Seconds'),
               ('forward_speed', 'Mean forward speed', 'm/s'),
               ('velocity_error', 'Velocity error (lower is better)', 'm/s'),
               ('joint_rmse', 'Joint-position RMSE (lower is better)', 'rad'),
               ('key_body_rmse', 'Key-body RMSE (lower is better)', 'm')]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout='constrained')
    for ax, (key, title, unit) in zip(axes.flat, metrics):
        values = [snapshot['means'][arm][key] for arm in ('baseline', 'trained')]
        bars = ax.bar(['Untrained', 'Trained'], values, color=['#98a5b0', '#197b88'], width=0.55)
        ax.bar_label(bars, labels=[str(v) if key == 'falls' else f'{v:.4f}' for v in values], padding=4)
        ax.set(title=title, ylabel=unit, ylim=(0, max(values) * 1.3))
        if key in ('velocity_error', 'joint_rmse'):
            factor = 0.8 if key == 'velocity_error' else 0.9
            ax.axhline(values[0] * factor, color='#b54c38', linestyle='--', label='Local reduction gate (failed)')
            ax.legend(fontsize=8)
        ax.grid(axis='y', alpha=0.2)
    fig.suptitle('Historical measured evaluation | seeds 1001, 1002, 1003 | 48 first episodes per checkpoint\n'
                 'No reset mixing; unequal episode lengths; composite effect gate NOT passed', fontsize=13)
    save(fig, 'walking-evaluation.png', 'Measured walking improvements and failed tracking-error gates')

    fig, axes = plt.subplots(2, 3, figsize=(14, 7), layout='constrained', sharex=True, sharey=True)
    for row in visual['trajectories']:
        column = snapshot['evaluation']['seeds'].index(row['seed'])
        ax = axes[0 if row['arm'] == 'baseline' else 1, column]
        frames = row['frames']
        start = frames[0]['root_pos']
        for env in range(snapshot['evaluation']['num_envs_per_seed']):
            valid = [frame for frame in frames if frame['alive'][env]]
            times = [frame['step'] * snapshot['evaluation']['dt_seconds'] for frame in valid]
            displacements = [frame['root_pos'][env][0] - start[env][0] for frame in valid]
            ax.plot(times, displacements, color='#98a5b0' if row['arm'] == 'baseline' else '#197b88',
                    alpha=0.6, linewidth=0.9, marker='.', markersize=2)
        ax.set(title=f"{row['arm'].title()} | seed {row['seed']}", xlabel='Time (s)', ylabel='Root x displacement (m)')
        ax.grid(alpha=0.2)
    fig.suptitle('Historical recorded motion | all 16 environments per seed\n'
                 'Root displacement sampled every 10 steps; alive frames only; not rendered robot frames', fontsize=13)
    save(fig, 'recorded-motion.png', 'Recorded evaluation root trajectories, excluding post-reset frames')
    return images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-result', type=Path)
    parser.add_argument('--trajectory-dir', type=Path)
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    snapshot_path = here / f'{NAME}.training-results.json.gz'
    snapshot_bytes = gzip.decompress(snapshot_path.read_bytes())
    snapshot = json.loads(snapshot_bytes)
    data_path = here / 'visualization-data.json.gz'
    assert bool(args.training_result) == bool(args.trajectory_dir), 'Provide both original inputs or neither'
    if args.training_result:
        source = args.trajectory_dir / snapshot['source_summary']
        assert sha(source) == snapshot['source_summary_sha256'], 'Historical summary identity mismatch'
        original = json.loads(source.read_text())
        assert original['train_steps'] == snapshot['training']['sampling_steps'] and original['effect_evaluated']
        assert original['effect_verified'] == snapshot['effect_verified']
        visual = {'schema': 'humanoid_amp_visualization_data_v1', 'source_run_id': snapshot['source_run_id'],
                  'source_summary_sha256': snapshot['source_summary_sha256'], 'snapshot_sha256': hashlib.sha256(snapshot_bytes).hexdigest(),
                  'training_result_artifact': snapshot['source_training_result'],
                  'training_result_sha256': sha(args.training_result),
                  'losses': read_losses(args.training_result, snapshot['training']['amp_updates']),
                  'trajectories': read_trajectories(args.trajectory_dir, snapshot),
                  'scope': 'Original update loss arrays and all saved evaluation root positions/alive masks; no synthetic frames'}
        raw = (json.dumps(visual, separators=(',', ':'), allow_nan=False) + '\n').encode()
        data_path.write_bytes(gzip.compress(raw, mtime=0))
    else:
        visual = json.loads(gzip.decompress(data_path.read_bytes()))
        assert visual['snapshot_sha256'] == hashlib.sha256(snapshot_bytes).hexdigest(), 'Snapshot changed; re-extract measured data'
    target = args.output_dir or here
    images = render(snapshot, visual, target)
    manifest = {'schema': 'humanoid_amp_visualization_assets_v1', 'source_run_id': snapshot['source_run_id'],
                'snapshot_sha256': sha(snapshot_path), 'data_sha256': sha(data_path), 'images': images,
                'effect_evaluated': True, 'effect_verified': False,
                'scope': 'Historical measured training/evaluation plots, not robot screenshots or migrated-recipe acceptance'}
    (target / 'visualization-assets.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('Generated measured historical plots:', ', '.join(images))


if __name__ == '__main__':
    main()
