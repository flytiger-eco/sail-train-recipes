"""Check documented Qwen3.5 launches and the upstream-only mode."""
import csv
from itertools import takewhile
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
MODELS = ('2b', '4b', '9b', '27b', '35b_a3b', '122b_a10b')


class OptimizationModeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.recipe = Path(self.tmp.name) / 'qwen3.5'
        shutil.copytree(ROOT / 'best_practice/qwen3.5/benchmark', self.recipe)

    def upstream(self):
        path = self.recipe / 'internal/common.sh'
        source = path.read_text()
        self.assertEqual(source.count('\napply_sail_optimizations '), 1)
        path.write_text(source.replace('\napply_sail_optimizations ', '\n# apply_sail_optimizations '))

    def launch(self, model, **overrides):
        env = {
            'PATH': os.environ['PATH'], 'HOME': os.environ.get('HOME', '/tmp'),
            'TUNE_DRY_RUN': '1', 'OUTPUT_DIR': str(Path(self.tmp.name) / 'output'),
            'MEGATRON_LM_PATH': '/upstream/Megatron-LM', **overrides,
        }
        result = subprocess.run(
            ['bash', '-c', 'source "$1" || exit $?; echo ENV_START; env',
             'launcher', str(self.recipe / f'tune_{model}.sh')],
            env=env, capture_output=True, text=True,
        )
        return result

    def command(self, result):
        self.assertEqual(result.returncode, 0, result.stderr)
        return shlex.split(next(line.split(':', 1)[1] for line in result.stdout.splitlines()
                                if line.startswith('TUNE_DRY_RUN_CMD:')))

    def test_tuned_text_presets(self):
        with (ROOT / 'docs/qwen3.5/tuned-text.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        expected = {(model, seq) for model in MODELS[:-1] for seq in ('8192', '16384', '32768')}
        self.assertEqual(len(rows), len(expected))
        for row in rows:
            model = row['model'].lower().replace('-', '_')
            seq = row['sequence']
            with self.subTest(model=model, seq=seq):
                expected.remove((model, seq))
                cmd = self.command(self.launch('text', MODEL_VARIANT=model, SEQ_LEN=seq))
                self.assertIn(f"--nnodes={int(row['cards']) // 8}", cmd)
                for key, flag in [('sequence', 'seq-length'), ('tp', 'tensor-model-parallel-size'),
                                  ('cp', 'context-parallel-size'), ('ep', 'expert-model-parallel-size'),
                                  ('mbs', 'micro-batch-size'), ('gbs', 'global-batch-size')]:
                    self.assertEqual(cmd[cmd.index('--' + flag) + 1], row[key])
                self.assertEqual(int(row['gbs']) * int(row['tp']) * int(row['cp']),
                                 int(row['cards']) * int(row['mbs']) * int(row['ga']))
                gate = seq == '8192' and model != '4b'
                self.assertEqual(cmd.count('--gdn-gated-output-norm-fusion'), int(gate))
                self.assertEqual('--overlap-moe-expert-parallel-comm' in cmd,
                                 model == '35b_a3b' and seq == '8192')
                if seq != '8192':
                    comm = {('4b', '16384'): 'a2a', ('9b', '32768'): 'a2a',
                            ('27b', '32768'): 'all_gather'}.get((model, seq), 'p2p')
                    self.assertEqual(cmd[cmd.index('--cp-comm-type') + 1], comm)
                    self.assertEqual('--cross-entropy-loss-fusion' in cmd, comm != 'all_gather')
                    if comm != 'all_gather':
                        self.assertEqual(cmd[cmd.index('--cross-entropy-fusion-impl') + 1], 'fla')

    def test_tuned_text_rejects_unknown_shapes(self):
        for model, seq in [('122b_a10b', '8192'), ('2b', '65536')]:
            self.assertEqual(self.launch('text', MODEL_VARIANT=model, SEQ_LEN=seq).returncode, 2)

    def benchmark_commands(self, docs):
        for line in (docs / 'benchmarks.md').read_text().splitlines():
            if line.startswith('SEQ_LEN='):
                yield line

        # The 122B guide shares exports across two multi-line launch commands.
        shared = []
        for line in (docs / '122b.md').read_text().replace('\\\n', '').splitlines():
            if line.startswith('export '):
                shared.append(line.removeprefix('export '))
            elif line.startswith('NUM_IMAGES='):
                yield ' '.join([*shared, line])

    def test_published_benchmarks(self):
        docs = ROOT / 'docs/qwen3.5'
        with (docs / 'performance.csv').open(newline='') as source:
            rows = list(csv.DictReader(source))
        pending = {(r['model'], r['sequence'], r['images']): r for r in rows}
        self.assertEqual(len(pending), len(rows))
        self.assertTrue(pending)
        for line in self.benchmark_commands(docs):
            with self.subTest(command=line):
                *settings, shell, script = shlex.split(line)
                self.assertEqual(shell, 'bash')
                model = script.removeprefix('tune_').removesuffix('.sh')
                self.assertIn(model, MODELS)
                env = dict(item.split('=', 1) for item in settings)
                env.pop('OUTPUT_DIR', None)  # Keep dry-run output in the test directory.
                key = (model.upper().replace('_', '-'), env['SEQ_LEN'], env['NUM_IMAGES'])
                row = pending.pop(key)
                cmd = self.command(self.launch(model, **env))
                self.assertIn(f"--nnodes={int(row['cards']) // 8}", cmd)
                self.assertIn('--nproc_per_node=8', cmd)
                self.assertEqual(int(row['cards']), int(row['tp']) * int(row['dp']))
                self.assertEqual(int(row['gbs']), int(row['mbs']) * int(row['ga']) * int(row['dp']))
                for flag, field, default in (
                    ('--seq-length', 'sequence', None),
                    ('--num-images', 'images', None),
                    ('--micro-batch-size', 'mbs', None),
                    ('--global-batch-size', 'gbs', None),
                    ('--tensor-model-parallel-size', 'tp', None),
                    ('--expert-model-parallel-size', 'ep', '1'),
                    ('--mtp-num-layers', 'mtp', '0'),
                    ('--vision-offload-num-layers', 'vision_offload_layers', '0'),
                    ('--recompute-num-layers', 'recompute_layers', '0'),
                ):
                    value = cmd[cmd.index(flag) + 1] if flag in cmd else default
                    self.assertEqual(value, row[field], flag)
                if row['images'] != '0':
                    self.assertEqual(cmd[cmd.index('--image-size-w') + 1], row['image_width'])
                    self.assertEqual(cmd[cmd.index('--image-size-h') + 1], row['image_height'])
                if row['recompute_layers'] != '0':
                    self.assertEqual(cmd[cmd.index('--recompute-method') + 1], 'block')
                self.assertEqual('--overlap-moe-expert-parallel-comm' in cmd, row['ep_overlap'] == '1')
                if model == '122b_a10b':
                    self.assertIn('--enable-deepep-autotune', cmd)
                    self.assertNotIn('--overlap-grad-reduce', cmd)
                    self.assertEqual('--moe-shared-expert-overlap' in cmd, row['images'] == '0')
                    self.assertEqual(cmd[cmd.index('--recompute-granularity') + 1], 'selective')
                    modules = ['moe_act'] if row['images'] == '0' else ['moe_act', 'gdn_norm_out']
                    start = cmd.index('--recompute-modules') + 1
                    actual = takewhile(lambda arg: not arg.startswith('--'), cmd[start:])
                    self.assertEqual(list(actual), modules)
        self.assertFalse(pending)

    def test_preset_overrides_and_other_layouts(self):
        text = dict(SEQ_LEN='8192', NUM_IMAGES='0')
        for overrides in (
            dict(TP='2'), dict(CP='2', SEQ_LEN='16384'),
            dict(BEST_LANG='language=tp=2,cp=1,ep=1,dp=8,etp=1,pp=1,rank_offset=0'),
        ):
            with self.subTest(overrides=overrides):
                cmd = self.command(self.launch('27b', **{**text, **overrides}))
                self.assertEqual(cmd[cmd.index('--tensor-model-parallel-size') + 1], '2')
                self.assertNotIn('--recompute-method', cmd)
        cmd = self.command(self.launch('27b', RECOMPUTE='0', **text))
        self.assertNotIn('--recompute-method', cmd)
        cmd = self.command(self.launch('27b', RECOMPUTE_MODE='full', **text))
        self.assertEqual(cmd[cmd.index('--recompute-method') + 1], 'uniform')
        cmd = self.command(self.launch('9b', SEQ_LEN='8192', NUM_IMAGES='4', VISION_OFFLOAD_NUM_LAYERS='0'))
        self.assertNotIn('--vision-offload-num-layers', cmd)
        cmd = self.command(self.launch('122b_a10b', ENABLE_DEEPEP_AUTOTUNE='0', **text))
        self.assertNotIn('--enable-deepep-autotune', cmd)
        self.upstream()
        cmd = self.command(self.launch('27b', **text))
        self.assertEqual(cmd[cmd.index('--tensor-model-parallel-size') + 1], '2')

    def test_block_recompute_bounds(self):
        for value in ('0', '65', 'invalid'):
            with self.subTest(value=value):
                result = self.launch('27b', RECOMPUTE_MODE='block', RECOMPUTE_NUM_LAYERS=value)
                self.assertEqual(result.returncode, 2)
                self.assertIn('RECOMPUTE_NUM_LAYERS', result.stderr)

    def test_sail_defaults_keep_recipe_entry_and_extensions(self):
        for model in MODELS:
            with self.subTest(model=model):
                result = self.launch(model)
                command = self.command(result)
                self.assertTrue(any(arg.endswith('/pretrain_qwen35.py') for arg in command))
                self.assertIn('--qwen35-implementation', command)
                self.assertIn('--num-images', command)
                self.assertIn('PYTORCH_ENABLE_PPU_ELEMENTWISE_OPT=1', result.stdout)

    def test_one_commented_line_removes_sail_args_and_environment(self):
        self.upstream()
        for model in MODELS:
            with self.subTest(model=model):
                result = self.launch(model)
                command = self.command(result)
                self.assertIn('/upstream/Megatron-LM/examples/multimodal_dev/pretrain_multimodal.py', command)
                for flag in ('--qwen35-implementation', '--enable-deepep-autotune',
                             '--num-images', '--image-size-w', '--image-size-h',
                             '--enable-vision-cp', '--vision-offload-num-layers',
                             '--disable-vision-encoder'):
                    self.assertNotIn(flag, command)
                self.assertNotIn('fla', command)
                worker_env = result.stdout.split('ENV_START\n', 1)[1]
                self.assertNotIn('PCCL_', worker_env)
                self.assertNotIn('PYTORCH_ENABLE_PPU_', worker_env)
                self.assertNotIn('MEGATRON_VISION_', worker_env)
                self.assertIn('UPSTREAM: using native single-image mock data', result.stderr)

    def test_graph_defaults_are_shared_without_sail(self):
        def graph_args(command):
            result = {}
            for flag in ('--cuda-graph-impl', '--cuda-graph-modules', '--cuda-graph-warmup-steps'):
                if flag in command:
                    start = command.index(flag) + 1
                    end = next((i for i in range(start, len(command))
                                if command[i].startswith('--')), len(command))
                    result[flag] = command[start:end]
            return result

        cases = [(model, {}) for model in MODELS] + [
            ('2b', {'CUDA_GRAPH_MODULES': ''}),
            ('35b_a3b', {'CUDA_GRAPH_MODULES': 'moe_router,moe_preprocess',
                         'CUDA_GRAPH_WARMUP_STEPS': '9'}),
            ('122b_a10b', {'ENABLE_TE_GRAPH': '1', 'RECOMPUTE': '0'}),
            ('122b_a10b', {'ENABLE_TE_GRAPH': '1', 'RECOMPUTE': '0',
                           'CUDA_GRAPH_SCOPE': 'attn', 'CUDA_GRAPH_WARMUP': '7'}),
        ]
        baseline = [graph_args(self.command(self.launch(model, **overrides)))
                    for model, overrides in cases]
        self.upstream()
        for (model, overrides), expected in zip(cases, baseline):
            with self.subTest(model=model, overrides=overrides):
                command = self.command(self.launch(model, **overrides))
                self.assertEqual(graph_args(command), expected)
        # These must remain enabled when only the SAIL apply line is commented.
        self.assertEqual(baseline[0]['--cuda-graph-modules'], ['attn'])
        self.assertEqual(baseline[-2]['--cuda-graph-modules'],
                         ['attn', 'moe_router', 'moe_preprocess'])
        self.assertEqual(baseline[-2]['--cuda-graph-warmup-steps'], ['3'])
        self.assertEqual(baseline[-1]['--cuda-graph-warmup-steps'], ['7'])

    def test_upstream_rejects_explicit_recipe_only_optimizations(self):
        self.upstream()
        for override, message in (
            ({'ENABLE_EP_OVERLAP': '1'}, 'EP overlap requires'),
            ({'CROSS_ENTROPY_FUSION_IMPL': 'fla'}, 'Upstream CE supports'),
        ):
            with self.subTest(override=override):
                result = self.launch('35b_a3b', **override)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)


if __name__ == '__main__':
    unittest.main()
