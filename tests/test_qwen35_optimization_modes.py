"""Exercise the actual launchers with only the SAIL apply line commented out."""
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
        shutil.copytree(ROOT / 'best_practice/qwen3.5', self.recipe)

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
