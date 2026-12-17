"""Keep Qwen3.5 task navigation and launchers in sync."""
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
RECIPES = ROOT / 'best_practice/qwen3.5'
GUIDES = ROOT / 'docs/qwen3.5'


class Qwen35LayoutTests(unittest.TestCase):
    def test_local_links(self):
        pages = [ROOT / 'README.md', ROOT / 'docs/README.md',
                 *RECIPES.rglob('README.md'), *GUIDES.glob('*.md')]
        for page in pages:
            for target in re.findall(r'\]\(([^)#\s]+)', page.read_text()):
                if '://' in target:
                    continue
                if page.parent in (ROOT, ROOT / 'docs') and 'qwen3.5/' not in target:
                    continue
                with self.subTest(page=page.name, target=target):
                    self.assertTrue((page.parent / target).exists(), target)

    def test_sft_rejects_benchmark_preview(self):
        # Both directories use tune_<model>.sh. A preview must never start SFT.
        with tempfile.TemporaryDirectory() as tmp:
            # Block torchrun even if a later edit accidentally drops the guard.
            stub = Path(tmp) / 'python'
            stub.write_text('#!/bin/sh\nexit 99\n')
            stub.chmod(0o755)
            for model in ('2b', '4b', '9b', '27b', '35b_a3b'):
                with self.subTest(model=model):
                    name = f'tune_{model}.sh'
                    self.assertTrue((RECIPES / 'benchmark' / name).is_file())
                    result = subprocess.run(
                        ['bash', str(RECIPES / 'sft' / name)], cwd=tmp,
                        env=dict(PATH=tmp + os.pathsep + os.environ['PATH'], PPU_RECIPES_ROOT=tmp,
                                 TUNE_DRY_RUN='1', PRETRAINED_CHECKPOINT=tmp),
                        capture_output=True, text=True,
                    )
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertIn('TUNE_DRY_RUN', result.stderr)
