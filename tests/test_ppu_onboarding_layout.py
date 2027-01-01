"""Offline checks for skill discovery and the repository examples."""
import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SKILLS = ROOT / "skills"
SKILL = SKILLS / "ppu-model-onboarding"
GUIDE = (SKILL / "references/recipe-delivery.md").read_text(encoding="utf-8")


class OnboardingLayoutTests(unittest.TestCase):
    def test_shared_skill_directory(self):
        for client in (".agents", ".claude"):
            with self.subTest(client=client):
                link = ROOT / client / "skills"
                self.assertTrue(link.is_symlink())
                self.assertEqual(os.readlink(link), "../skills")
                self.assertTrue(link.samefile(SKILLS))
                entry = link / SKILL.name / "SKILL.md"
                self.assertTrue(entry.samefile(SKILL / "SKILL.md"))

    def test_skill_links(self):
        for page in SKILLS.rglob("*.md"):
            for target in re.findall(r"\]\(([^)#\s]+)", page.read_text(encoding="utf-8")):
                if "://" not in target:
                    with self.subTest(page=page.relative_to(ROOT), target=target):
                        self.assertTrue((page.parent / target).exists())

    def test_case_templates(self):
        cases = re.findall(r"^\| [^|\n]+ \| `([^`]+/)` \|", GUIDE, re.MULTILINE)
        self.assertIn("benchmark/mcore/qwen3.5/", cases)
        self.assertIn("best_practice/sft/qwen3.5/", cases)
        for framework in ("slime", "verl"):
            self.assertIn(f"best_practice/rl/qwen3.5_golongrl_{framework}/", cases)
        for path in cases:
            with self.subTest(case=path):
                case = ROOT / path
                self.assertIn(case.parent.parent, (ROOT / "benchmark", ROOT / "best_practice"))
                for name in ("README.md", "Dockerfile"):
                    self.assertTrue((case / name).is_file(), name)
                if case.parent.name == "rl":
                    for name in ("prepare_data.sh", "prepare_weights.sh", "run.sh"):
                        self.assertTrue((case / name).is_file(), name)

        for path in re.findall(r"`((?:benchmark|best_practice|docs|tests|\.github)/[\w./-]+)`", GUIDE):
            self.assertTrue((ROOT / path).exists(), path)

    def test_benchmark_preview(self):
        # Check the documented arguments without executing arbitrary Markdown.
        script = "benchmark/mcore/qwen3.5/tune_2b.sh"
        line = next(line for line in GUIDE.replace("\\\n", "").splitlines()
                    if line.startswith("TUNE_DRY_RUN="))
        self.assertEqual(shlex.split(line), [
            "TUNE_DRY_RUN=1", "OUTPUT_DIR=$preview_dir", "NUM_IMAGES=0", "SEQ_LEN=4096", "bash", script,
        ])
        with tempfile.TemporaryDirectory() as tmp:
            # Block workers even if the preview guard regresses.
            stub = Path(tmp) / "python"
            stub.write_text("#!/bin/sh\nexit 99\n")
            stub.chmod(0o755)
            result = subprocess.run(
                ["bash", script], cwd=ROOT, capture_output=True, text=True, timeout=30,
                env=dict(PATH=tmp + os.pathsep + os.environ["PATH"], HOME=tmp, OUTPUT_DIR=tmp,
                         TUNE_DRY_RUN="1", NUM_IMAGES="0", SEQ_LEN="4096"),
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("TUNE_DRY_RUN_CMD:", result.stdout)
            metadata, = Path(tmp).glob("*/meta/run.env")
            command = shlex.split(metadata.with_name("cmd.txt").read_text())
            self.assertEqual(command[command.index("--seq-length") + 1], "4096")
            self.assertEqual(command[command.index("--num-images") + 1], "0")
