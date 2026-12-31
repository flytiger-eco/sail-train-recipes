"""CPU-only navigation and syntax checks. Never import training code."""
import os
from pathlib import Path
import re
import subprocess
import unittest
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
CASE_ROOTS = (ROOT / "benchmark", ROOT / "best_practice")


def case_files(pattern):
    for root in CASE_ROOTS:
        yield from root.rglob(pattern)


def local_links(page):
    text = re.sub(r"^ *`{3}.*?^ *`{3}", "", page.read_text(), flags=re.M | re.S)
    for link in re.findall(r"\]\(([^)\s]+)", text):
        url = urlsplit(link)
        if url.scheme or url.netloc or not url.path:
            continue
        target = (page.parent / unquote(url.path)).resolve()
        target.relative_to(ROOT)
        yield target


class RecipeStructureTests(unittest.TestCase):
    def test_indexes(self):
        home = set(local_links(ROOT / "README.md"))
        guides = set(local_links(ROOT / "docs/README.md"))
        indexes = list((ROOT / "docs").glob("*/README.md"))
        self.assertTrue(indexes)
        linked = set()
        for index in indexes:
            self.assertIn(index, home)
            self.assertIn(index, guides)
            linked.update(local_links(index))
        for dockerfile in case_files("Dockerfile"):
            case = dockerfile.parent
            with self.subTest(case=case):
                self.assertEqual(len(case.relative_to(ROOT).parts), 3)
                self.assertIn(case / "README.md", linked)

    def test_local_links(self):
        for page in [ROOT / "README.md", ROOT / "CONTRIBUTING.md",
                     *(ROOT / "docs").rglob("*.md"), *case_files("*.md")]:
            with self.subTest(page=page):
                for target in local_links(page):
                    self.assertTrue(target.exists(), f"Broken link to {target}")

    def test_shell_syntax(self):
        for path in case_files("*.sh"):
            with self.subTest(script=path):
                result = subprocess.run(
                    ["bash", "--noprofile", "--norc", "-n", str(path)],
                    env={"PATH": os.environ["PATH"]}, capture_output=True, text=True, timeout=15,
                )
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_python_syntax(self):
        for path in case_files("*.py"):
            with self.subTest(script=path):
                compile(path.read_bytes(), str(path), "exec", dont_inherit=True)
