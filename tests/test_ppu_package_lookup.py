"""Exercise package discovery without a network or package downloads."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = (Path(__file__).resolve().parents[1] / "skills" / "ppu-model-onboarding"
          / "scripts" / "find_ppu_package.py")
PAGE = """
<a href="../../files/sample_lib-1.2%2Bbuild1.tar.gz#sha256=abc"
   data-requires-python="&gt;=3.9">archive</a>
<a href="sample_lib-1.2+build2-cp311-cp311-linux_x86_64.whl" data-yanked>withdrawn</a>
<a href="sample_lib-1.20.zip">different base version</a>
<a href="other-1.2-py3-none-any.whl">other project</a>
"""


class PackageLookupTests(unittest.TestCase):
    def lookup(self, *args, page=PAGE, name="Sample.Lib"):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "project.html"
            path.write_text(page)
            return subprocess.run([sys.executable, str(SCRIPT), name, "--index-file",
                                   str(path), *args], text=True, capture_output=True)

    def test_base_version_preserves_builds_and_distinguishes_files(self):
        run = self.lookup("--version", "1.2")
        self.assertEqual(run.returncode, 0, run.stderr)
        result = json.loads(run.stdout)
        self.assertEqual(result["source"], "saved")
        self.assertTrue(result["index"].endswith("/simple/sample-lib/"))
        archive, wheel = result["files"]
        self.assertEqual(archive["kind"], "archive")
        self.assertEqual(archive["version"], "1.2+build1")
        self.assertEqual(archive["requires_python"], ">=3.9")
        self.assertFalse(archive["yanked"])
        self.assertEqual(wheel["kind"], "wheel")
        self.assertTrue(wheel["yanked"])

    def test_exact_local_build_and_zip(self):
        run = self.lookup("--version", "1.2+build1", name="sample_lib")
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual([f["filename"] for f in json.loads(run.stdout)["files"]],
                         ["sample_lib-1.2+build1.tar.gz"])
        run = self.lookup("--version", "1.20")
        self.assertEqual(json.loads(run.stdout)["files"][0]["kind"], "archive")

    def test_no_matching_release_is_distinct_from_unreadable_page(self):
        missing = self.lookup("--version", "1.3")
        self.assertEqual(missing.returncode, 2)
        self.assertEqual(json.loads(missing.stdout)["status"], "no_matching_version")
        blocked = self.lookup(page="<html>Access denied</html>")
        self.assertEqual(blocked.returncode, 1)
        self.assertEqual(blocked.stdout, "")

    def test_reject_path_instead_of_project(self):
        run = self.lookup(name="../sample-lib")
        self.assertEqual(run.returncode, 2)
        self.assertEqual(run.stdout, "")
