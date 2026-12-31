"""Offline fixtures for the pinned model snapshot verifier."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


CLI = Path(__file__).resolve().parents[1] / "skills/ppu-model-onboarding/scripts/verify_hf_snapshot.py"
REVISION = "7" * 40
INDEX = "model.safetensors.index.json"


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.folder = Path(work.name)
        self.entries = []
        self.add("config.json", b"{}")

    def add(self, name, payload):
        (self.folder / name).write_bytes(payload)
        size = len(payload)
        item = dict(rfilename=name, size=size)
        if name.endswith(".json"):
            item["blobId"] = hashlib.sha1(f"blob {size}\0".encode() + payload, usedforsecurity=False).hexdigest()
        else:
            item["lfs"] = dict(size=size, sha256=hashlib.sha256(payload).hexdigest())
        self.entries.append(item)

    def verify(self, code, revision=REVISION):
        info = dict(id="org/model", sha=revision, siblings=self.entries)
        (self.folder / "hub.json").write_text(json.dumps(info))
        result = subprocess.run([sys.executable, "-B", CLI, ".", "--metadata", "hub.json",
                                 "--model", "org/model", "--revision", REVISION],
                                cwd=self.folder, capture_output=True, text=True)
        self.assertEqual(result.returncode, code, result.stderr or result.stdout)
        self.assertNotIn("Traceback", result.stderr)
        return json.loads(result.stdout) if code != 2 else result.stderr

    def test_identical_names_and_sizes_do_not_prove_revision(self):
        self.add(INDEX, b'{"weight_map":{"a":"x.safetensors","b":"y.safetensors"}}')
        self.add("x.safetensors", b"abc")
        self.add("y.safetensors", b"def")
        self.assertEqual(len(self.verify(0)["verified"]), 4)
        (self.folder / "x.safetensors").write_bytes(b"bad")
        (self.folder / "y.safetensors").unlink()
        self.assertEqual(self.verify(1)["discrepancies"],
                         {"x.safetensors": "digest", "y.safetensors": "missing"})

    def test_single_file_cannot_shadow_verified_shards(self):
        self.add(INDEX, b'{"weight_map":{"a":"x.safetensors"}}')
        self.add("x.safetensors", b"abc")
        (self.folder / "model.safetensors").write_bytes(b"bad")
        self.assertIn("model.safetensors", self.verify(1)["discrepancies"])

    def test_mismatched_index_is_never_followed(self):
        self.add(INDEX, b'{"weight_map":{"a":"x.safetensors"}}')
        (self.folder / INDEX).write_bytes(b'{"weight_map":{"a":"y.safetensors"}}')
        self.assertEqual(self.verify(1)["discrepancies"], {INDEX: "digest"})

    def test_bad_metadata_and_unsafe_paths(self):
        self.add(INDEX, b'{"weight_map":{"a":"../x.safetensors"}}')
        self.assertIn("commit", self.verify(2, revision="8" * 40))
        self.assertIn("basenames", self.verify(2))
        self.entries.append(self.entries[0])
        self.assertIn("duplicate", self.verify(2))

    def test_single_file_and_unexpected_local_index(self):
        self.add("model.safetensors", b"1234")
        self.assertFalse(self.verify(0)["discrepancies"])
        (self.folder / INDEX).write_text("{}")
        self.assertIn(INDEX, self.verify(1)["discrepancies"])
        del self.entries[-1]["lfs"]
        self.assertIn("digest", self.verify(2))
