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
        if name.endswith((".json", ".py")):
            item["blobId"] = hashlib.sha1(f"blob {size}\0".encode() + payload, usedforsecurity=False).hexdigest()
        else:
            item["lfs"] = dict(size=size, sha256=hashlib.sha256(payload).hexdigest())
        self.entries.append(item)

    def verify(self, code, revision=REVISION, include=()):
        info = dict(id="org/model", sha=revision, siblings=self.entries)
        (self.folder / "hub.json").write_text(json.dumps(info))
        result = subprocess.run([sys.executable, "-B", CLI, ".", "--metadata", "hub.json",
                                 "--model", "org/model", "--revision", REVISION,
                                 *(arg for name in include for arg in ("--include", name))],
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

    def test_tokenizer_and_source_can_drift_independently_of_weights(self):
        self.add("model.safetensors", b"abc")
        (self.folder / "tokenizer").mkdir()
        self.add("tokenizer/config.json", b'{"v":1}')
        self.add("modeling.py", b"raise RuntimeError")
        self.add("vocab.model", b"vocab")
        inputs = ["tokenizer/config.json", "modeling.py", "vocab.model"]
        verified = self.verify(0, include=inputs)
        self.assertTrue(set(inputs).issubset(verified["verified"]))
        (self.folder / inputs[0]).write_bytes(b'{"v":2}')
        (self.folder / inputs[1]).write_bytes(b"")
        (self.folder / inputs[2]).unlink()
        self.assertFalse(self.verify(0)["discrepancies"])
        self.assertEqual(self.verify(1, include=inputs)["discrepancies"],
                         {inputs[0]: "digest", inputs[1]: "size", inputs[2]: "missing"})

    def test_only_explicit_auxiliary_paths_with_metadata(self):
        self.add("model.safetensors", b"abc")
        (self.folder / "link").symlink_to(self.folder, target_is_directory=True)
        for name in ("/absolute", "x/../b", "dir\\file", "a//b", "config.json",
                     "foo.safetensors", "link/config.json", "unknown"):
            with self.subTest(name=name):
                self.verify(2, include=[name])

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

    def test_manifest_names_must_be_canonical_relative_paths(self):
        self.add("model.safetensors", b"abc")
        for name in ("/absolute", "../parent", "x/../b", "./a", ".", "..",
                     "a//b", "trailing/", "dir\\file", "a:b", "bad\nname", "bad\x01name",
                     "bad\x7fname", "bad\x85name"):
            self.entries.append({"rfilename": name, "size": 1,
                                 "lfs": {"size": 1, "sha256": "0" * 64}})
            with self.subTest(name=name):
                self.verify(2)
            self.entries.pop()

    def test_empty_auxiliary_files_can_be_included(self):
        self.add("model.safetensors", b"abc")
        self.add("empty.py", b"")
        self.add("empty.model", b"")
        report = self.verify(0, include=["empty.py", "empty.model"])
        self.assertTrue({"empty.py", "empty.model"}.issubset(report["verified"]))
        self.assertFalse(report["discrepancies"])

    def test_empty_main_files_and_bad_sizes_are_rejected(self):
        self.entries.clear()
        self.add("config.json", b"")
        self.add("model.safetensors", b"abc")
        self.verify(2)
        self.entries.clear()
        self.add("config.json", b"{}")
        self.add("model.safetensors", b"")
        self.verify(2)

    def test_bad_sizes_on_an_otherwise_valid_snapshot(self):
        self.add("model.safetensors", b"abc")
        self.add("aux.json", b"abc")
        self.verify(0, include=["aux.json"])
        for bad in (None, True, "3", 3.0, -1):
            self.entries[-1]["size"] = bad
            with self.subTest(size=bad):
                self.verify(2, include=["aux.json"])

    def test_cached_blob_file_links_remain_supported(self):
        self.add("model.safetensors", b"abc")
        blobs = self.folder / "blobs"
        blobs.mkdir()
        payload = b"vocab"
        (blobs / "digest").write_bytes(payload)
        (self.folder / "vocab.model").symlink_to(Path("blobs") / "digest")
        self.entries.append({"rfilename": "vocab.model", "size": len(payload),
                             "lfs": {"size": len(payload),
                                     "sha256": hashlib.sha256(payload).hexdigest()}})
        report = self.verify(0, include=["vocab.model"])
        self.assertIn("vocab.model", report["verified"])
        self.assertFalse(report["discrepancies"])
