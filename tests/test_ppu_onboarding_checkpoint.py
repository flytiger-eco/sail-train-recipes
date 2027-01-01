"""Exercise the offline checkpoint inventory with small synthetic files."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = (Path(__file__).resolve().parents[1] / "skills" / "ppu-model-onboarding"
          / "scripts" / "inspect_checkpoint.py")


class CheckpointInventoryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.index = self.root / "model.safetensors.index.json"

    def inspect(self, *args, fails=False):
        result = subprocess.run([sys.executable, str(SCRIPT), str(self.root), *args],
                                capture_output=True, text=True)
        if fails:
            self.assertEqual(result.returncode, 1)
            self.assertEqual(result.stdout, "")
            self.assertNotIn("Traceback", result.stderr)
            return result.stderr
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def shard(self, name, descriptors, size):
        header = json.dumps(descriptors).encode()
        header += b" " * (-len(header) % 8)
        (self.root / name).write_bytes(len(header).to_bytes(8, "little") + header + bytes(size))

    def test_check_fused_projection_splits_before_loading(self):
        self.shard("model.safetensors", {
            "proj": dict(dtype="BF16", shape=[8192, 1], data_offsets=[0, 16384])}, 16384)
        plan = self.root / "splits.json"
        args = ("--splits", str(plan))
        plan.write_text(json.dumps({"proj": {"axis": 0, "sizes": [4096] * 3}}))
        error = self.inspect(*args, fails=True)
        self.assertIn("8192", error)
        self.assertIn("12288", error)
        plan.write_text(json.dumps({"proj": {"axis": -2, "sizes": [2048, 2048, 4096]}}))
        self.assertEqual(self.inspect(*args)["checked_splits"], 1)
        for axis, sizes in [(True, [1, 8191]), (2, [1, 8191]), (0, [True, 8191]), (0, [8192, 0])]:
            plan.write_text(json.dumps({"proj": {"axis": axis, "sizes": sizes}}))
            self.assertIn("invalid split", self.inspect(*args, fails=True))

    def test_index_only_routes_and_headers_supply_shapes(self):
        mapping = {"a": "x.safetensors", "b": "y.safetensors"}
        self.index.write_text("\n" + json.dumps({"weight_map": mapping}))
        self.shard("x.safetensors", {"a": dict(dtype="BF16", shape=[2, 3], data_offsets=[0, 12]),
                                     "__metadata__": {"example": "ignored"}}, 12)
        self.shard("y.safetensors", {"b": dict(dtype="F32", shape=[], data_offsets=[0, 4])}, 4)
        self.assertEqual(self.inspect(), dict(shards=2, tensor_count=2, payload_bytes=16,
                                              dtype_counts={"BF16": 1, "F32": 1},
                                              unchecked_dtypes=[]))
        self.assertEqual(self.inspect("--tensors")["tensors"], {
            "a": dict(shard="x.safetensors", dtype="BF16", shape=[2, 3]),
            "b": dict(shard="y.safetensors", dtype="F32", shape=[])})

    def test_single_file_and_unknown_packing(self):
        self.shard("model.safetensors", {
            "empty": dict(dtype="F32", shape=[0], data_offsets=[0, 0]),
            "w": dict(dtype="CUSTOM", shape=[8], data_offsets=[0, 4])}, 4)
        report = self.inspect()
        self.assertEqual(report["unchecked_dtypes"], ["CUSTOM"])
        self.assertEqual(report["tensor_count"], 2)

    def test_regenerated_buffers_need_exact_keys_geometry_and_evidence(self):
        self.shard("model.safetensors", {
            "layer.weight": dict(dtype="F32", shape=[2], data_offsets=[0, 8]),
            "layer.mask": dict(dtype="BOOL", shape=[2, 2], data_offsets=[8, 12]),
            "output.mask": dict(dtype="F32", shape=[], data_offsets=[12, 16])}, 16)
        file = self.root / "trace.json"
        record = dict(shape=[2, 2], dtype="BOOL", verified=True, evidence="matched eager mask")

        def check(loaded, buffers, code):
            file.write_text(json.dumps(dict(loaded=loaded, regenerated=buffers)))
            p = subprocess.run([sys.executable, str(SCRIPT), str(self.root), "--coverage", str(file)],
                               capture_output=True, text=True)
            self.assertEqual(p.returncode, code, p.stderr or p.stdout)
            return json.loads(p.stdout)["coverage"]

        loaded = ["layer.weight", "output.mask"]
        ok = check(loaded, {"layer.mask": record}, 0)
        self.assertEqual((ok["loaded"], ok["regenerated"]), (2, 1))
        gaps = check(["layer.weight"], {"*.mask": record}, 1)
        self.assertEqual(gaps["unaccounted"], ["layer.mask", "output.mask"])
        self.assertEqual(gaps["unknown"], ["*.mask"])
        for bad in (dict(record, shape=[4]), dict(record, dtype="U8"),
                    dict(record, verified=1), dict(record, evidence=" ")):
            self.assertEqual(check(loaded, {"layer.mask": bad}, 1)["invalid_buffers"], ["layer.mask"])
        file.write_text(json.dumps(dict(loaded=loaded, regenerated={"output.mask": record})))
        self.assertIn("disjoint", self.inspect("--coverage", str(file), fails=True))

    def test_index_only_reports_all_missing_shards_without_reading_payloads(self):
        self.index.write_text(json.dumps({"weight_map": {
            "a": "x.safetensors", "b": "y.safetensors",
            "c": "z.safetensors", "d": "z.safetensors"}}))
        (self.root / "y.safetensors").touch()
        result = subprocess.run([sys.executable, str(SCRIPT), str(self.index), "--index-only"],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 1, result.stderr)
        report = json.loads(result.stdout)
        self.assertEqual(report, dict(scope="index_only", indexed_keys=4,
                                      referenced_shards=["x.safetensors", "y.safetensors", "z.safetensors"],
                                      missing_shards=["x.safetensors", "z.safetensors"]))
        for name in report["missing_shards"]:
            (self.root / name).touch()
        self.assertEqual(self.inspect("--index-only")["missing_shards"], [])
        self.assertIn("header", self.inspect(fails=True))

    def test_index_only_still_rejects_invalid_routing(self):
        self.index.write_text('{"weight_map":{"w":"../x.safetensors"}}')
        self.assertIn("filename", self.inspect("--index-only", fails=True))

    def test_partial_copy_or_wrong_keys_cannot_pass(self):
        self.index.write_text('{"weight_map":{"w":"a.safetensors"}}')
        self.assertIn("missing shard", self.inspect(fails=True))
        tensor = dict(dtype="F16", shape=[2], data_offsets=[0, 4])
        self.shard("a.safetensors", {"w": tensor}, 2)
        self.assertIn("payload length", self.inspect(fails=True))
        self.shard("a.safetensors", {"wrong": tensor}, 4)
        self.assertIn("key mismatch", self.inspect(fails=True))

    def test_bad_sizes_and_overlapping_spans(self):
        tensor = dict(dtype="F32", shape=[2], data_offsets=[0, 4])
        self.shard("model.safetensors", {"a": tensor}, 4)
        self.assertIn("tensor size", self.inspect(fails=True))
        tensor["shape"] = [1]
        self.shard("model.safetensors", {"a": tensor, "b": tensor}, 8)
        self.assertIn("overlapping", self.inspect(fails=True))

    def test_reject_unsafe_or_ambiguous_index(self):
        self.index.write_text('{"weight_map":{"a":"../x.safetensors"}}')
        self.assertIn("filename", self.inspect(fails=True))
        self.index.write_text('{"weight_map":{"a":"x.safetensors","a":"y.safetensors"}}')
        self.assertIn("duplicate", self.inspect(fails=True))

    def test_torn_or_oversized_header(self):
        path = self.root / "model.safetensors"
        path.write_bytes((32).to_bytes(8, "little") + b"{")
        self.assertIn("short", self.inspect(fails=True))
        path.write_bytes((2**64 - 1).to_bytes(8, "little"))
        self.assertIn("header size", self.inspect(fails=True))

    def test_empty_index_does_not_fall_back_to_single_file(self):
        self.shard("model.safetensors", {
            "w": dict(dtype="BF16", shape=[1], data_offsets=[0, 2])}, 2)
        self.index.write_text('{"weight_map":{}}')
        self.assertIn("weight_map", self.inspect(fails=True))
