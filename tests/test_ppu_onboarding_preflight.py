"""Exercise the portable onboarding checks outside the recipe checkout."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPTS = Path(__file__).resolve().parents[1] / "skills" / "ppu-model-onboarding" / "scripts"


class PreflightTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def check(self, script, *args, code=0):
        result = subprocess.run([sys.executable, str(SCRIPTS / script), *args],
                                cwd=self.root, text=True, capture_output=True)
        self.assertEqual(result.returncode, code, result.stderr or result.stdout)
        if code == 2:
            self.assertNotIn("Traceback", result.stderr)
            self.assertEqual(result.stdout, "")
            return result.stderr
        return json.loads(result.stdout)

    def compare(self, expected, actual, code=0):
        for name, obj in (("expected.json", expected), ("actual.json", actual)):
            (self.root / name).write_text(json.dumps(obj))
        return self.check("compare_config.py", "expected.json", "actual.json",
                          code=code)["differences"]

    def test_missing_global_in_unexecuted_loader(self):
        Path(self.root / "loader.py").write_text(
            "import torch.nn as nn\n"
            "def load():\n    return nn.Module(), torch.long\n")
        Path(self.root / "train.py").write_text(
            "import torch\n"
            "raise RuntimeError('do not execute')\n"
            "def run(x):\n    return [torch.zeros(i) for i in range(len(x))]\n")
        args = ("check_python.py", "train.py", "loader.py")
        self.assertEqual(self.check(*args, code=1)["findings"], [
            {"file": "loader.py", "scope": "load", "first_line": 2, "unresolved": ["torch"]}])
        path = self.root / "loader.py"
        path.write_text("import torch\n" + path.read_text())
        self.assertEqual(self.check(*args), {"findings": []})
        path.write_text("def broken(\n")
        self.assertIn("loader.py", self.check(*args, code=2))

    def test_repeated_math_flags_even_with_different_function_names_and_comments(self):
        body = ("    for x in xs:\n        y = x * x\n"
                "        z = y + 1\n        print(z)\n")
        (self.root / "model.py").write_text("def run(xs):\n" + body)
        ref = self.root / "ref.py"
        ref.write_text("def golden(xs):\n    # second source\n" + body.replace("x * x", "x*x"))
        args = ("check_python.py", "--reference", "ref.py", "model.py")
        self.assertEqual(self.check(*args, code=1)["findings"], [
            {"file": "model.py", "lines": [3, 5], "reference_lines": [4, 6]}])
        ref.write_text("def golden(xs):\n    return [x**2 + 1 for x in xs]\n")
        self.assertEqual(self.check(*args)["findings"], [])

    def test_locate_nested_fields_without_disclosing_values(self):
        config = {"text_config": {"hidden_size": 9876, "blocks": [{"heads": 8}]},
                  "vision_config": {"hidden_size": 4321}}
        (self.root / "config.json").write_text(json.dumps(config))
        args = ("compare_config.py", "config.json", "--locate")
        report = self.check(*args, "hidden_size", "unknown", code=1)
        self.assertEqual(report["ambiguous"], ["hidden_size"])
        self.assertEqual(report["missing"], ["unknown"])
        self.assertEqual(report["paths"]["hidden_size"][0], ["text_config", "hidden_size"])
        self.assertNotIn("9876", json.dumps(report))
        self.assertEqual(self.check(*args, "heads")["paths"]["heads"], [["text_config", "blocks", 0, "heads"]])
        self.check("compare_config.py", "config.json", "config.json", "--locate", "heads", code=2)

    def test_provider_registry_distinguishes_exact_match_from_family(self):
        spec = importlib.util.spec_from_file_location("provider", SCRIPTS / "find_transformers_provider.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        config = {"model_type": "sample", "architectures": ["SampleForLM"]}
        tables = {"MODEL_FOR_CAUSAL_LM_MAPPING_NAMES": {"sample": "SampleForLM"},
                  "MODEL_FOR_OTHER_MAPPING_NAMES": {"sample": ("SampleEncoder", "SampleForLM")},
                  "MODEL_MAPPING": {"sample": "Unrelated"}}
        self.assertEqual(module.candidates(config, tables),
                         dict(scope="registry_only", model_type="sample",
                              matching_architectures=["SampleForLM"], other_candidates=["SampleEncoder"]))
        self.assertEqual(module.candidates(dict(model_type="new"), tables)["matching_architectures"], [])
        with self.assertRaises(ValueError):
            module.candidates(config, {})

    def test_layer_order_and_dropped_fields(self):
        text = dict(layers=["full", "window", "full"], window=4)
        self.assertEqual(self.compare({"text": text, "other": None},
                                      {"other": None, "text": text}), [])
        result = self.compare({"text": text}, {"text": {"layers": ["full"] * 3}}, code=1)
        self.assertEqual(result, [{"path": ["text", "layers", 1], "reason": "value"},
                                  {"path": ["text", "window"], "reason": "missing"}])

    def test_custom_fields_types_and_lengths(self):
        result = self.compare({"a.b": [False, 1, 2], "a": {"b": None}},
                              {"a.b": [0, 1.0], "a": {"c": "private value"}}, code=1)
        self.assertEqual(result, [
            dict(path=["a", "b"], reason="missing"), dict(path=["a", "c"], reason="extra"),
            dict(path=["a.b"], reason="length", expected=3, actual=2),
            dict(path=["a.b", 0], reason="type"), dict(path=["a.b", 1], reason="type")])

    def test_invalid_or_empty_configs_cannot_match(self):
        for data in ('{}', '[]', '{"x":1,"x":2}', '{"x":NaN}', '{'):
            with self.subTest(data=data):
                (self.root / "bad.json").write_text(data)
                self.check("compare_config.py", "bad.json", "bad.json", code=2)

    def layout(self, *args, world="16", accumulation="6", code=0):
        return self.check("check_megatron_layout.py", "--world-size", world,
                          "--tp", "2", "--pp", "2", "--cp", "1", "--micro-batch", "2",
                          "--accumulation", accumulation, "--global-batch", "48", *args, code=code)

    def test_uneven_stages_and_expert_parallelism(self):
        result = self.layout("--ep", "4", "--etp", "1", "--layers", "8",
                             "--stage-blocks", "0,1,2", "3,4,5,6,7")
        self.assertEqual(result, dict(dp=4, computed_global_batch=48, errors=[],
                                      model_constraints="not_checked"))

    def constrained(self, rules, *stages, code=0):
        (self.root / "rules.json").write_text(json.dumps(rules))
        return self.layout("--layers", "8", "--stage-blocks", *stages,
                           "--constraints", "rules.json", code=code)

    def test_contiguous_blocks_can_break_model_dependencies(self):
        rules = {"first_stage": [3], "same_stage": [[2, 3], [4, 7]], "stage_sizes": [4, 4]}
        failed = self.constrained(rules, "0,1,2", "3,4,5,6,7", code=1)
        self.assertEqual(len(failed["errors"]), 3)
        self.assertEqual(failed["model_constraints"], "violated")
        passed = self.constrained(rules, "0,1,2,3", "4,5,6,7")
        self.assertEqual(passed["model_constraints"], "supplied_rules_passed")

    def test_invalid_rules_cannot_silently_pass(self):
        for rules in ({"same_stage": [[0, 8]]}, {"first_stage": [False]},
                      {"same_stage": [[1]]}, {"first_stage": []},
                      {"stage_sizes": [3, 4]}, {"typo": [1]}):
            with self.subTest(rules=rules):
                self.constrained(rules, "0,1,2,3", "4,5,6,7", code=2)
        self.layout("--constraints", "missing.json", code=2)

    def test_wrong_batch_and_uniform_offset_fail_together(self):
        result = self.layout("--layers", "8", "--stage-blocks", "0,1,2", "4,5,6,7,8",
                             accumulation="3", code=1)
        self.assertEqual(result["computed_global_batch"], 24)
        errors = "\n".join(result["errors"])
        self.assertIn("global batch", errors)
        self.assertIn("stage 1 local 0: expected block 3, got 4", errors)

    def test_swap_and_truncated_or_missing_stage(self):
        for stages in (["0,1,2", "4,3,5,6,7"], ["0,1,2", "3,4,5,6"], ["0,1,2,3,4,5,6,7"]):
            with self.subTest(stages=stages):
                self.assertTrue(self.layout("--layers", "8", "--stage-blocks", *stages,
                                            code=1)["errors"])

    def test_invalid_parallel_groups_and_partial_inputs(self):
        self.assertNotIn("dp", self.layout(world="15", code=1))
        self.assertTrue(self.layout("--ep", "3", "--etp", "1", code=1)["errors"])
        self.layout("--ep", "4", code=2)
        self.layout("--layers", "8", code=2)
        self.layout(accumulation="0", code=2)
