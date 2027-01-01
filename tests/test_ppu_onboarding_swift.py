"""Exercise the Swift inspection CLI with offline fixture packages."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "skills/ppu-model-onboarding/scripts/inspect_swift.py"


class SwiftInspection(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = {"model_type": "base", "architectures": ["Demo"],
                       "auto_map": {"AutoModel": "untrusted.Demo"}}
        self.write("untrusted.py", "raise AssertionError('checkpoint code imported')")
        self.write("swift/__init__.py", "print('loading')\n__version__='dev'\nclass Seq2SeqTrainer: pass")
        self.write("swift/model.py", """
from types import SimpleNamespace as Data
class Loader: pass
group = Data(models=[Data(hf_model_id='org/model', ms_model_id='org/alias')],
             template='custom', requires=['available'])
meta = Data(architectures=['Demo'], model_groups=[group], loader=Loader,
            template='base', requires=['missing'])
MODEL_MAPPING = {'native': meta}
""")
        self.write("transformers/__init__.py", "__version__='local'\nfrom .implementation import Demo")
        self.write("transformers/implementation.py", "class Demo: pass")
        self.write("transformers/models/auto/modeling_auto.py", "MODEL_FOR_LM_MAPPING_NAMES={'base':'Demo'}")
        self.write("transformers/utils/versions.py", """
def require_version(req):
    if req != 'available':
        raise ImportError(req)
""")

    def write(self, name, contents):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents, encoding="utf-8")
        return str(path)

    def run_cli(self, code, *args):
        self.write("config.json", json.dumps(self.config))
        proc = subprocess.run([sys.executable, "-B", "-S", str(SCRIPT), str(self.root), *args],
                              capture_output=True, text=True, cwd=self.root,
                              env=dict(os.environ, PYTHONPATH=str(self.root)))
        self.assertEqual(proc.returncode, code, proc.stderr + proc.stdout)
        if code == 2:
            self.assertEqual(proc.stdout, "")
            return proc.stderr
        return json.loads(proc.stdout)

    def test_source_checkout_and_exact_group(self):
        for name in ("org/model", "org/alias"):
            data = self.run_cli(0, "--model-id", name)
            self.assertEqual(data["scope"], "imports_and_registry_only")
            self.assertEqual(data["trainer"], "swift.Seq2SeqTrainer")
            self.assertEqual(data["registrations"], [
                dict(model_type="native", loader="swift.model.Loader", template="custom",
                     architectures=["Demo"], exact_id=True, unmet_requirements=[])])
            self.assertNotIn(str(self.root), json.dumps(data))

    def test_other_organization_and_missing_requirement(self):
        row = self.run_cli(1, "--model-id", "other/model")["registrations"][0]
        self.assertFalse(row["exact_id"])
        self.assertEqual(row["unmet_requirements"], ["missing"])

    def test_ambiguous_and_missing_architecture(self):
        with (self.root / "swift/model.py").open("a") as f:
            f.write("MODEL_MAPPING['other'] = meta\n")
        self.assertEqual(len(self.run_cli(1, "--model-id", "org/model")["registrations"]), 2)
        self.config["architectures"] = ["Unknown"]
        self.assertEqual(self.run_cli(1)["registrations"], [])
        self.run_cli(1, "--model-id", "org/model")

    def test_compare_loaded_source_even_if_versions_are_equal(self):
        for code, source in ((0, "class Demo: pass"), (1, "class Demo: ...")):
            data = self.run_cli(code, "--reference", self.write("expected.py", source),
                                "--model-id", "org/model")
            self.assertEqual(data["source"]["matches"], code == 0)
            self.assertEqual(data["source"]["symbol"], "transformers.implementation.Demo")

    def test_non_builtin_config_cannot_request_import(self):
        self.config["architectures"] = ["untrusted"]
        self.assertIn("built-in", self.run_cli(2, "--reference", "untrusted.py"))

    def test_loader_can_defer_a_missing_dependency_until_construction(self):
        args = ("--model-id", "org/model", "--require-import", "helper.submodule")
        self.write("helper/__init__.py", "")
        self.assertIn("helper.submodule", self.run_cli(2, *args))
        self.write("helper/submodule.py", "print('loaded')")
        self.assertEqual(self.run_cli(0, *args)["extra_imports"], ["helper.submodule"])
        self.assertIn("dotted", self.run_cli(2, "--require-import", "../helper"))

    def test_dependency_import_failure_is_not_a_registry_miss(self):
        self.write("swift/model.py", "import absent_test_requirement")
        self.assertIn("absent_test_requirement", self.run_cli(2))


if __name__ == "__main__":
    unittest.main()
