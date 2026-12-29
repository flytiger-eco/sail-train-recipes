"""Check local workflow wiring with Ruby's standard YAML parser, offline."""
import json
from pathlib import Path
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github/workflows"

LOAD = """
require 'yaml'
require 'json'
def check_keys(node)
  if node.mapping?
    keys = node.children.each_slice(2).map { |key, _| key.value }
    abort "Duplicate keys: #{keys}" unless keys.uniq == keys
  end
  node.children&.each { |child| check_keys(child) }
end
ARGV.each do |file|
  source = File.read(file)
  check_keys(YAML.parse(source))
  data = YAML.safe_load(source)
  data['on'] = data.delete(true) if data.key?(true)
  puts JSON.generate(data)
end
"""


class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        paths = sorted(WORKFLOWS.glob("*.yml"))
        output = subprocess.check_output(["ruby", "-e", LOAD, *paths], text=True)
        cls.flows = {path.name: json.loads(line) for path, line in zip(paths, output.splitlines())}

    def test_workflow_dependencies_and_shell(self):
        for name, flow in self.flows.items():
            jobs = flow["jobs"]
            for key, job in jobs.items():
                with self.subTest(workflow=name, job=key):
                    needs = job.get("needs", [])
                    for dep in [needs] if isinstance(needs, str) else needs:
                        self.assertIn(dep, jobs)
                        self.assertNotEqual(dep, key)
                    for step in job.get("steps", []):
                        if "run" in step and step.get("shell", "bash") == "bash":
                            subprocess.run(["bash", "-n"], input=step["run"], text=True, check=True)

    def test_build_call(self):
        caller = self.flows["build-images.yml"]
        self.assertEqual(set(caller["on"]), {"workflow_dispatch", "push"})
        self.assertEqual(caller["on"]["push"]["branches"], ["master"])
        self.assertFalse(caller["on"]["workflow_dispatch"]["inputs"]["push"]["default"])
        build = caller["jobs"]["build"]
        self.assertIn("has_images", build["if"])
        self.assertFalse(build["strategy"]["fail-fast"])
        target = self.flows[Path(build["uses"]).name]
        interface = target["on"]["workflow_call"]
        for section, field in [("inputs", "with"), ("secrets", "secrets")]:
            declared = interface[section]
            required = {k for k, v in declared.items() if v.get("required")}
            self.assertLessEqual(required, build[field].keys())
            self.assertLessEqual(build[field].keys(), declared.keys())
        steps = target["jobs"]["build"]["steps"]
        docker = next(s for s in steps if s.get("id") == "docker")["with"]
        self.assertEqual(build["with"]["case_path"], "${{ matrix.id }}")
        self.assertEqual(docker["context"], "${{ inputs.case_path }}")
        self.assertEqual(docker["file"], docker["context"] + "/Dockerfile")
        self.assertEqual(docker["push"], "${{ inputs.push }}")

    def test_release_queue_preserves_pending_builds(self):
        concurrency = self.flows["_docker-build.yml"]["jobs"]["build"]["concurrency"]
        self.assertIn("inputs.name", concurrency["group"])
        self.assertEqual(concurrency.get("queue", "single"), "max")
        self.assertFalse(concurrency.get("cancel-in-progress", False))

    def test_pr_and_training_are_separate(self):
        ci = self.flows["ci.yml"]
        self.assertIn("edited", ci["on"]["pull_request"]["types"])
        self.assertEqual(ci["permissions"]["contents"], "read")
        self.assertIn("validate", ci["jobs"]["recipe-ci"]["needs"])
        self.assertEqual(self.flows["qwen35-train-ci.yml"]["on"].keys(), {"workflow_dispatch"})
