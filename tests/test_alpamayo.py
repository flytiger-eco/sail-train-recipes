"""Run with the Python standard library from the repository root. No accelerator or network needed."""
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
FAMILY = ROOT / "best_practice/alpamayo"
GYM = FAMILY / "alpamayo1.5/Alpamayo.AlpaGym"
SUPER = FAMILY / "alpamayo2/Alpamayo2Super"
BUILD = ROOT / "dockers/alpamayo/Alpamayo.AlpaGym"


def load(name, directory=GYM):
    spec = importlib.util.spec_from_file_location(name, directory / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


seeds = load("session_seeds")
metrics = load("metrics")
guard = load("guard")


class AlpamayoTest(unittest.TestCase):
    def test_sft_launchers(self):
        for recipe in ("alpamayo1/Alpamayo1SFT", "alpamayo1.5/Alpamayo1.5SFT",
                       "alpamayo2/Alpamayo2Edge"):
            entry = FAMILY / recipe / "train.sh"
            subprocess.run(["bash", "-n", entry], check=True)
            self.assertIn(recipe, (FAMILY / "README.md").read_text())
        rl = FAMILY / "alpamayo1_x/OpenLoopRL/train.py"
        compile(rl.read_text(), str(rl), "exec")

    def test_sft_intervals(self):
        metrics = load("sft_metrics", FAMILY)
        state = {"global_step": 4, "log_history": [
            {"step": step, "loss": 1. / step} for step in range(1, 5)
        ]}
        lines = [f"2026-01-01T00:00:{t:02}.123456789Z {{'{key}': 1}}"
                 for t, key in [(1, "loss"), (3, "loss"), (10, "eval_loss"),
                                (20, "loss"), (24, "loss")]]
        result = metrics.summarize(state, lines, 6)
        self.assertEqual(result["timed_intervals"], 2)
        self.assertEqual(result["samples_per_second"], 2)
        with self.assertRaises(ValueError):
            metrics.summarize(state, lines[:-1], 6)
        state["log_history"][1]["loss"] = float("nan")
        with self.assertRaises(ValueError):
            metrics.summarize(state, lines, 6)

    def test_source_locks(self):
        lock = json.loads((BUILD / "versions.lock.json").read_text())
        pin = lock["native_source_requirements"]["tiny-cuda-nn"]
        self.assertEqual(pin, "9555f524ce4915b240392f5544cec39cf0e16cd2")
        self.assertIn("official_pin_reproduced=False", (BUILD / "build_m890.py").read_text())
        for repo in json.loads((BUILD / "runtime.lock.json").read_text())["repos"].values():
            self.assertRegex(repo["commit"], r"^[0-9a-f]{40}$")
            if "patch" in repo:
                patch = ROOT / "dockers/patches" / repo["patch"]
                self.assertEqual(sha256(patch.read_bytes()).hexdigest(), repo["patch_sha256"])
        for directory in [GYM, BUILD]:
            for file in directory.rglob("*.py"):
                compile(file.read_text(), str(file), "exec")

    def test_shell_and_model_index(self):
        for path in [BUILD / "build.sh", GYM / "train.sh", SUPER / "train_alpamayo2_super_full.sh",
                     *list((GYM / "runtime/bin_shims").iterdir())]:
            subprocess.run(["bash", "-n", path], check=True)
        for recipe in [GYM, SUPER]:
            self.assertTrue((recipe / "README.md").is_file())
            self.assertIn(str(recipe.relative_to(ROOT)), (ROOT / "README.md").read_text())

    def test_device_guard(self):
        gpus = [{"uuid": f"id-{i}", "index": str(i), "memory.used": "0"} for i in range(8)]
        job = {"pid": "123", "gpu_uuid": "id-7"}
        self.assertEqual(guard.idle_errors(gpus, [job]), [])
        self.assertTrue(guard.classify(gpus, [job], {123}))
        job["gpu_uuid"] = "id-6"
        self.assertTrue(guard.idle_errors(gpus, [job]))
        self.assertEqual(guard.classify(gpus, [job], {123}), [])
        gpus[3]["memory.used"] = "9000"
        self.assertTrue(guard.idle_errors(gpus, []))
        with self.assertRaises(RuntimeError):
            guard.idle_errors(gpus[:-1], [])
        gpus[7]["uuid"] = "id-0"
        with self.assertRaises(RuntimeError):
            guard.idle_errors(gpus, [])

    def test_session_seeds(self):
        fmt = "Started AlpaGym driver session={} seed={}\n"
        config = dict(batch_size=1, n_generation=4)
        log = "".join(fmt.format(i, 2345 + i) for i in reversed(range(12)))
        result = seeds.audit(log, 2, config, 2345)
        self.assertEqual(result["extra_starts"], 4)
        for invalid in [log.replace("2346", "2345"), log.replace("session=2 ", "session=1 "),
                        log + fmt.format(12, 2357), log[:100]]:
            with self.assertRaises(ValueError):
                seeds.audit(invalid, 2, config, 2345)

    def test_session_overlay(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root / "source/daemon/engine.py"
            p.parent.mkdir(parents=True)
            code = "def choose():\n    return " + seeds.UPSTREAM + "\n"
            p.write_text(code)
            overlay = seeds.prepare_overlay(root / "source", root, 2345)
            self.assertEqual(p.read_text(), code)
            namespace = {}
            exec((overlay / "alpasim_runtime/daemon/engine.py").read_text(), namespace)
            self.assertEqual([namespace["choose"]() for _ in range(3)], [2345, 2346, 2347])
            p.write_text("def choose(): return 0")
            with self.assertRaises(RuntimeError):
                seeds.prepare_overlay(root / "source", root, 1)

    def test_complete_finite_reports(self):
        row = ("Train report data from total 4 rollouts: train/loss_avg: -1e-7, "
               "train/loss_max: 1.1, train/grad_norm: 0.06, train/reward_mean: 0.3, train/reward_std: 0.01\n")
        self.assertEqual(metrics.reports(row * 2, 2)[1]["loss"], -1e-7)
        for invalid in [row, row * 3, row.replace("0.06", "nan") + row, row.replace("loss_avg", "other") + row]:
            with self.assertRaises(ValueError):
                metrics.reports(invalid, 2)

    def test_super_dry_run(self):
        # Build only the package layout the shell launcher needs to locate its DeepSpeed config.
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = root / "alpamayo2_sft"
            (pkg / "configs/deepspeed").mkdir(parents=True)
            (pkg / "__init__.py").touch()
            (pkg / "configs/deepspeed/zero3.json").write_text("{}")
            (root / "config.json").write_text("{}")
            env = dict(os.environ, CACHE_ROOT=tmp, MODEL_PATH=tmp, DATA_PATH=tmp, PYTHONPATH=tmp,
                       PYTHON_BIN=sys.executable, DRY_RUN="1", PREFETCH_FACTOR="2")
            for workers, expected in [("0", "null"), ("4", "2")]:
                env["DATALOADER_NUM_WORKERS"] = workers
                output = subprocess.check_output(["bash", SUPER / "train_alpamayo2_super_full.sh"], env=env, text=True)
                self.assertIn("trainer.dataloader_prefetch_factor=" + expected, output)


if __name__ == "__main__":
    unittest.main()
