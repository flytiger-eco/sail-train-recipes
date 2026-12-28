#!/usr/bin/env python3
"""Validate the integrated candidate offline; never certify build or training acceptance."""
import argparse
import ast
import csv
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
NAME = HERE.name
DRIVERS = REPO / "dockers/embodied_ai" / NAME
sys.path.insert(0, str(DRIVERS))
PATCHES = REPO / "dockers/patches/embodied_ai"
DOCKERFILE = REPO / "dockers" / f"Dockerfile.{NAME}"
REQUIREMENTS = REPO / "dockers/requirements/embodied_ai" / f"{NAME}.runtime.txt"
LOCK = json.loads((DRIVERS / "source-lock.json").read_text())
SCRATCH = None
PATCH_SOURCES = {}


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def payload():
    paths = [DOCKERFILE, REQUIREMENTS, *PATCHES.glob(f"{NAME}.*.patch")]
    for root in (HERE, DRIVERS):
        paths.extend(path for path in root.rglob("*") if path.is_file())
    return sorted(set(paths))


def execute(args, **kwargs):
    return subprocess.run(args, text=True, capture_output=True, timeout=30, **kwargs)


def fixture_elf(name=b"libcudart.so.13"):
    strings = b"\0" + name + b"\0"
    version_offset = 256 + len(strings)
    data = bytearray(version_offset + 32)
    data[:6] = b"\x7fELF\x02\x01"
    struct.pack_into("<Q", data, 0x28, 64)
    struct.pack_into("<HH", data, 0x3A, 64, 3)
    struct.pack_into("<IIQQQQ", data, 128, 0, 3, 0, 0, 256, len(strings))
    struct.pack_into("<IIQQQQ", data, 192, 0, 0x6FFFFFFE, 0, 0, version_offset, 32)
    struct.pack_into("<I", data, 192 + 0x28, 1)
    data[256:version_offset] = strings
    struct.pack_into("<HHIII", data, version_offset, 1, 1, 1, 16, 0)
    struct.pack_into("<IHHII", data, version_offset + 16, 0, 0, 1, 1, 0)
    return bytes(data)


class DeliveryChecks(unittest.TestCase):
    def test_g1_validation_panels(self):
        def read(name):
            with (HERE / "reports" / name).open(encoding="utf-8", newline="") as f:
                return list(csv.DictReader(f))

        panels = read("g1-seeds.csv")
        outcomes = read("g1-seeds-motions.csv")
        checks = read("fresh-pairs.csv")
        self.assertEqual(len(panels), 6)
        self.assertEqual(len(outcomes), 6 * 128)
        for platform, total, always in (("baseline", 362, 114), ("M890", 366, 116)):
            trials = [r for r in panels if r["trained_on"] == platform]
            self.assertCountEqual([r["eval_seed"] for r in trials], ["42", "1337", "2026"])
            common = set(range(1, 129))
            for trial in trials:
                rows = [r for r in outcomes if r["trained_on"] == platform
                        and r["eval_seed"] == trial["eval_seed"]]
                self.assertCountEqual([int(r["motion"]) for r in rows], range(1, 129))
                self.assertTrue(all(r["finished"] in {"0", "1"} for r in rows))
                passed = {int(r["motion"]) for r in rows if r["finished"] == "1"}
                self.assertEqual(len(passed), int(trial["completed"]))
                self.assertEqual(128 - len(passed), int(trial["total_stops"]))
                self.assertEqual(sum(r["first_stop"] == "foot_pos_xyz" for r in rows),
                                 int(trial["ankle_stops"]))
                common &= passed
            self.assertEqual(sum(int(r["completed"]) for r in trials), total)
            self.assertEqual(len(common), always)
            samples = [r for r in checks if r["policy_trained_on"] == platform]
            self.assertCountEqual([r["field"] for r in samples],
                                  ["actions", "rewards", "dones", "joint_pos", "joint_vel",
                                   "root_pos", "root_quat"])
            self.assertEqual(sum(int(r["values"]) for r in samples), 294912)
            self.assertTrue(all(int(r["bitwise_different_elements"]) == 0 for r in samples))

    def test_isaaclab_offline_dependencies(self):
        # setup_runtime installs with --no-deps, including editable IsaacLab packages.
        required = {
            "flaky", "junitparser", "pytest", "pytest-mock", "moviepy", "tensorboard", "numba",
            "flatdict", "packaging", "wheel", "setuptools",
            # Supporting packages for the selected test, video, logging and JIT tools.
            "iniconfig", "pluggy", "imageio-ffmpeg", "proglog", "python-dotenv",
            "grpcio", "markdown", "tensorboard-data-server", "llvmlite",
        }
        pins = {}
        for line in REQUIREMENTS.read_text().splitlines():
            match = re.fullmatch(r"([\w.-]+)\s*==\s*([\w.+-]+)", line.partition("#")[0].strip())
            if match:
                name = re.sub(r"[-_.]+", "-", match[1].lower())
                self.assertNotIn(name, pins, f"Duplicate pin for {name}")
                pins[name] = match[2]
        self.assertFalse(required - pins.keys(), f"Missing exact pins for {sorted(required - pins.keys())}")
        self.assertEqual(pins["flatdict"], "4.0.1", "Required by isaaclab")
        self.assertLess(int(pins["packaging"].split(".")[0]), 24, "isaaclab_rl requires packaging<24")
        # wheel 0.48.0 requires packaging>=24. Recheck the build pair before changing it.
        self.assertEqual((pins["wheel"], pins["setuptools"]), ("0.45.1", "80.9.0"))

    def test_english_and_no_personal_paths(self):
        han = re.compile(r"[\u3400-\u9fff]")
        personal = re.compile(r"/(?:cpfs/(?:share|transfer)[^\s\"']*|home/[^/\s]+|root/(?:\.qoder|\.cache))")
        for path in payload():
            if path.suffix == ".png":
                continue
            with self.subTest(file=str(path.relative_to(REPO))):
                raw = path.read_bytes()
                if path.suffix == ".gz":
                    raw = gzip.decompress(raw)
                text = raw.decode("utf-8")
                self.assertIsNone(han.search(text))
                self.assertIsNone(personal.search(text))

    def test_no_binaries_or_links(self):
        for path in payload():
            with self.subTest(file=path.name):
                self.assertFalse(path.is_symlink())
                self.assertNotIn(path.suffix, {".so", ".pt", ".whl", ".pyc", ".npz"})
                self.assertNotIn("__pycache__", path.parts)

    def test_shell_and_python_syntax(self):
        for path in payload():
            if path.suffix == ".py":
                ast.parse(path.read_text(), filename=str(path))
            elif path.suffix == ".sh":
                result = execute(["bash", "-n", str(path)])
                self.assertEqual(result.returncode, 0, result.stderr)
        readme = (HERE / "README.md").read_text()
        for snippet in re.findall(r"```bash\n(.*?)```", readme, re.S):
            result = execute(["bash", "-n"], input=snippet)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_readme_links(self):
        for target in re.findall(r"\]\(([^)]+)\)", (HERE / "README.md").read_text()):
            self.assertFalse(target.startswith("/"), target)
            if "://" not in target:
                path = (HERE / target.split("#")[0]).resolve()
                self.assertTrue(path.is_relative_to(REPO))
                self.assertTrue(path.exists(), target)

    def test_docker_copy_closure(self):
        text = DOCKERFILE.read_text()
        self.assertIn("ARG BASE_IMAGE\nFROM ${BASE_IMAGE}", text)
        for line in text.splitlines():
            if line.startswith("COPY "):
                source = (REPO / line.split()[1]).resolve()
                self.assertTrue(source.is_relative_to(REPO))
                self.assertTrue(source.exists(), line)
        for suffix in ("physx1073", "warp150", "wbc"):
            self.assertEqual(text.count(f"../../patches/{NAME}.{suffix}.patch"), 2)
        self.assertNotIn("/dev/alixpu_ppu", text)

    def test_pins_and_command_contract(self):
        self.assertFalse(LOCK["release_ready"])
        self.assertEqual(len(LOCK["sources"]), 7)
        for source in LOCK["sources"].values():
            self.assertRegex(source["commit"], r"^[0-9a-f]{40}$")
            self.assertTrue(source["url"].startswith("https://github.com/"))
        contract = json.loads((DRIVERS / "training-command.json").read_text())
        self.assertTrue(contract["ready_to_execute"])
        self.assertTrue(contract["runtime_receipt_required"])
        self.assertFalse(contract["fresh_training_accepted"])
        self.assertIn("++algo.config.num_learning_iterations=43550", contract["arguments"])
        self.assertIn("++manager_env.config.terrain_type=plane", contract["arguments"])
        inventory = REQUIREMENTS.read_text().splitlines()
        for name in ('app', 'asset', 'benchmark', 'core', 'gui', 'kernel', 'replicator', 'rl',
                     'robot', 'robot-motion', 'robot-setup', 'sensor', 'storage', 'utils'):
            self.assertIn(f'isaacsim-{name}==4.5.0.0', inventory)
        for requirement in ('osqp==0.6.7.post3', 'qdldl==0.1.7.post5', 'pyperclip==1.9.0',
                            'rich==15.0.0', 'markdown-it-py==4.2.0', 'mdurl==0.1.2'):
            self.assertIn(requirement, inventory)

    def test_offline_ground_rejects_corruption(self):
        script = HERE / "prepare_ground.sh"
        subprocess.run(["bash", "-n", str(script)], check=True)
        with tempfile.TemporaryDirectory(dir=SCRATCH) as tmp:
            grid = Path(tmp) / "Isaac/Environments/Grid"
            grid.mkdir(parents=True)
            asset = grid / "default_environment.usd"
            asset.write_bytes(b"corrupt")
            result = subprocess.run(["bash", str(script), tmp], capture_output=True, text=True,
                                    env={**os.environ, "LC_ALL": "C"})
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("default_environment.usd: FAILED", result.stdout)
            self.assertEqual(asset.read_bytes(), b"corrupt")

    def test_no_forced_exit(self):
        tree = ast.parse((DRIVERS / "train_agent.py").read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                self.assertNotEqual(node.func.attr, "_exit")
        text = (DRIVERS / "train_agent.py").read_text()
        self.assertIn("args_cli.fast_shutdown = False", text)
        self.assertIn("traceback.print_exc()", text)
        self.assertIn("env.close()", text)
        self.assertLess(text.index("_close_training_env(_recipe_env, _recipe_app)"), text.index("_recipe_app.close()"))
        self.assertEqual(text.count('globals()["_recipe_env"] = env'), 1)
        self.assertLess(text.index('globals()["_recipe_env"] = env'), text.index('env = ManagerEnvWrapper('))
        self.assertIn("_recipe_app.close()", text)

    def test_csv_hashes_iterations_and_all_means(self):
        plots = load("recipe_plots", HERE / "reports/plot_training_results.py")
        summary, data = plots.read_data()
        self.assertEqual(summary["cross_card_judgement"]["verdict"], "FAIL")
        self.assertFalse(summary["current_recipe_build_verified"])
        self.assertFalse(summary["historical_normal_shutdown_verified"])
        for run in summary["runs"]:
            self.assertEqual(run["checkpoint"]["global_step"], 43540)
            self.assertEqual(len(data[run["seed"]]["metrics"]["iteration"]), 2000)
        self.assertEqual(plots.trailing_mean([1., 3., 5.], 2), [1., 2., 4.])

    def test_visualization_hashes_and_png_metadata(self):
        manifest = json.loads((HERE / "reports/visualization-assets.json").read_text())
        self.assertTrue(manifest["historical_only"])
        for record in manifest["sources"] + manifest["assets"]:
            path = HERE / "reports" / record["file"]
            self.assertEqual(digest(path), record["sha256"], path.name)
            if "bytes" in record:
                self.assertEqual(path.stat().st_size, record["bytes"])
        for record in manifest["assets"]:
            raw = (HERE / "reports" / record["file"]).read_bytes()
            self.assertEqual(raw[:8], b"\x89PNG\r\n\x1a\n")
            offset = 8
            while offset < len(raw):
                size, = struct.unpack_from(">I", raw, offset)
                kind = raw[offset + 4:offset + 8]
                if kind in (b"tEXt", b"iTXt", b"zTXt"):
                    metadata = raw[offset + 8:offset + 8 + size]
                    self.assertTrue(metadata.isascii())
                offset += size + 12
            self.assertEqual(offset, len(raw))

    def test_preflight_receipt_hashes_and_lock_flip(self):
        preflight = load("recipe_preflight", DRIVERS / "preflight.py")
        lock = {**LOCK, "release_ready": True, "unresolved": []}
        path = SCRATCH / "flipped-lock.json"
        path.write_text(json.dumps(lock))
        self.assertFalse(preflight.inspect(path)["ready"])
        root = SCRATCH / "receipt-root"
        root.mkdir()
        files = ['runtime/environment.json', 'runtime/assembly.json', 'runtime/omni-build.json',
                 'runtime/build/warp/warp/bin/warp.so',
                 'runtime/staging/omni.physx.foundation/bin/libPhysXGpu_64.so']
        for name in files:
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text('fixture only\n')
        from setup_runtime import ARTIFACT_ROOTS, runtime_manifest
        for name in ARTIFACT_ROOTS:
            target = root / name
            if name.endswith('.json') and not target.exists():
                target.write_text('fixture only\n')
            elif not name.endswith('.json'):
                target.mkdir(parents=True, exist_ok=True)
        interpreter = root / 'runtime/packman/python/python'
        interpreter.parent.mkdir(parents=True)
        interpreter.write_text('fresh interpreter fixture\n')
        (root / 'runtime/python310/python').symlink_to(interpreter)
        hashes, links = runtime_manifest(root)
        self.assertIn(str(interpreter.relative_to(root)), hashes)
        receipt = {'schema_version': 2, 'recipe': NAME, 'ready': True, 'fresh_build_verified': True,
                   'source_lock_sha256': digest(path),
                   'driver_sha256': {p.name: digest(p) for p in DRIVERS.iterdir() if p.is_file()},
                   'files': hashes, 'symlinks': links}
        (root / 'setup-status.json').write_text(json.dumps(receipt))
        self.assertTrue(preflight.inspect(path, root)['ready'])
        (root / files[0]).write_text('changed\n')
        self.assertFalse(preflight.inspect(path, root)['ready'])
        self.assertFalse(preflight.inspect(DRIVERS / 'source-lock.json', root)['ready'])
        (root / files[0]).write_text('fixture only\n')
        self.assertTrue(preflight.inspect(path, root)['ready'])
        (root / 'runtime/venv310/added.pth').write_text('unexpected import\n')
        self.assertFalse(preflight.inspect(path, root)['ready'])
        (root / 'runtime/packman/python/python').write_text('changed interpreter\n')
        hashes, _ = runtime_manifest(root)
        self.assertNotEqual(hashes[str(interpreter.relative_to(root))], receipt['files'][str(interpreter.relative_to(root))])

    def test_setup_license_refusal_and_no_overwrite(self):
        image = SCRATCH / "image-layout"
        image.mkdir()
        for name in ('setup.sh', f'setup_{NAME}.sh'):
            shutil.copyfile(HERE / name, image / name)
        (image / "drivers").symlink_to(DRIVERS, target_is_directory=True)
        workspace = SCRATCH / "setup-root"
        workspace.mkdir()
        env = {**os.environ, "ROOT": str(workspace), "ACCEPT_ISAAC_EULA": "",
               "PYTHONDONTWRITEBYTECODE": "1"}
        result = execute(["bash", str(image / "setup.sh")], env=env)
        self.assertNotEqual(result.returncode, 0, result.stderr)
        self.assertEqual(list(workspace.iterdir()), [])
        status_path = workspace / "setup-status.json"
        status_path.write_text('KEEP\n')
        repeat = execute(["bash", str(image / "setup.sh")], env=env)
        self.assertNotEqual(repeat.returncode, 0)
        self.assertEqual(status_path.read_text(), 'KEEP\n')
        dangling = SCRATCH / "dangling-status.json"
        dangling.symlink_to(SCRATCH / "must-not-be-created.json")
        result = execute([sys.executable, "-B", str(DRIVERS / "preflight.py"), "--output", str(dangling)])
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((SCRATCH / "must-not-be-created.json").exists())

    def test_train_refusal_and_argument_validation(self):
        workspace = SCRATCH / "train-root"
        workspace.mkdir()
        stubs = SCRATCH / "command-stubs"
        stubs.mkdir()
        marker = stubs / "called"
        for name in ("docker", "ppu-smi"):
            stub = stubs / name
            stub.write_text(f'#!/bin/sh\nprintf unexpected > "{marker}"\nexit 197\n')
            stub.chmod(0o755)
        env = {**os.environ, "ROOT": str(workspace), "CONTAINER": "offline-only",
               "PPU": "999123", "TERRAIN": "plane", "RUN_NAME": "offline-refusal",
               "MODEL_INPUT": "/cpfs/models/offline-only", "DATA_INPUT": "/cpfs/datasets/offline-only",
               "ASSET_LOCK": str(SCRATCH / "not-acquired.json"),
               "PYTHONDONTWRITEBYTECODE": "1", "PATH": str(stubs) + ":" + os.environ["PATH"]}
        result = execute(["bash", str(HERE / "train.sh")], env=env)
        self.assertEqual(result.returncode, 78, result.stderr)
        for flag in ("0", "1"):
            result = execute(["bash", str(HERE / "train.sh")], env={**env, "WBC_BATCH_GRAD_CHECK": flag})
            self.assertEqual(result.returncode, 78, result.stderr)
        for values in ({"WBC_BATCH_GRAD_CHECK": "yes"}, {"PPU": "-1"}, {"TERRAIN": "trimesh"}, {"RUN_NAME": "../bad"}, {"PPU": ""}):
            with self.subTest(values=values):
                result = execute(["bash", str(HERE / "train.sh")], env={**env, **values})
                self.assertNotEqual(result.returncode, 0)
                self.assertNotEqual(result.returncode, 78)
        self.assertFalse(marker.exists(), "Missing runtime receipt must not invoke Docker or PPU tools")
        self.assertEqual(list(workspace.iterdir()), [])


class HelperChecks(unittest.TestCase):
    def test_official_lock_and_content_validation(self):
        helper = load('recipe_assets_lock', DRIVERS / 'acquire_assets.py')
        lock = {'schema_version': 1, 'repositories': [
            {'repo_id': helper.MODEL, 'repo_type': 'model', 'revision': 'a' * 40,
             'files': [{'path': name, 'size': 4, 'algorithm': 'sha256', 'digest': 'b' * 64}
                       for name in helper.MODEL_FILES]},
            {'repo_id': helper.DATA, 'repo_type': 'dataset', 'revision': 'c' * 40,
             'files': [{'path': 'g1.tar.gz', 'size': 4, 'algorithm': 'sha256', 'digest': 'd' * 64}]}]}
        helper.validate_lock(lock)
        for change in ('revision', 'duplicate', 'order', 'digest', 'size', 'schema'):
            with self.subTest(change=change):
                invalid = json.loads(json.dumps(lock))
                if change == 'revision':
                    invalid['repositories'][0]['revision'] = 'main'
                elif change == 'duplicate':
                    invalid['repositories'].append(invalid['repositories'][0])
                elif change == 'order':
                    invalid['repositories'][0]['files'].reverse()
                elif change == 'digest':
                    invalid['repositories'][0]['files'][0]['digest'] = 'x' * 64
                elif change == 'schema':
                    invalid['schema_version'] = 999
                else:
                    invalid['repositories'][0]['files'][0]['size'] = True
                with self.assertRaises(RuntimeError):
                    helper.validate_lock(invalid)
        path = SCRATCH / 'blob-input'
        path.write_bytes(b'DATA')
        for algorithm, identity in (('sha256', digest(path)),
                                    ('git-sha1', hashlib.sha1(b'blob 4\0DATA').hexdigest())):
            record = {'size': 4, 'algorithm': algorithm, 'digest': identity}
            helper.verify(path, record)
            with self.assertRaises(RuntimeError):
                helper.verify(path, {**record, 'size': 3})
            with self.assertRaises(RuntimeError):
                helper.verify(path, {**record, 'digest': '0' * len(identity)})

    def test_container_mapping_and_shadow_mount_refusals(self):
        helper = load('recipe_launcher_container', DRIVERS / 'launch_train.py')
        root = SCRATCH / 'isolated-root'
        root.mkdir()
        value = {'State': {'Running': True},
                 'Mounts': [{'Type': 'bind', 'Source': str(path), 'Destination': str(path)}
                            for path in (root, Path('/cpfs/models'), Path('/cpfs/datasets'))],
                 'HostConfig': {'Privileged': False, 'DeviceCgroupRules': [], 'DeviceRequests': None,
                                'Devices': [{'PathOnHost': source, 'PathInContainer': destination}
                                            for source, destination in (
                                                ('/dev/alixpu', '/dev/alixpu'),
                                                ('/dev/alixpu_ctl', '/dev/alixpu_ctl'),
                                                ('/dev/alixpu_ppu9', '/dev/alixpu_ppu0'))]}}
        with patch.object(helper.subprocess, 'check_output', return_value=json.dumps([value])):
            self.assertEqual(helper.container_info('isolated', root, '9'), value)
        for change in ('privileged', 'rules', 'requests', 'extra-card', 'wrong-map', 'duplicate',
                       'shadow', 'devices-mount', 'model-mount', 'stopped'):
            with self.subTest(change=change):
                invalid = json.loads(json.dumps(value))
                config = invalid['HostConfig']
                if change == 'privileged':
                    config['Privileged'] = True
                elif change == 'rules':
                    config['DeviceCgroupRules'] = ['c *:* rwm']
                elif change == 'requests':
                    config['DeviceRequests'] = [{'Count': -1}]
                elif change == 'extra-card':
                    config['Devices'].append({'PathOnHost': '/dev/alixpu_ppu8', 'PathInContainer': '/dev/alixpu_ppu8'})
                elif change == 'wrong-map':
                    config['Devices'][-1]['PathInContainer'] = '/dev/alixpu_ppu9'
                elif change == 'duplicate':
                    config['Devices'].append(config['Devices'][-1])
                elif change in ('shadow', 'devices-mount'):
                    invalid['Mounts'].append({'Type': 'bind', 'Source': '/other',
                                             'Destination': str(root / 'runtime') if change == 'shadow' else '/dev'})
                elif change == 'model-mount':
                    invalid['Mounts'][1]['Source'] = '/other'
                else:
                    invalid['State']['Running'] = False
                with patch.object(helper.subprocess, 'check_output', return_value=json.dumps([invalid])):
                    with self.assertRaises(RuntimeError):
                        helper.container_info('isolated', root, '9')

    def test_motion_defaults_manifests_and_extra_input_refusal(self):
        helper = load('recipe_motion_inputs', DRIVERS / 'prepare_motion.py')
        assets = load('recipe_assets_inputs', DRIVERS / 'acquire_assets.py')
        launcher = load('recipe_launcher_inputs', DRIVERS / 'launch_train.py')
        defaults = SCRATCH / 'filter-defaults.py'
        defaults.write_text("parser.add_argument('--filter-keywords', default=['chair', 'bike'])\n")
        self.assertEqual(helper.filter_defaults(defaults), ['chair', 'bike'])
        defaults.write_text("parser.add_argument('--filter-keywords', default=external_value)\n")
        with self.assertRaises((RuntimeError, ValueError)):
            helper.filter_defaults(defaults)
        for change in ('none', 'extra-robot', 'extra-smpl', 'changed-model', 'changed-fps'):
            with self.subTest(change=change):
                base = SCRATCH / ('inputs-' + change)
                model, data = base / 'model', base / 'data'
                (model / 'sonic_release').mkdir(parents=True)
                robot, smpl = data / 'motion_lib_bones_seed/robot_filtered', data / 'smpl/smpl_filtered'
                robot.mkdir(parents=True)
                smpl.mkdir(parents=True)
                for name in ('last.pt', 'config.yaml'):
                    (model / 'sonic_release' / name).write_bytes(b'DATA')
                (robot / 'motion.pkl').write_bytes(b'robot fixture')
                (smpl / 'motion.pkl').write_bytes(b'smpl fixture')
                lock = {'schema_version': 1, 'repositories': [
                    {'repo_id': assets.MODEL, 'repo_type': 'model', 'revision': 'a' * 40,
                     'files': [{'path': name, 'size': 4, 'algorithm': 'sha256', 'digest': hashlib.sha256(b'DATA').hexdigest()}
                               for name in assets.MODEL_FILES]},
                    {'repo_id': assets.DATA, 'repo_type': 'dataset', 'revision': 'b' * 40,
                     'files': [{'path': 'g1.tar.gz', 'size': 4, 'algorithm': 'sha256', 'digest': 'c' * 64}]}]}
                lock_path = base / 'assets.lock.json'
                lock_path.write_text(json.dumps(lock))
                (model / 'assets.json').write_text(json.dumps({'lock_sha256': digest(lock_path)}))
                status = {'asset_lock_sha256': digest(lock_path), 'ready': True, 'fps_source': 120, 'fps_target': 30,
                          'filtered_sha256': helper.manifest(robot, '.pkl'),
                          'smpl_sha256': {'smpl/' + name: value for name, value in helper.manifest(data / 'smpl', None).items()}}
                if change == 'extra-robot':
                    (robot / 'unexpected.pkl').write_bytes(b'not acquired')
                elif change == 'extra-smpl':
                    (smpl / 'unexpected.pkl').write_bytes(b'not acquired')
                elif change == 'changed-model':
                    (model / 'sonic_release/last.pt').write_bytes(b'CHANGED')
                elif change == 'changed-fps':
                    status['fps_source'] = 30
                (data / 'motion-status.json').write_text(json.dumps(status))
                if change == 'none':
                    self.assertEqual(launcher.verify_inputs(model, data, lock_path), digest(lock_path))
                else:
                    with self.assertRaises(RuntimeError):
                        launcher.verify_inputs(model, data, lock_path)

    def test_safe_archive_and_split_stream(self):
        import io
        import tarfile
        helper = load('recipe_assets', DRIVERS / 'acquire_assets.py')
        def archive(name, kind=tarfile.REGTYPE):
            raw = io.BytesIO()
            with tarfile.open(fileobj=raw, mode='w') as tar:
                member = tarfile.TarInfo(name)
                member.type = kind
                member.size = 4 if kind == tarfile.REGTYPE else 0
                member.linkname = 'outside'
                tar.addfile(member, io.BytesIO(b'DATA') if member.size else None)
            return raw.getvalue()
        raw = archive('session/file.pkl')
        parts = []
        for index, content in enumerate((raw[:37], raw[37:200], raw[200:])):
            path = SCRATCH / f'part-{index}'
            path.write_bytes(content)
            parts.append(path)
        output = SCRATCH / 'safe-archive'
        with io.BufferedReader(helper.PartsStream(parts)) as stream:
            self.assertEqual(helper.safe_extract(stream, output, 'r|'), 1)
        self.assertEqual((output / 'session/file.pkl').read_bytes(), b'DATA')
        for index, (name, kind) in enumerate((('../escape', tarfile.REGTYPE), ('/absolute', tarfile.REGTYPE),
                                             ('linked', tarfile.SYMTYPE), ('hardlinked', tarfile.LNKTYPE))):
            with self.assertRaises(RuntimeError):
                helper.safe_extract(io.BytesIO(archive(name, kind)), SCRATCH / f'unsafe-{index}', 'r|')
        self.assertFalse((SCRATCH / 'escape').exists())

    def test_shutdown_order(self):
        from types import ModuleType, SimpleNamespace
        script = ast.parse((DRIVERS / 'train_agent.py').read_text())
        node = next(fn for fn in script.body if isinstance(fn, ast.FunctionDef)
                    and fn.name == '_close_training_env')
        scope = {}
        exec(compile(ast.Module(body=[node], type_ignores=[]), 'cleanup', 'exec'), scope)
        calls = []
        view = object()
        asset = SimpleNamespace(data=SimpleNamespace(_physics_sim_view=view), _physics_sim_view=view)
        stage = object()
        scene = SimpleNamespace(cfg=SimpleNamespace(replicate_physics=True, num_envs=128),
                                stage=stage, articulations={'robot': asset})
        cache = SimpleNamespace()
        def find_id(actual_stage):
            self.assertIs(actual_stage, stage)
            return SimpleNamespace(IsValid=lambda: True, ToLongInt=lambda: 42)
        cache.Insert = find_id
        usd = SimpleNamespace(StageCache=SimpleNamespace(Get=lambda: cache))
        replicator = SimpleNamespace(unregister_replicator=lambda key: calls.append(('release', key)))
        def close():
            self.assertIsNone(asset.data._physics_sim_view)
            self.assertIsNone(asset._physics_sim_view)
            calls.append('close')
        cmd = SimpleNamespace(set_debug_vis=lambda flag: calls.append(('debug', flag)))
        env = SimpleNamespace(scene=scene, command_manager=cmd, close=close,
                              sim=SimpleNamespace(stop=lambda: calls.append('stop')))
        app = SimpleNamespace(update=lambda: calls.append('update'))
        fake = {'omni': ModuleType('omni'), 'omni.physx': ModuleType('omni.physx'),
                'pxr': ModuleType('pxr')}
        fake['omni.physx'].get_physx_replicator_interface = lambda: replicator
        fake['pxr'].UsdUtils = usd
        with patch.dict(sys.modules, fake):
            scope['_close_training_env'](env, app)
            self.assertEqual(calls, [('debug', False), ('release', 42), 'close', 'stop', 'update'])
            calls.clear()
            scene.cfg.num_envs = 1
            scope['_close_training_env'](env, app)
            self.assertEqual(calls, [('debug', False), 'close', 'stop', 'update'])

    def test_urdf_command_manifest(self):
        helper = load('assembly_urdf', DRIVERS / 'assemble_runtime.py')
        path = SCRATCH / 'urdf-manifest.toml'
        fixture = """[package]
version = "2.3.10"
[dependencies]
"omni.kit.tool.asset_importer" = {}
[[python.module]]
name = "isaacsim.asset.importer.urdf"
[[native.plugin]]
path = "bin/*.plugin"
recursive = false
"""
        path.write_text(fixture)
        result = helper.headless_manifest(path)
        data = helper.toml.loads(path.read_text())
        self.assertEqual(result['after_sha256'], digest(path))
        self.assertEqual(data['package']['version'], '2.3.10')
        self.assertIn('omni.kit.commands', data['dependencies'])
        self.assertIn('omni.kit.viewport.utility', data['dependencies'])
        self.assertNotIn('omni.kit.tool.asset_importer', data['dependencies'])
        self.assertNotIn('omni.kit.asset_converter', data['dependencies'])
        self.assertEqual(data['native'], helper.toml.loads(fixture)['native'])
        path.write_text(fixture.replace('2.3.10', '2.3.11'))
        with self.assertRaises(RuntimeError):
            helper.headless_manifest(path)

    def test_converter_library_selection(self):
        helper = load('setup_converter', DRIVERS / 'setup_runtime.py')
        site = SCRATCH / 'converter-site'
        with self.assertRaises(RuntimeError):
            helper.converter_library_dir(site)
        for version in ('2.8.3', 'duplicate'):
            lib = (site / 'isaacsim/extscache' / ('omni.kit.asset_converter-' + version)
                   / 'asset_converter_native_bindings/libs/libomniverse_asset_converter.so')
            lib.parent.mkdir(parents=True)
            lib.write_text('fixture')
            if version == '2.8.3':
                self.assertEqual(helper.converter_library_dir(site), lib.parent)
        with self.assertRaises(RuntimeError):
            helper.converter_library_dir(site)

    def test_headless_schema_and_bootstrap_staging(self):
        helper = load('recipe_assembly', DRIVERS / 'assemble_runtime.py')
        source = SCRATCH / 'schema-source'
        source.mkdir()
        (source / 'pxr').mkdir()
        (source / 'pxr/cp311.so').write_text('not delivered')
        (source / 'config').mkdir()
        (source / 'config/extension.toml').write_text('fixture')
        destination = SCRATCH / 'schema-destination'
        helper.copy_extension(source, destination, omit_pxr=True)
        self.assertFalse((destination / 'pxr').exists())
        initializer = SCRATCH / 'urdf-init.py'
        initializer.write_text('from .scripts.extension import *\nfrom .scripts.commands import *\n')
        result = helper.headless_urdf(initializer)
        self.assertNotEqual(result['before_sha256'], result['after_sha256'])
        self.assertNotIn('scripts.extension', initializer.read_text())
        with self.assertRaises(RuntimeError):
            helper.headless_urdf(initializer)
        omni = SCRATCH / 'omni-bootstrap'
        sdk = omni / '_build/target-deps/kit_sdk_release'
        (sdk / 'python').mkdir(parents=True)
        (sdk / 'kit').write_text('fixture')
        (sdk / 'python.sh').write_text('fixture')
        (omni / 'prebuild.toml').write_text('link = [["_build/target-deps/kit_sdk_$config/", "_build/$platform/$config/kit"], ["_build/target-deps/kit_sdk_$config/python", "_build/$platform/$config/python"]]\n[linux-x86_64]\ncopy = [["_build/target-deps/kit_sdk_$config/python.sh", "_build/$platform/$config/"]]\n')
        helper.stage_bootstrap(omni)
        self.assertTrue((omni / '_build/linux-x86_64/release/kit/kit').is_file())
        self.assertTrue((omni / '_build/linux-x86_64/release/python.sh').is_file())

    def test_selected_prebuild_rules(self):
        helper = load('generated_staging', DRIVERS / 'assemble_runtime.py')
        omni = SCRATCH / 'generated-staging'
        generated = omni / '_build/generated/prebuild.toml'
        generated.parent.mkdir(parents=True)
        (omni / 'apps').mkdir()
        (omni / 'apps/postcacheforbuild.kit').write_text('fixture')
        generated.write_text('''[[root]]
copy = [["extensions/tests/pythonapps/runscripts/*$shell_ext", "_build/$platform/$config"]]
link = [["apps", "_build/$platform/$config/apps"]]
''')
        self.assertEqual(helper.stage_generated(omni), ['apps'])
        self.assertEqual((omni / '_build/linux-x86_64/release/apps/postcacheforbuild.kit').read_text(), 'fixture')
        generated.write_text('[[root]]\ncopy = [["missing/*", "_build/$platform/$config/apps"]]\n')
        with self.assertRaisesRegex(RuntimeError, 'Unhandled selected staging glob'):
            helper.stage_generated(omni)

    def test_cached_kit_interfaces(self):
        helper = load('kit_interfaces', DRIVERS / 'build_omni.py')
        root = SCRATCH / 'kit-headers'
        for relative, symbol, minor in (
                ('carb/assert/IAssert.h', 'carb_assert_IAssert', 1),
                ('carb/eventdispatcher/IEventDispatcher.h', 'carb_eventdispatcher_IEventDispatcher', 4),
                ('carb/eventdispatcher/IMessageQueue.h', 'carb_eventdispatcher_IMessageQueueFactory', 1),
                ('carb/events/IEventsAdapter.h', 'carb_events_IEventsAdapter', 1),
                ('carb/logging/ILogging.h', 'carb_logging_ILogging', 5),
                ('carb/tokens/ITokens.h', 'carb_tokens_ITokens', 1),
                ('omni/kit/IApp.h', 'omni_kit_IApp', 5)):
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f'#define {symbol} CARB_HEXVERSION(1, {minor})\n')
        expected = {}
        for relative, name, old, new in (
                ('bundle/IBundle1.h', 'IBundle', '1, 7', '1, 6'),
                ('iComputeGraph.h', 'IGraphContext', '3, 9', '3, 8'),
                ('unstable/ICompoundNodeType.h', 'unstable::ICompoundNodeType', '0, 2', '0, 1')):
            path = root / 'omni/graph/core' / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            line = f'    CARB_PLUGIN_INTERFACE("omni::graph::core::{name}", {old});'
            comments = f'// {line}\n/*\n{line}\n*/\n'
            path.write_text(comments + line + '\n')
            expected[path] = comments + line.replace(old, new) + '\n'
        for changes in (1, 0):
            report = helper.patch_interfaces(root)
            for path, content in expected.items():
                self.assertEqual(path.read_text(), content)
                self.assertEqual(report[str(path.relative_to(root))], {'changes': changes, 'sha256': digest(path)})

    def test_reject_ambiguous_kit_interface(self):
        helper = load('kit_literal', DRIVERS / 'build_omni.py')
        path = SCRATCH / 'IBundle1.h'
        name = 'omni::graph::core::IBundle'
        old = f'CARB_PLUGIN_INTERFACE("{name}", 1, 7);\n'
        new = old.replace('1, 7', '1, 6')
        unknown = old.replace('1, 7', '1, 8')
        for text in ('', '// ' + new, '/*\n' + old + '*/', old.replace(name, name + 'Other'),
                     old + old, new + new, old + new, unknown, unknown + new, new + old.replace('1, 7', 'VERSION')):
            with self.subTest(text=text):
                path.write_text(text)
                with self.assertRaises(RuntimeError):
                    helper.patch_literal_interface(path, name, '1, 7', '1, 6')
                self.assertEqual(path.read_text(), text)

    def test_native_usd_core_and_plane(self):
        helper = load('usd_core_link', DRIVERS / 'build_omni.py')
        root = SCRATCH / 'staged-omni-usd'
        core = root / 'host' / 'libomni.usd.so'
        core.parent.mkdir(parents=True)
        core.write_text('host')
        usd = root / 'usd/release'
        (usd / 'lib').mkdir(parents=True)
        helper.stage_host_usd_core(usd, core)
        self.assertEqual((usd / 'lib/libomni.usd.so').resolve(), core.resolve())
        with self.assertRaisesRegex(RuntimeError, 'Missing native UsdGeomPlane header'):
            helper.build_schema_tools(root, usd / 'include', root, root / 'tool.so', root, root)

    def test_staged_usd_version(self):
        helper = load('usd_version', DRIVERS / 'build_omni.py')
        usd = SCRATCH / 'kit-usd-version'
        header = usd / 'include/pxr/pxr.h'
        header.parent.mkdir(parents=True)
        text = ('#define PXR_MAJOR_VERSION 0\n#define PXR_MINOR_VERSION 22\n'
                '#define PXR_PATCH_VERSION 11\n#define PXR_VERSION 2211\n')
        header.write_text(text.replace('2211', '2405'))
        with self.assertRaisesRegex(RuntimeError, 'Unexpected USD component versions'):
            helper.stage_usd_version(usd)
        header.write_text(text)
        helper.stage_usd_version(usd)
        self.assertEqual(json.loads((usd / 'BUILD_INFO/build_info.json').read_text()), {'usd_ver': '0.22.11'})

    def test_staged_tbb_type(self):
        helper = load('staged_tbb', DRIVERS / 'build_omni.py')
        source = SCRATCH / 'tbb-source'
        source.mkdir()
        line = '        task* next_offloaded;'
        (source / 'task.h').write_text(line)
        target = SCRATCH / 'tbb-staged'
        helper.stage_tbb(source, target)
        self.assertEqual((target / 'task.h').read_text(), '        tbb::task* next_offloaded;')
        self.assertEqual((source / 'task.h').read_text(), line)
        (source / 'task.h').write_text(line * 2)
        with self.assertRaisesRegex(RuntimeError, 'Unexpected source pattern'):
            helper.stage_tbb(source, SCRATCH / 'tbb-ambiguous')

    def test_usd_header_target(self):
        helper = load('usd_headers', DRIVERS / 'build_omni.py')
        commands = []
        helper.run = lambda *cmd: commands.append(cmd)
        build = SCRATCH / 'usd-headers'
        for name in ('pxr/pxr.h', 'pxr/usd/usdPhysics/scene.h', 'pxr/usd/usdPhysics/rigidBodyAPI.h'):
            header = build / 'include' / name
            header.parent.mkdir(parents=True, exist_ok=True)
            header.write_text('fixture')
        helper.build_usd_headers(build)
        self.assertEqual(commands[0][:5], ('cmake', '--build', build, '--target', 'usdPhysics_headerfiles'))
        header.write_bytes(b'')
        with self.assertRaisesRegex(RuntimeError, 'Missing USD header'):
            helper.build_usd_headers(build)

    def test_usd_component_pins(self):
        helper = load('usd_components', DRIVERS / 'build_omni.py')
        python = SCRATCH / 'python310'
        host = SCRATCH / 'host-usd'
        usd = SCRATCH / 'build-usd'
        for path in (python / 'include/python3.10/Python.h', python / 'lib/libpython3.10.so',
                     host / 'libboost_python310.so', usd / 'lib/libtbb.so',
                     usd / 'include/boost/version.hpp', usd / 'include/tbb/tbb_stddef.h'):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('fixture')
        args = helper.usd_cmake_inputs(python, host, usd)
        self.assertIn(f'-DBoost_PYTHON310_LIBRARY_RELEASE={host}/libboost_python310.so', args)
        self.assertIn(f'-DTBB_tbb_LIBRARY_RELEASE={usd}/lib/libtbb.so', args)
        self.assertIn(f'-DPYTHON_INCLUDE_DIR={python}/include/python3.10', args)
        self.assertIn(f'-DPYTHON_LIBRARY={python}/lib/libpython3.10.so', args)
        (python / 'lib/libpython3.10.so').unlink()
        with self.assertRaisesRegex(RuntimeError, 'libpython3.10.so'):
            helper.usd_cmake_inputs(python, host, usd)

    def test_fetch_manifest_and_incomplete_tree_refusal_with_mocks(self):
        cases = ("complete", "wrong-pin", "submodule", "missing", "lfs-pointer", "escaped-link")
        for case in cases:
            with self.subTest(case=case):
                fetch = load("recipe_fetch_" + case, DRIVERS / "fetch_sources.py")
                image = SCRATCH / ("fetch-" + case)
                image.mkdir()
                drivers = image / "drivers"
                drivers.mkdir()
                fetch.HERE = drivers
                commit = "a" * 40
                fetch.LOCK = {"sources": {"example": {"url": "https://example.invalid/upstream.git", "commit": commit}}}

                def mocked_run(*args, **kwargs):
                    if args[1] == "init":
                        dest = Path(args[-1])
                        dest.mkdir()
                        if case == "escaped-link":
                            (dest / "file.txt").symlink_to(SCRATCH / "external-not-acquired")
                        elif case != "missing":
                            text = "version https://git-lfs.github.com/spec/v1\n" if case == "lfs-pointer" else "complete source\n"
                            (dest / "file.txt").write_text(text)
                    if "rev-parse" in args:
                        return "b" * 40 if case == "wrong-pin" else commit
                    if "ls-files" in args:
                        mode = "160000" if case == "submodule" else "100644"
                        return f"{mode} {'c' * 40} 0\tfile.txt\0"
                    return ""

                with patch.object(fetch, "run", side_effect=mocked_run):
                    if case == "complete":
                        fetch.main()
                        manifest = json.loads((image / "sources/example.tree-sha256.json").read_text())
                        self.assertEqual(manifest["file.txt"], hashlib.sha256(b"complete source\n").hexdigest())
                    else:
                        with self.assertRaises(RuntimeError):
                            fetch.main()
                        self.assertFalse((image / "sources/example.tree-sha256.json").exists())

    def test_fetch_overrides_lfs_filters_with_nested_attributes(self):
        fetch = load('recipe_fetch_lfs_filters', DRIVERS / 'fetch_sources.py')
        image = SCRATCH / 'fetch-lfs-filters'
        image.mkdir()
        drivers = image / 'drivers'
        drivers.mkdir()
        fetch.HERE = drivers
        commit = 'a' * 40
        fetch.LOCK = {'sources': {'example': {'url': 'https://example.invalid/upstream.git',
                                             'commit': commit}}}
        calls = []

        def mocked_run(*args, **kwargs):
            calls.append(args)
            if args[1] == 'init':
                dest = Path(args[-1])
                (dest / 'assets').mkdir(parents=True)
                (dest / 'assets/.gitattributes').write_text('*.ckpt filter=lfs\n')
                (dest / '.lfsconfig').write_text('[lfs]\n fetchexclude = assets/**\n')
                (dest / 'assets/model.ckpt').write_text('version https://git-lfs.github.com/spec/v1\n')
            if 'rev-parse' in args:
                return commit
            if 'lfs' in args and 'checkout' in args:
                (image / 'sources/example/assets/model.ckpt').write_bytes(b'complete LFS object')
            if 'ls-files' in args:
                return ''.join(f'100644 {"c" * 40} 0\t{name}\0' for name in
                               ('.lfsconfig', 'assets/.gitattributes', 'assets/model.ckpt'))
            return ''

        with patch.object(fetch, 'run', side_effect=mocked_run):
            fetch.main()
        fetch_call = next(args for args in calls if 'lfs' in args and 'fetch' in args)
        self.assertIn('--include=*', fetch_call)
        self.assertIn('--exclude=', fetch_call)
        fsck_call = next(args for args in calls if 'lfs' in args and 'fsck' in args)
        self.assertIn('lfs.fetchinclude=', fsck_call)
        self.assertIn('lfs.fetchexclude=', fsck_call)
        manifest = json.loads((image / 'sources/example.tree-sha256.json').read_text())
        self.assertEqual(manifest['assets/model.ckpt'], hashlib.sha256(b'complete LFS object').hexdigest())

    def test_device_idle_and_uuid_correspondence(self):
        guard = load("recipe_guard_idle", DRIVERS / "device_guard.py")
        uuid = "GPU-12345678-abcd-1234-abcd-123456789abc"
        with patch.object(guard.subprocess, "check_output", side_effect=[f"9,{uuid},25,0", ""]):
            self.assertEqual(guard.check(9, uuid), uuid)

    def test_device_rejects_busy_invalid_and_unknown_queries(self):
        guard = load("recipe_guard_reject", DRIVERS / "device_guard.py")
        uuid = "GPU-12345678-abcd-1234-abcd-123456789abc"
        cases = [("25", "0", "42"), ("100", "0", ""), ("25", "1", ""),
                 ("-1", "0", ""), ("NaN", "0", ""), ("-inf", "0", ""),
                 ("N/A", "0", ""), ("25", "NaN", "")]
        for memory, util, apps in cases:
            with self.subTest(memory=memory, util=util, apps=apps):
                with patch.object(guard.subprocess, "check_output", side_effect=[f"9,{uuid},{memory},{util}", apps]):
                    with self.assertRaises(RuntimeError):
                        guard.check(9)
        for response in ("", "9,N/A,25,0", "8," + uuid + ",25,0", "9,bad,25,0", "9,x,25"):
            with self.subTest(response=response):
                with patch.object(guard.subprocess, "check_output", return_value=response):
                    with self.assertRaises(RuntimeError):
                        guard.check(9)
        with patch.object(guard.subprocess, "check_output", return_value=f"9,{uuid},25,0"):
            with self.assertRaises(RuntimeError):
                guard.check(9, "GPU-ffffffff-ffff-ffff-ffff-ffffffffffff")
        for index in (-1, "", "01", "foo"):
            with self.assertRaises(RuntimeError):
                guard.check(index)
        with patch.object(guard.subprocess, "check_output", side_effect=subprocess.TimeoutExpired("mock", 20)):
            with self.assertRaises(subprocess.TimeoutExpired):
                guard.check(9)

    def test_retarget_preserves_length_and_is_idempotent(self):
        helper = load("recipe_retarget", DRIVERS / "retarget_cuda13.py")
        original = fixture_elf(b"libcudart.so.12")
        changed, counts = helper.retarget(original)
        self.assertEqual(len(original), len(changed))
        self.assertEqual(counts, {"libcudart.so.12": 1})
        self.assertIn(b"libcudart.so.13", changed)
        self.assertEqual(helper.retarget(changed), (changed, {}))
        with self.assertRaises(RuntimeError):
            helper.retarget(b"not ELF")

    def test_native_runtime_packages(self):
        # TorchVision image codecs, Open3D GPU bindings and Kit MaterialX plugins.
        instructions = re.sub(r'\\\r?\n', ' ', DOCKERFILE.read_text())
        installs = re.findall(r'^RUN[ \t]+[^#\n]*?\bapt-get[ \t]+install[ \t]+([^#\n;&|]*)',
                              instructions, re.M)
        packages = set(' '.join(installs).split())
        missing = {'libjpeg-turbo8', 'libpng-dev', 'libunwind-14', 'libxt6'} - packages
        self.assertFalse(missing, f'Missing native runtime dependencies: {sorted(missing)}')

    def test_torchvision_image_library(self):
        retarget = load("image_retarget", DRIVERS / "retarget_cuda13.py")
        verneed = load("image_verneed", DRIVERS / "patch_verneed.py")
        data, changes = retarget.retarget(fixture_elf(b"libnvjpeg.so.12"))
        self.assertEqual(changes, {"libnvjpeg.so.12": 1})
        self.assertIn(b"libnvjpeg.so.13", data)
        path = SCRATCH / "image-version-fixture.so"
        path.write_bytes(data)
        result = verneed.patch(path)
        self.assertEqual(result["hash_updates"]["libnvjpeg.so.13"][1], verneed.elf_hash(b"libnvjpeg.so.13"))
        self.assertIsNone(verneed.patch(path))

    def test_verneed_patch_and_malformed_refusal(self):
        helper = load("recipe_verneed", DRIVERS / "patch_verneed.py")
        path = SCRATCH / "version-fixture.so"
        path.write_bytes(fixture_elf())
        before = digest(path)
        result = helper.patch(path)
        self.assertEqual(result["sha256_before"], before)
        self.assertEqual(result["sha256_after"], digest(path))
        self.assertEqual(result["hash_updates"]["libcudart.so.13"][1], helper.elf_hash(b"libcudart.so.13"))
        self.assertIsNone(helper.patch(path))
        malformed = SCRATCH / "malformed-fixture.so"
        bad = bytearray(fixture_elf())
        struct.pack_into("<I", bad, len(bad) - 8, 999999)
        malformed.write_bytes(bad)
        with self.assertRaises((RuntimeError, ValueError)):
            helper.patch(malformed)
        self.assertEqual(malformed.read_bytes(), bad)
        link = SCRATCH / "linked-fixture.so"
        link.symlink_to(path)
        with self.assertRaises(RuntimeError):
            helper.patch(link)

    def test_elf_cli_requires_paths_and_refuses_existing_audit(self):
        libraries = SCRATCH / "test-libraries"
        libraries.mkdir()
        library = libraries / "fixture.so"
        library.write_bytes(fixture_elf(b"libcudart.so.12"))
        report = SCRATCH / "existing-audit.json"
        report.write_text("KEEP\n")
        original = library.read_bytes()
        for name in ("retarget_cuda13.py", "patch_verneed.py"):
            result = execute([sys.executable, "-B", str(DRIVERS / name), str(libraries), "--output", str(report)])
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(library.read_bytes(), original)
            self.assertEqual(report.read_text(), "KEEP\n")
            result = execute([sys.executable, "-B", str(DRIVERS / name)])
            self.assertEqual(result.returncode, 2)
        output = SCRATCH / "new-retarget-audit.json"
        result = execute([sys.executable, "-B", str(DRIVERS / "retarget_cuda13.py"), str(libraries), "--output", str(output)])
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(output.read_text())["files"]["fixture.so"]["sha256_after"], digest(library))


class PatchChecks(unittest.TestCase):
    def verify_patch(self, name, suffix):
        if name not in PATCH_SOURCES:
            self.skipTest(f"No explicit pinned Git object source for {name}")
        source = PATCH_SOURCES[name]
        commit = LOCK["sources"][name]["commit"]
        subprocess.run(["git", "-C", str(source), "cat-file", "-e", commit + "^{commit}"], check=True)
        patch_path = PATCHES / f"{NAME}.{suffix}.patch"
        rels = re.findall(r"^diff --git a/(.+) b/\1$", patch_path.read_text(), re.M)
        self.assertTrue(rels)
        tree = SCRATCH / ("patch-" + name)
        tree.mkdir()
        originals = {}
        for rel in rels:
            target = tree / rel
            self.assertTrue(target.resolve().is_relative_to(tree))
            result = subprocess.run(["git", "-C", str(source), "show", f"{commit}:{rel}"], capture_output=True)
            if result.returncode == 0:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(result.stdout)
                originals[rel] = result.stdout
            else:
                exists = subprocess.run(["git", "-C", str(source), "ls-tree", commit, "--", rel], capture_output=True, check=True)
                self.assertEqual(exists.stdout, b"", "Cannot silently treat unreadable Git objects as new files")
                originals[rel] = None
        subprocess.run(["git", "init", "-q", str(tree)], check=True)
        for arguments in (("--check",), (), ("--reverse", "--check"), ("--reverse",)):
            result = execute(["git", "-C", str(tree), "apply", *arguments, str(patch_path)])
            self.assertEqual(result.returncode, 0, result.stderr)
            if name == "PhysX" and not arguments:
                # Exercise both link lists on the real patched file without affecting patch reversal.
                helper = load('physx_premake', DRIVERS / 'build_omni.py')
                lua = SCRATCH / 'premake5-public.lua'
                shutil.copyfile(tree / 'omni/premake5-public.lua', lua)
                helper.patch_premake(lua)
                patched = lua.read_text()
                self.assertIn('BOOST_LIB = "boost_python310"', patched)
                for lib in ('pxOsd', 'hdx', 'hd', 'usdImaging'):
                    self.assertNotIn(f'"{lib}"', patched)
        for rel, original in originals.items():
            target = tree / rel
            if original is None:
                self.assertFalse(target.exists())
            else:
                self.assertEqual(target.read_bytes(), original)
        record = {"source": name, "commit": commit, "patch_sha256": digest(patch_path),
                  "files": len(rels), "apply_reverse_restored_exact_bytes": True,
                  "scope": "Pinned touched-file Git objects only; not full tree fetch or runtime acceptance"}
        (SCRATCH / ("patch-" + name + "-result.json")).write_text(json.dumps(record, indent=2) + "\n")

    def test_physx_patch(self):
        self.verify_patch("PhysX", "physx1073")

    def test_warp_patch(self):
        self.verify_patch("warp", "warp150")

    def test_wbc_patch(self):
        self.verify_patch("gr00t_wbc", "wbc")


def main():
    global SCRATCH, PATCH_SOURCES
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch-parent", type=Path, default=Path.cwd(),
                        help="Writable directory for a new persistent offline-check workspace")
    parser.add_argument("--patch-source", action="append", default=[], metavar="NAME=GIT_PATH",
                        help="Optional exact-pin Git object source; never modifies that checkout")
    args = parser.parse_args()
    if not args.scratch_parent.is_dir():
        parser.error("scratch-parent must already exist")
    for item in args.patch_source:
        name, sep, path = item.partition("=")
        if not sep or name not in ("PhysX", "warp", "gr00t_wbc") or name in PATCH_SOURCES:
            parser.error("Use unique PhysX/warp/gr00t_wbc=GIT_PATH mappings")
        PATCH_SOURCES[name] = Path(path)
    SCRATCH = Path(tempfile.mkdtemp(prefix="gear-sonic-offline-", dir=args.scratch_parent)).resolve()
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(cls)
                               for cls in (DeliveryChecks, HelperChecks, PatchChecks))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    status = {"schema_version": 1, "recipe": NAME, "scope": "Integrated candidate offline delivery checks",
              "tests_run": result.testsRun, "failures": len(result.failures), "errors": len(result.errors),
              "skipped": len(result.skipped), "offline_checks_passed": result.wasSuccessful(),
              "full_patch_set_verified": result.wasSuccessful() and set(PATCH_SOURCES) == {"PhysX", "warp", "gr00t_wbc"},
              "fresh_docker_build_verified": False, "integrated_setup_verified": False,
              "training_verified": False, "normal_shutdown_verified": False}
    (SCRATCH / "offline-check-results.json").write_text(json.dumps(status, indent=2) + "\n")
    print(json.dumps(status, indent=2))
    print("Persistent offline evidence directory:", SCRATCH)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(main())
