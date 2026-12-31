"""Exercise the planner without a registry, Docker daemon or accelerators."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
PLANNER = ROOT / "tools/ci/recipes.rb"
BENCH = "benchmark/mcore/qwen3.5"
SFT = "best_practice/sft/qwen3.5"
FASTWAM = "best_practice/embodied/fastwam"


def invoke(code, *args, cwd=ROOT, error=None):
    proc = subprocess.run(
        ["ruby", "-r", str(PLANNER), "-e", code, "--", *args],
        cwd=cwd, text=True, capture_output=True, timeout=15,
    )
    if error:
        if not proc.returncode or error not in proc.stderr:
            raise AssertionError((proc.returncode, proc.stdout, proc.stderr))
        return
    if proc.returncode:
        raise AssertionError(proc.stderr)
    return json.loads(proc.stdout)


def plan(paths, case=None, args=None, **options):
    return invoke("puts JSON.generate(Recipes.plan(*JSON.parse(ARGV.first)))",
                  json.dumps([paths, case, args or {}]), **options)


class RecipePlannerTests(unittest.TestCase):
    def test_discovery(self):
        images, _ = plan(None)
        expected = {p.parent.relative_to(ROOT).as_posix()
                    for root in ("benchmark", "best_practice")
                    for p in (ROOT / root).rglob("Dockerfile")}
        self.assertEqual({row["id"] for row in images}, expected)
        self.assertEqual(len({row["name"] for row in images}), len(images))
        self.assertIn("BASE_IMAGE=", plan([], FASTWAM)[0][0]["args"])

    def test_utf8_case_files_in_c_locale(self):
        with tempfile.TemporaryDirectory() as tmp:
            case = Path(tmp) / BENCH
            case.mkdir(parents=True)
            (case / "README.md").touch()
            (case / "Dockerfile").write_text("# 构建镜像\nFROM scratch\n", encoding="utf-8")
            (case / "build.yaml").write_text("# 镜像标签\nname: demo\n", encoding="utf-8")
            result = subprocess.run(
                ["ruby", str(PLANNER), "all"], cwd=tmp, env={"PATH": os.environ["PATH"], "LC_ALL": "C"},
                text=True, capture_output=True, timeout=15,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(BENCH, result.stdout)

    def test_existing_image_prefixes_survive_directory_changes(self):
        names = {row["id"]: row["name"] for row in plan(None)[0]}
        for case, prefix in {
            BENCH: "qwen35",
            SFT: "qwen3.5-sft_bridge",
            FASTWAM: "fastwam-training",
            "benchmark/cosmos_framework/cosmos3": "cosmos3",
            "benchmark/videox_fun/wan2.2": "wan2.2",
            "best_practice/sft/qwen3_omni": "qwen3omni",
            "best_practice/rl/qwen3.5_golongrl_slime": "qwen3.5-rl_golongrl_slime",
            "best_practice/rl/qwen3.5_golongrl_verl": "qwen3.5-rl_golongrl_verl",
        }.items():
            with self.subTest(case=case):
                self.assertEqual(names[case], prefix)

    def test_package_mirror_defaults_and_overrides(self):
        for row in plan(None)[0]:
            case = row["id"]
            with self.subTest(case=case):
                dockerfile = (ROOT / case / "Dockerfile").read_text()
                stage = dockerfile.partition("FROM ")[2]
                self.assertNotIn("mirrors.aliyun.com", stage)
                self.assertNotIn("mirrors.cloud.tencent.com", stage)
                overrides = {}
                if "pip install" in stage or "PIP_INDEX_URL" in stage:
                    self.assertIn("ARG PYPI_INDEX_URL=https://pypi.org/simple/", stage)
                    self.assertIn("PIP_INDEX_URL=${PYPI_INDEX_URL}", stage)
                    overrides["PYPI_INDEX_URL"] = "https://mirror.example.org/simple/"
                if "apt-get update" in stage:
                    self.assertIn("ARG APT_MIRROR=https://archive.ubuntu.com/ubuntu/", stage)
                    self.assertIn('ENVIRON["APT_MIRROR"]', stage)
                    overrides["APT_MIRROR"] = "https://mirror.example.org/ubuntu/"
                if "uv pip install" in stage:
                    self.assertIn('--default-index "$PIP_INDEX_URL"', stage)
                if case in (BENCH, SFT):
                    self.assertIn('-i "${PPU_INDEX_URL}"', stage)
                    overrides["PPU_INDEX_URL"] = "https://mirror.example.org/ppu/"
                if case == FASTWAM:
                    self.assertIn('os.environ["PYTORCH_CPU_INDEX_URL"]', stage)
                    overrides["PYTORCH_CPU_INDEX_URL"] = "https://mirror.example.org/cpu/"
                # Automatic CD leaves the Dockerfile defaults intact. A manual
                # override must also preserve unrelated settings like BASE_IMAGE.
                defaults = row["args"].splitlines()
                self.assertFalse(set(overrides) & {arg.split("=")[0] for arg in defaults})
                candidate = plan([], case, overrides)[0][0]
                self.assertCountEqual(candidate["args"].splitlines(),
                                      defaults + [f"{k}={v}" for k, v in overrides.items()])

    def test_mcore_build_parallelism(self):
        path = f"{BENCH}/Dockerfile"
        dockerfile = (ROOT / path).read_text()
        # Docker exports stage ARGs to RUN. A hard-coded assignment in the
        # nested build shell would silently override the caller's choice.
        stage = dockerfile.partition("\nFROM ")[2]
        self.assertIn("ARG MAX_JOBS=4\n", stage)
        self.assertLess(stage.index("ARG MAX_JOBS="), stage.index("cd /tmp/TransformerEngine"))
        self.assertNotIn("MAX_JOBS=", stage.partition("ARG MAX_JOBS=4\n")[2])
        automatic = plan([path])[0][0]
        self.assertNotIn("MAX_JOBS=", automatic["args"])
        manual = plan([], BENCH, {"MAX_JOBS": "8"})[0][0]
        self.assertIn("MAX_JOBS=8", manual["args"].splitlines())

    def test_docs_and_mounted_scripts(self):
        self.assertEqual(plan(["README.md", "docs/qwen3.5/README.md", f"{BENCH}/README.md"]), [[], []])
        self.assertEqual(plan([f"{SFT}/tune_2b.sh"]), [[], [SFT]])
        rl = "best_practice/rl/qwen3.5_golongrl_verl"
        self.assertEqual(plan([f"{rl}/run.sh"]), [[], [rl]])
        self.assertEqual(plan(["best_practice/sft/deleted/Dockerfile"]), [[], []])

    def test_same_model_in_different_workloads(self):
        for case in (BENCH, SFT):
            with self.subTest(case=case):
                images, reports = plan([f"{case}/Dockerfile"])
                self.assertEqual([r["id"] for r in images], [case])
                self.assertEqual(reports, [case])
                self.assertEqual(plan([], case), [images, []])
        plan([], "qwen3.5", error="Unknown case")
        plan([], "sft/qwen3.5", error="Unknown case")

    def test_changed_cases(self):
        images, reports = plan([
            f"{SFT}/patches/old.patch", f"{SFT}/Dockerfile",
            f"{BENCH}/.dockerignore", f"{FASTWAM}/build.yaml",
        ])
        self.assertEqual([r["id"] for r in images], [BENCH, FASTWAM, SFT])
        self.assertEqual(reports, [BENCH, FASTWAM, SFT])

    def test_manual(self):
        images, reports = plan([], BENCH, {"GIT_SSL_VERIFY": "true"})
        self.assertEqual(images, [{"id": BENCH, "name": "qwen35", "args": "GIT_SSL_VERIFY=true"}])
        self.assertFalse(reports)
        plan([], "../other", error="Unknown case")
        plan([], BENCH, {"BASE_IMAGE": "bad"}, error="undeclared")
        plan([], BENCH, {"GIT_PROXY": "a\nOTHER=x"}, error="Invalid")

    def test_stable_tags_are_unique_across_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "benchmark/model"
            for name in ("example", "example-latest"):
                case = model / name
                case.mkdir(parents=True)
                (case / "README.md").touch()
                (case / "Dockerfile").write_text("FROM scratch\n")
            plan([], cwd=tmp, error="benchmark-model-example-latest")
            # Check the opposite discovery order and explicit overrides too.
            (model / "example/build.yaml").write_text("name: custom-latest\n")
            config = model / "example-latest/build.yaml"
            config.write_text("name: custom\n")
            plan([], "benchmark/model/example", cwd=tmp, error="custom-latest")
            config.write_text("name: other\n")
            self.assertEqual(len(plan(None, cwd=tmp)[0]), 2)

    def test_report_per_case(self):
        check = "Recipes.check_report(ARGV.first, ARGV.drop(1)); puts 'true'"
        report = (f"### Case: {SFT}\r\n- Hardware: 1x8\r\n- Image: build-id\r\n"
                  "- Source: abc1234\r\n- Command: bash tune_2b.sh\r\n- Results: 6 steps")
        self.assertTrue(invoke(check, report, SFT))
        invoke(check, report, SFT, BENCH, error=BENCH)
        invoke(check, f"<!--{report}-->", SFT, error=SFT)
        invoke(check, report.replace("6 steps", "<steps>"), SFT, error="Missing Results")

    def test_watch_paths_are_repository_relative(self):
        with tempfile.TemporaryDirectory() as tmp:
            case = Path(tmp) / "benchmark/model/example"
            case.mkdir(parents=True)
            (case / "README.md").touch()
            (case / "Dockerfile").write_text("FROM scratch\n")
            for pattern in ("shared/base/", "./shared/base", "shared/./base", "."):
                with self.subTest(pattern=pattern):
                    (case / "build.yaml").write_text(f"watch: ['{pattern}']\n")
                    images, reports = plan(["shared/base/version"], cwd=tmp)
                    self.assertEqual([row["id"] for row in images], ["benchmark/model/example"])
                    self.assertEqual(reports, ["benchmark/model/example"])
                    if pattern != ".":
                        self.assertEqual(plan(["shared/base2/version"], cwd=tmp), [[], []])

    def test_copy_directory_glob_includes_descendants(self):
        with tempfile.TemporaryDirectory() as tmp:
            case = Path(tmp) / "benchmark/model/example"
            (case / "modules/foo/assets").mkdir(parents=True)
            (case / "README.md").touch()
            (case / "Dockerfile").write_text("FROM scratch\nCOPY modules/*/assets /app/\n")
            for path in ["foo/assets/data.json", "bar/assets/deep/deleted.json"]:
                images, _ = plan([f"benchmark/model/example/modules/{path}"], cwd=tmp)
                self.assertEqual([row["id"] for row in images], ["benchmark/model/example"])
            self.assertFalse(plan(["benchmark/model/example/modules/foo/other/file"], cwd=tmp)[0])

    def test_new_case_and_copy_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            case = Path(tmp) / "benchmark/model/example"
            case.mkdir(parents=True)
            (case / "README.md").touch()
            plan([], cwd=tmp, error="Missing")
            docker = case / "Dockerfile"
            docker.write_text("FROM scratch\nCOPY run.sh /run.sh\n")
            plan([], cwd=tmp, error="Missing build input")
            (case / "run.sh").touch()
            (case / "build.yaml").write_text("name: custom\nwatch: [shared/base]\n")
            for src in ["shared/base/version", "benchmark/model/example/run.sh"]:
                images, reports = plan([src], cwd=tmp)
                self.assertEqual(images[0]["name"], "custom")
                self.assertEqual(reports, ["benchmark/model/example"])
            docker.write_text("FROM scratch\nCOPY . /app\n")
            self.assertEqual(len(plan(["benchmark/model/example/README.md"], cwd=tmp)[0]), 1)
            docker.write_text("FROM scratch\nCOPY ../bad /app\n")
            plan([], cwd=tmp, error="outside")
            docker.write_text("FROM scratch\n")
            (case / "build.yaml").write_text("name: 'bad:tag'\n")
            plan([], cwd=tmp, error="Invalid image")
