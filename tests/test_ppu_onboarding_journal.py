"""Simulate the customer workflow through the CLI, without hardware or network."""

from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SKILL = Path(__file__).resolve().parents[1] / "skills" / "ppu-model-onboarding"
SCRIPT = SKILL / "scripts" / "onboard.py"
TARGET = SKILL / "assets" / "target.json"


class JournalTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def cli(self, *args, code=0, directory="run"):
        proc = subprocess.run([sys.executable, "-B", SCRIPT, directory, *args], cwd=self.root,
                              capture_output=True, text=True)
        self.assertEqual(proc.returncode, code, proc.stderr or proc.stdout)
        if code == 2:
            self.assertNotIn("Traceback", proc.stderr)
            self.assertEqual(proc.stdout, "")
            return proc.stderr
        return json.loads(proc.stdout)

    def init(self, **kwargs):
        return self.cli("init", "--framework", "megatron", "--goal", "train sample", **kwargs)

    def start(self, phase, *extra, **kwargs):
        return self.cli("start", phase, "--revision", "r1", "--command", "private command",
                        *extra, **kwargs)

    def finish(self, attempt, status, *extra, **kwargs):
        return self.cli("finish", str(attempt), status, "--next", "check outputs",
                        "--evidence", "local log", *extra, **kwargs)

    def test_source_precedence_and_explicit_fallback(self):
        primary = self.init()["source"]
        self.assertEqual(primary["repository"], "https://github.com/flytiger-eco/Megatron-LM-for-sail")
        self.assertNotIn("NVIDIA", str(primary))
        links = self.cli("source", "--query", "query + mask")
        self.assertIn("query+%2B+mask", links["code"])
        self.assertIn("is%3Apr", links["pull_requests"])
        self.cli("source", "--sail-gap", "  ", code=2)
        self.cli("source", "--sail-gap", "pin r1 lacks the required registration")
        self.assertEqual(self.cli("resume")["source"]["repository"],
                         "https://github.com/NVIDIA/Megatron-LM")
        swift = self.cli("init", "--framework", "swift", "--goal", "sft", directory="sft")
        self.assertEqual(swift["source"]["repository"], "https://github.com/modelscope/ms-swift")
        self.cli("source", "--sail-gap", "missing", directory="sft", code=2)

    def test_baseline_survives_handoff(self):
        self.init()
        self.cli("baseline", "--pin", "r3", "--closest", "existing decoder",
                 "--test", "decoder test", "--gap", "wire missing flag")
        self.start("block")
        self.assertEqual(self.cli("resume")["baseline"]["gap"], "wire missing flag")

    def test_scheduler_id_after_submission_and_blocked_case(self):
        self.init()
        self.start("block", "--change", "first operator")
        self.cli("bind", "2", "--job", "future", code=2)
        self.cli("bind", "1", "--job", "original")
        self.cli("bind", "1", "--job", "another", code=2)
        self.assertEqual(self.cli("resume")["last_attempt"]["job"], "original")
        self.assertIsNone(self.finish(1, "blocked", "--device")["first_model_launch_seconds"])
        self.cli("bind", "1", "--job", "another", code=2)

    def test_concurrent_submissions_reserve_only_one_attempt(self):
        self.init()
        command = [sys.executable, "-B", SCRIPT, "run", "start", "block",
                   "--revision", "r1", "--command", "test"]
        options = dict(cwd=self.root, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        with subprocess.Popen(command, **options) as first, subprocess.Popen(command, **options) as second:
            errors = [proc.communicate()[1] for proc in (first, second)]
            self.assertEqual(sorted([first.returncode, second.returncode]), [0, 2])
            self.assertIn(b"unresolved attempt", b"".join(errors))
        self.assertEqual(len(self.cli("resume", "--history")["history"]), 1)

    def test_load_can_pin_the_target_but_cannot_certify_training(self):
        self.init()
        self.start("load", "--target", TARGET)
        self.finish(1, "passed", "--device")
        self.assertIn("training", " ".join(self.report({})["gaps"]))
        target = json.loads(TARGET.read_text())
        self.assertEqual(self.cli("resume")["target"], target)
        target["updates"] += 1
        (self.root / "changed.json").write_text(json.dumps(target))
        self.assertIn("target changed", self.start("train", "--target", "changed.json", code=2))
        self.start("train", "--target", TARGET)

    def test_private_journal_rejects_shared_paths_without_modifying_them(self):
        folder = self.root / "run"
        folder.mkdir()
        folder.chmod(0o755)
        self.assertIn("private", self.init(code=2))
        db = folder / "progress.sqlite3"
        self.assertFalse(db.exists())
        self.assertEqual(folder.stat().st_mode & 0o777, 0o755)
        folder.chmod(0o700)
        previous = os.umask(0)
        try:
            self.init()
        finally:
            os.umask(previous)
        self.assertEqual(db.stat().st_mode & 0o777, 0o600)
        db.chmod(0o644)
        self.assertIn("private", self.cli("resume", code=2))
        saved = db.rename(folder / "saved")
        saved.chmod(0o600)
        db.symlink_to(saved)
        self.assertIn("private", self.cli("resume", code=2))

    def test_real_weights_require_a_specific_checkpoint(self):
        self.init()
        target = json.loads(TARGET.read_text())
        for name in (None, "  ", 12):
            target["config"]["checkpoint"] = name
            (self.root / "bad.json").write_text(json.dumps(target))
            self.assertIn("checkpoint", self.start("train", "--target", "bad.json", code=2))
        del target["config"]["checkpoint"]
        (self.root / "bad.json").write_text(json.dumps(target))
        self.assertIn("checkpoint", self.start("train", "--target", "bad.json", code=2))
        target["config"]["weights"] = "random"
        (self.root / "random.json").write_text(json.dumps(target))
        self.start("train", "--target", "random.json")

    def test_target_preserves_numeric_types(self):
        self.init()
        target = json.loads(TARGET.read_text())
        target["config"]["dropout"] = 0.125
        (self.root / "target.json").write_text(json.dumps(target))
        self.start("train", "--target", "target.json")
        self.assertEqual(self.cli("resume")["target"], target)
        self.finish(1, "failed")
        target["config"]["dropout"] = "0.125"
        (self.root / "target.json").write_text(json.dumps(target))
        self.start("train", "--target", "target.json", code=2)

    def test_interrupt_recover_and_time_first_device_case(self):
        self.init()
        self.start("probe")
        self.finish(1, "passed", "--device")
        self.start("block", "--job", "example-job")
        self.init(code=2)
        self.start("block", code=2)
        self.finish(1, "passed", code=2)
        pending = self.cli("resume")
        self.assertIsNone(pending["first_model_launch_seconds"])
        self.assertEqual(pending["last_attempt"]["job"], "example-job")
        self.finish(2, "failed", "--device", "--oom", "backward")
        saved = self.cli("resume", "--history")
        self.assertGreaterEqual(saved["first_model_launch_seconds"], 0)
        self.assertEqual(saved["history"][0]["evidence"], "local log")
        self.assertEqual(saved["previous_passes"], [1])
        self.assertIn("query chunks", str(saved["last_attempt"]["memory_tests"]))
        self.start("cpu")
        self.finish(3, "passed", "--device", code=2)
        self.finish(3, "blocked")
        self.assertNotIn("memory_tests", self.cli("resume")["last_attempt"])

    def test_memory_tests_by_phase(self):
        self.init()
        for i, (phase, term) in enumerate([("load", "shard"), ("forward", "masks"),
                                           ("optimizer", "moments")], start=1):
            self.start("smoke")
            self.finish(i, "passed", "--oom", phase, code=2)
            record = self.finish(i, "failed", "--oom", phase)["last_attempt"]
            self.assertIn(term, record["memory_tests"][0])
            self.assertIn("permission", record["memory_tests"][-1])

    def test_feedback_is_local_and_redacts_private_fields(self):
        self.init()
        self.start("block")
        self.finish(1, "failed", "--device")
        args = ("issue", "--component", "loader", "--summary", "missing registration",
                "--priority", "high", "--evidence", "private trace")
        self.cli(*args, "--status", "open", "--repo", "https://example.invalid", code=2)
        self.cli(*args, "--status", "open")
        self.assertIn("still to be verified", self.cli("report", code=1)["ask_customer"])
        self.cli(*args, "--status", "workaround", "--repo", "flytiger-eco/Megatron-LM-for-sail")
        report = self.cli("report", code=1)
        self.assertEqual(report["failed_attempts_to_review"], [1])
        self.assertEqual(len(report["ppu_issues"]), 1)
        self.assertEqual(report["ppu_issues"][0]["status"], "workaround")
        self.assertNotIn("private", str(report))
        self.assertIn("PR", report["ask_customer"])
        self.assertIn("flytiger-eco/Megatron-LM-for-sail", report["ask_customer"])

    def test_public_component_owners_are_suggested_in_priority_order(self):
        self.init()
        for priority, repo in (("low", "sample-org/runtime"), ("high", "sample-org/extension")):
            self.cli("issue", "--component", "runtime", "--summary", priority + " impact",
                     "--evidence", "local", "--priority", priority, "--repo", repo, "--status", "open")
        prompt = self.cli("report", code=1)["ask_customer"]
        self.assertIn("sample-org/extension, sample-org/runtime", prompt)

    def initial(self, attempt, revision="r1", code=0, **changes):
        parity = dict(config=json.loads(TARGET.read_text())["config"], reference="sample-golden-batch-v1",
                      after_updates=0, shared_model_code=[], gradient_coverage="full",
                      revision=revision, shape=[2, 1024], output_dtype="bf16", gradient_dtype="bf16",
                      metrics={"output.relative_l2": 0.001, "gradient.cosine": 1.0},
                      independent=True, outputs_ok=True, gradients_ok=True)
        parity.update(changes)
        record = dict(attempt=attempt, revision=revision, updates=0, parity=parity)
        (self.root / "initial.json").write_text(json.dumps(record))
        return self.cli("check-parity", "--result", "initial.json", code=code)

    def training(self, framework="megatron", target=TARGET):
        self.cli("init", "--framework", framework, "--goal", "train sample")
        self.start("train", "--target", target)
        self.finish(1, "failed", "--device", "--failed-step", "23")
        self.start("train")
        self.initial(2)
        self.finish(2, "passed", "--device", "--worker-exits", "0", "0")
        config = json.loads(TARGET.read_text())["config"]
        return dict(attempt=2, revision="r1", config=config, worker_exits=[0, 0], shape=[2, 1024],
                    framework_calls=["megatron.training.training.train_step"],
                    finite=True, parameters_updated=True, logging_ok=True,
                    strict_load=True, updates=23, skipped=0,
                    parity=dict(config=deepcopy(config), reference="sample-golden-batch-v1", after_updates=0,
                                shared_model_code=[], gradient_coverage="full",
                                shape=[2, 1024], output_dtype="torch.bfloat16", gradient_dtype="bf16",
                                metrics={"output.relative_l2": 0.001, "gradient.cosine": 1.0},
                                revision="r1", independent=True,
                                outputs_ok=True, gradients_ok=True))

    def report(self, result, code=1):
        (self.root / "result.json").write_text(json.dumps(result))
        return self.cli("report", "--result", "result.json", code=code)

    def test_rank_files_cannot_replace_each_other_or_hide_failed_updates(self):
        sys.path.insert(0, str(SCRIPT.parent))
        try:
            from rank_results import write_rank_result
        finally:
            sys.path.pop(0)
        result = self.training()
        folder = self.root / "ranks"
        first = write_rank_result(folder, result, rank=0, world_size=2)
        self.assertEqual(first.stat().st_mode & 0o777, 0o600)
        with self.assertRaises(FileExistsError):
            write_rank_result(folder, {}, rank=0, world_size=2)
        with self.assertRaises(ValueError):
            write_rank_result(folder, {"rank": 0}, rank=1, world_size=2)
        with self.assertRaises(ValueError):
            write_rank_result(folder, {"loss": float("nan")}, rank=1, world_size=2)
        check = ("report", "--rank-dir", folder)
        self.assertIn("expected 2", self.cli(*check, code=2))
        self.assertIn("--rank-dir", self.cli("report", "--result", first, code=2))
        worker = {k: result[k] for k in ("attempt", "revision", "updates", "skipped", "finite")}
        second = write_rank_result(folder, worker, rank=1, world_size=2)
        success = self.cli(*check)
        self.assertFalse(success["gaps"])
        self.assertEqual(success["rank_checks"][1], {"rank": 1, "updates": 23, "skipped": 0, "finite": True,
                                                     "missing_required_fields": []})
        self.assertIn("logging_ok", success["rank_record_policy"]["optional_on_nonzero_ranks"])
        good = json.loads(second.read_text())
        for key, value in (("revision", "old"), ("attempt", 1), ("world_size", 8), ("rank", False)):
            second.write_text(json.dumps({**good, key: value}))
            self.assertIn(key, self.cli(*check, code=2))
        for key, value in (("updates", 22), ("finite", False), ("skipped", 1), ("strict_load", False),
                           ("parity", dict(result["parity"], outputs_ok=False)), ("worker_exits", [0, 1]),
                           ("framework_calls", []), ("shape", [2, 256])):
            second.write_text(json.dumps({**good, key: value}))
            report = self.cli(*check, code=1)
            self.assertIn(key, str(report["rank_gaps"]))
            self.assertFalse(report["independent_parity"])
            if key == "framework_calls":
                self.assertFalse(report["native_step_observed"])
        del good["skipped"]
        second.write_text(json.dumps(dict(good, strict_load=False, log="private observation")))
        report = self.cli(*check, code=1)
        self.assertNotIn("skipped", report["rank_checks"][1])
        self.assertEqual(report["rank_checks"][1]["missing_required_fields"], ["skipped"])
        self.assertNotIn("private observation", str(report))
        self.assertEqual(len(report["rank_gaps"]), 2)
        second.unlink()
        second.symlink_to(first)
        self.assertIn("rank 1", self.cli(*check, code=2))

    def test_worker_gate_needs_no_journal_and_rejects_bad_numbers_despite_success_flags(self):
        result = self.training()
        worker = self.root / "worker"
        worker.mkdir()

        def check(code, revision="r1"):
            (worker / "result.json").write_text(json.dumps(result))
            proc = subprocess.run([sys.executable, "-B", SCRIPT.with_name("evidence.py"),
                                   "--revision", revision, "--target", TARGET, "--result", "result.json"],
                                  cwd=worker, capture_output=True, text=True)
            self.assertEqual(proc.returncode, code, proc.stderr or proc.stdout)
            self.assertFalse((worker / "progress.sqlite3").exists())
            return json.loads(proc.stdout)

        self.assertIn("initial record", str(check(1)["gaps"]))
        result["updates"] = 0
        self.assertEqual(check(0), {"scope": "parity_only", "gaps": []})
        self.assertTrue(check(1, "stale")["gaps"])
        result["parity"]["metrics"] = {"output.relative_l2": 0.25, "gradient.cosine": 0.94}
        self.assertEqual(len(check(1)["gaps"]), 2)

    def test_global_nonfinite_result_preserves_the_unaffected_rank_and_measurements(self):
        result = self.training()
        ranks = self.root / "ranks"
        ranks.mkdir(mode=0o700)
        peer = {k: result[k] for k in ("attempt", "revision", "updates", "skipped", "finite")}
        for rank, rec in enumerate((dict(result, finite=False), peer)):
            (ranks / f"rank-{rank}.json").write_text(json.dumps(dict(rec, rank=rank, world_size=2)))
        report = self.cli("report", "--rank-dir", ranks, code=1)
        self.assertEqual(report["assessment"], "incomplete")
        self.assertEqual(report["rank_gaps"], [])
        self.assertIn("finite", str(report["gaps"]))
        self.assertTrue(report["rank_checks"][1]["finite"])
        self.assertTrue(report["limits_met"])

    def test_first_step_check_stops_a_loss_only_proxy_before_the_full_run(self):
        result = self.training(framework="swift")
        result["updates"] = 1
        del result["parity"]
        cli = [sys.executable, "-B", SCRIPT.with_name("evidence.py"), "--target", TARGET]
        self.assertEqual(subprocess.run(cli + ["--stage", "target"], capture_output=True).returncode, 0)
        for symbol, code in (("compute_loss", 1), ("training_step", 0)):
            result["framework_calls"] = ["swift.trainers.seq2seq_trainer." + symbol]
            (self.root / "step.json").write_text(json.dumps(result))
            check = subprocess.run(cli + ["--stage", "step", "--framework", "swift", "--revision",
                                         "r1", "--result", "step.json"],
                                   cwd=self.root, capture_output=True, text=True)
            self.assertEqual(check.returncode, code, check.stderr or check.stdout)
            self.assertEqual(json.loads(check.stdout)["scope"], "step_only")
            if code:
                self.assertIn("compute_loss alone", check.stdout)

    def test_a_training_exit_cannot_replace_a_persisted_initial_check(self):
        self.init()
        self.start("train", "--target", TARGET)
        args = ("--device", "--worker-exits", "0", "0")
        self.assertIn("check-parity", self.finish(1, "passed", *args, code=2))
        self.initial(1, code=1, after_updates=1)
        self.finish(1, "passed", *args, code=2)
        self.initial(1)
        # A final worker summary can't substitute for an initial record.
        late = json.loads((self.root / "initial.json").read_text())
        late["updates"] = 20
        (self.root / "late.json").write_text(json.dumps(late))
        self.cli("check-parity", "--result", "late.json", code=1)
        self.finish(1, "passed", *args, code=2)
        self.assertFalse(self.cli("resume")["last_attempt"]["parity_checked"])

    def test_pending_report_diagnoses_missing_evidence_without_closing_a_run(self):
        result = self.training()
        self.start("train")
        result["attempt"] = 3
        result["parity"]["metrics"]["output.relative_l2"] = 0.5
        preview = self.report(result)
        self.assertEqual(preview["training_status"], "pending")
        self.assertFalse(preview["limits_met"])
        self.assertIn("check-parity", str(preview["gaps"]))
        self.assertIn("finish", str(preview["gaps"]))
        self.initial(3)
        result["parity"]["metrics"]["output.relative_l2"] = 0.001
        preview = self.report(result)
        self.assertTrue(preview["independent_parity"])
        self.assertEqual(preview["assessment"], "incomplete")
        self.assertEqual(preview["initial_metric_checks"], preview["metric_checks"])
        self.assertEqual(self.cli("resume")["last_attempt"]["status"], "pending")

    def test_initial_shape_cannot_change_even_without_an_explicit_target_shape(self):
        self.init()
        target = json.loads(TARGET.read_text())
        del target["config"]["input_shape"]
        (self.root / "variable.json").write_text(json.dumps(target))
        self.start("parity", "--target", "variable.json")
        self.initial(1, config=target["config"], shape=[2, 64])
        self.finish(1, "passed", "--device", "--worker-exits", "0", "0")
        self.start("train")
        self.finish(2, "passed", "--device", "--worker-exits", "0", "0")
        parity = json.loads((self.root / "initial.json").read_text())["parity"]
        record = dict(attempt=2, revision="r1", config=target["config"], shape=[2, 1024],
                      framework_calls=["megatron.training.training.train_step"], updates=20,
                      skipped=0, finite=True, parameters_updated=True, logging_ok=True, strict_load=True,
                      parity=dict(parity, shape=[2, 1024]))
        result = self.report(record)
        self.assertIn("initial comparison shape", str(result["gaps"]))
        self.assertFalse(result["independent_parity"])

    def test_previous_parity_needs_a_passed_device_attempt_and_matching_revision(self):
        self.init()
        self.start("parity", "--target", TARGET)
        self.finish(1, "passed", "--device", code=2)
        self.initial(1)
        self.assertIn("worker-exits", self.finish(1, "passed", "--device", "--worker-exits", "0", code=2))
        self.finish(1, "passed", "--device", "--worker-exits", "0", "0")
        accepted = self.start("train")["last_attempt"]
        self.assertEqual(accepted["initial_check_attempt"], 1)
        self.finish(2, "failed", "--device")
        self.start("train")
        self.finish(3, "passed", "--device", "--worker-exits", "0", "0", code=2)
        self.finish(3, "failed")
        self.start("parity")
        self.initial(4)
        self.finish(4, "passed", "--device", "--worker-exits", "0", "0")
        other = self.cli("start", "train", "--revision", "r2", "--command", "train")
        self.assertNotIn("initial_check_attempt", other["last_attempt"])

    def test_component_match_and_sampled_gradients_cannot_certify_everything(self):
        result = self.training()
        result["parity"].update(shared_model_code=["decoder"], gradient_coverage="sampled",
                                sample_count=128)
        report = self.report(result)
        self.assertTrue(report["limits_met"])
        self.assertFalse(report["independent_parity"])
        self.assertIn("component", " ".join(report["gaps"]))
        result["parity"]["shared_model_code"] = []
        self.assertIn("gradient_coverage", " ".join(self.report(result)["gaps"]))
        result["parity"]["gradient_coverage"] = "full"
        del result["parity"]["shared_model_code"]
        self.assertFalse(self.report(result)["independent_parity"])

    def test_post_update_comparison_is_separate_from_the_initial_check(self):
        target = json.loads(TARGET.read_text())
        target["verify_after_updates"] = 1
        other = self.root / "post.json"
        other.write_text(json.dumps(target))
        result = self.training(target=other)
        self.assertIn("update count 1", " ".join(self.report(result)["gaps"]))
        result["parity"]["after_updates"] = 1
        report = self.report(result, code=0)
        self.assertEqual((report["initial_check_attempt"], report["parity_after_updates"]), (2, 1))

    def test_sampled_checks_need_an_explicit_goal_and_sample_count(self):
        target = json.loads(TARGET.read_text())
        target["gradient_coverage"] = "sampled"
        target["min_gradient_samples"] = 512
        (self.root / "sampled.json").write_text(json.dumps(target))
        self.init()
        self.start("parity", "--target", "sampled.json")
        for count in (None, False, 0, 511):
            self.initial(1, code=1, gradient_coverage="sampled", sample_count=count)
        self.assertEqual(self.initial(1, gradient_coverage="sampled", sample_count=512)["sample_count"], 512)

    def test_full_scope_and_pre_update_record_cannot_be_ambiguous(self):
        self.init()
        self.start("parity", "--target", TARGET)
        self.assertIn("sample_count", str(self.initial(1, code=1, sample_count=8)["gaps"]))
        self.initial(1)
        path = self.root / "initial.json"
        data = json.loads(path.read_text())
        del data["updates"]
        path.write_text(json.dumps(data))
        self.assertIn("updates=0", str(self.cli("check-parity", "--result", path, code=1)["gaps"]))

    def test_reject_bad_points_and_reversed_limits(self):
        self.init()
        target = json.loads(TARGET.read_text())
        for bad in ({"verify_after_updates": True}, {"verify_after_updates": 21},
                    {"verify_after_updates": -1}, {"gradient_coverage": "unknown"},
                    {"min_gradient_samples": 1}, {"gradient_coverage": "sampled", "min_gradient_samples": True},
                    {"limits": {"output.relative_l2": {"min": 0}, "gradient.cosine": {"min": 0.5}}},
                    {"limits": {"output.relative_l2": {"max": 1}, "gradient.cosine": {"max": 1}}}):
            (self.root / "bad.json").write_text(json.dumps({**target, **bad}))
            self.start("train", "--target", "bad.json", code=2)

    def test_delay_and_run_identity(self):
        result = self.training()
        self.assertEqual(self.cli("resume")["first_failure"], 1)
        self.assertEqual(self.cli("resume")["replay_through_update"], 23)
        self.assertEqual(self.report(result, code=0)["gaps"], [])
        for field, value in [("updates", 20), ("attempt", 1), ("revision", "old"),
                             ("worker_exits", [0]), ("worker_exits", [0, 1]),
                             ("strict_load", False), ("parameters_updated", False),
                             ("finite", 1), ("skipped", False), ("logging_ok", False)]:
            with self.subTest(field=field):
                self.assertTrue(self.report(dict(result, **{field: value}))["gaps"])
        self.start("block")
        self.report(result)

    def test_report_keeps_measurements_when_the_training_attempt_fails(self):
        result = self.training()
        self.start("train")
        self.finish(3, "failed", "--device")
        result["attempt"] = 3
        result["parity"]["metrics"].update({"output.relative_l2": 0, "gradient.cosine": 1})
        result["framework_calls"] = []
        report = self.report(result)
        self.assertEqual(report["assessment"], "incomplete")
        self.assertFalse(report["native_step_observed"])
        self.assertTrue(report["limits_met"])
        self.assertIsNone(report["initial_check_attempt"])
        self.assertIn({"metric": "gradient.cosine", "measured": "1", "min": "0.999",
                       "display": "gradient.cosine = 1 (min 0.999)"}, report["metric_checks"])
        self.assertIn({"metric": "output.relative_l2", "measured": "0", "max": "0.01",
                       "display": "output.relative_l2 = 0 (max 0.01)"}, report["metric_checks"])

    def test_framework_import_or_plain_distributed_loop_is_insufficient(self):
        result = self.training()
        for calls in (None, [], ["torch.distributed.init_process_group"],
                      ["megatron.core.parallel_state.initialize_model_parallel"],
                      ["swift.trainers.trainer.training_step"]):
            result["framework_calls"] = calls
            self.assertIn("megatron", " ".join(self.report(result)["gaps"]))
        result["framework_calls"] = ["megatron.core.pipeline_parallel.schedules.forward_backward_no_pipelining"]
        self.assertEqual(self.report(result, code=0)["gaps"], [])

    def test_swift_loss_in_a_custom_loop_does_not_prove_a_trainer_step(self):
        result = self.training(framework="swift")
        calls = ["swift.pipelines.train.sft.run", "swift.trainers.mixin.train",
                 "swift.trainers.seq2seq_trainer.compute_loss", "torch.optim.adamw.step"]
        result["framework_calls"] = calls
        self.assertIn("compute_loss alone", " ".join(self.report(result)["gaps"]))
        calls.append("swift.trainers.seq2seq_trainer.training_step")
        self.assertEqual(self.report(result, code=0)["gaps"], [])

    def test_one_comparison_identifies_its_point_and_reference(self):
        result = self.training()
        self.assertEqual(self.report(result, code=0)["parity_after_updates"], 0)
        for field, value in [("after_updates", True), ("after_updates", -1), ("after_updates", 24),
                             ("reference", "different-version")]:
            self.report(dict(result, parity=dict(result["parity"], **{field: value})))

    def test_upstream_id_alone_cannot_hide_another_implementation(self):
        self.init()
        target = json.loads(TARGET.read_text())
        ref = target["reference"] = {"kind": "upstream", "id": "provider-r1"}
        for digest in (None, 99, "a" * 63, "g" * 64, "a" * 64):
            if digest is not None:
                ref["sha256"] = digest
            (self.root / "target.json").write_text(json.dumps(target))
            self.start("parity", "--target", "target.json", code=0 if digest == "a" * 64 else 2)
        parity = dict(config=target["config"], reference=ref["id"], revision="r1",
                      shared_model_code=[], gradient_coverage="full",
                      after_updates=0, shape=[2, 1024], output_dtype="bf16", gradient_dtype="bf16",
                      metrics={"output.relative_l2": 0.001, "gradient.cosine": 1.0},
                      independent=True, outputs_ok=True, gradients_ok=True)
        for digest, code in [(None, 1), ("b" * 64, 1), (ref["sha256"], 0)]:
            if digest:
                parity["loaded_sha256"] = digest
            (self.root / "out.json").write_text(json.dumps(dict(attempt=1, revision="r1", updates=0, parity=parity)))
            result = self.cli("check-parity", "--result", "out.json", code=code)
            self.assertEqual(result["independent_parity"], not code)
            if code:
                self.assertIn("reference.sha256", " ".join(result["gaps"]))

    def test_custom_reference_control_must_actually_miss_a_pinned_limit(self):
        self.init()
        target = json.loads(TARGET.read_text())
        target.pop("reference")
        def pin(code):
            (self.root / "target.json").write_text(json.dumps(target))
            return self.start("parity", "--target", "target.json", code=code)
        self.assertIn("reference", pin(2))
        target["reference"] = {"kind": "custom", "id": "test-fixture-v1"}
        pin(0)
        parity = dict(config=target["config"], reference="test-fixture-v1", revision="r1",
                      shared_model_code=[], gradient_coverage="full",
                      after_updates=0, shape=[2, 1024], output_dtype="bf16", gradient_dtype="bf16",
                      metrics={"output.relative_l2": 0.001, "gradient.cosine": 1.0},
                      independent=True, outputs_ok=True, gradients_ok=True)
        for value, code in [(None, 1), ("0.7", 1), (-1, 1), (0.01, 1), (0.7, 0)]:
            parity["control"] = dict(change="swap two channels", metric="output.relative_l2", value=value)
            (self.root / "out.json").write_text(json.dumps(dict(attempt=1, revision="r1", updates=0, parity=parity)))
            self.cli("check-parity", "--result", "out.json", code=code)

    def test_bad_individual_metrics_cannot_hide_behind_passing_aggregates(self):
        result = self.training()
        for key, value in [("gradient.cosine", 1.04), ("gradient.layer.weight.cosine", 1.0003),
                           ("output.relative_l2", -0.3)]:
            result["parity"]["metrics"][key] = value
            self.assertIn("invalid metric value for " + key, " ".join(self.report(result)["gaps"]))

    def test_actual_scope_and_independent_parity_must_match(self):
        result = self.training()
        partial = dict(result["config"])
        del partial["checkpoint"]
        missing = [{"path": ["checkpoint"], "reason": "missing"}]
        self.assertEqual(self.report(dict(result, config=partial))["config_differences"], missing)
        parity = dict(result["parity"], config=partial)
        self.assertEqual(self.report(dict(result, parity=parity))["parity_config_differences"], missing)
        for key, val in [("independent", False), ("gradients_ok", False),
                         ("revision", "old"), ("config", dict(result["config"], chunk=1024))]:
            with self.subTest(key=key):
                self.report(dict(result, parity=dict(result["parity"], **{key: val})))
        smaller = dict(result["config"], trainable="dense only", blocks=5, weights="synthetic")
        report = self.report(dict(result, config=smaller))
        self.assertEqual(report["scope"]["blocks"], 5)
        self.assertEqual(report["target_scope"]["blocks"], 8)
        self.assertEqual(report["updates_required"], 23)
        self.assertEqual(report["updates_completed"], 23)
        self.assertEqual(len(report["config_differences"]), 3)
        (self.root / "changed.json").write_text(json.dumps(dict(config=smaller, updates=2)))
        self.start("train", "--target", "changed.json", code=2)
        self.assertEqual(self.cli("resume")["target"]["config"], result["config"])

    def test_copied_configs_do_not_cover_shorter_or_fp32_only_comparisons(self):
        result = self.training()
        for key, value in (("shape", [2, 512]), ("shape", [2, 1024.0]),
                           ("output_dtype", None), ("gradient_dtype", "fp32")):
            with self.subTest(key=key):
                check = dict(result["parity"], **{key: value})
                report = self.report(dict(result, parity=check))
                self.assertFalse(report["independent_parity"])
                self.assertIn(key, " ".join(report["gaps"]))
        short = dict(result, shape=[2, 512], parity=dict(result["parity"], shape=[2, 512]))
        self.assertIn("input_shape", " ".join(self.report(short)["gaps"]))

    def test_revised_bounds_cannot_turn_a_miss_into_a_pass(self):
        result = self.training()
        parity = result["parity"]
        for name, value in (("gradient.cosine", 0.2), ("output.relative_l2", 0.03),
                            ("gradient.cosine", True), ("output.relative_l2", None)):
            metrics = {**parity["metrics"], name: value}
            changed = dict(parity, metrics=metrics, tolerance="changed after run")
            report = self.report(dict(result, parity=changed))
            self.assertIn(name, " ".join(report["gaps"]))
            if value is None or value is True:
                row = next(row for row in report["metric_checks"] if row["metric"] == name)
                self.assertIsNone(row["measured"])
                self.assertIn("unavailable", row["display"])

    def test_limits_can_be_pinned_at_first_parity_test(self):
        self.init()
        target = json.loads(TARGET.read_text())
        self.start("parity", "--target", TARGET)
        self.finish(1, "failed")
        target["limits"]["gradient.cosine"]["min"] = 0.1
        (self.root / "changed.json").write_text(json.dumps(target))
        self.start("train", "--target", "changed.json", code=2)
        self.assertEqual(self.cli("resume")["target"]["limits"]["gradient.cosine"]["min"], 0.999)

    def test_supplemental_parity_cannot_mask_a_failure(self):
        result = self.training()
        self.start("parity")
        self.report(result)
        self.initial(3)
        self.finish(3, "passed", "--device", "--worker-exits", "0", "0")
        self.assertTrue(self.report(result, code=0)["independent_parity"])
        result["parity"]["config"]["chunk"] = 1024
        self.assertEqual(self.report(result)["parity_config_differences"][0]["path"], ["chunk"])
        result["parity"]["config"]["chunk"] = 512
        self.start("parity")
        self.finish(4, "failed", "--device")
        self.report(result)

    def test_worker_cannot_predeclare_launcher_success_in_result(self):
        self.init()
        self.start("train", "--target", TARGET)
        self.initial(1)
        for args in ([], ["--worker-exits", "0"], ["--worker-exits", "0", "1"]):
            self.finish(1, "passed", "--device", *args, code=2)
        self.assertEqual(self.cli("resume")["last_attempt"]["status"], "pending")
        saved = self.finish(1, "passed", "--device", "--worker-exits", "0", "0")
        self.assertEqual(saved["last_attempt"]["worker_exits"], [0, 0])

    def test_check_parity_before_training_reports_misses_without_closing_attempt(self):
        self.init()
        self.start("parity", "--target", TARGET)
        parity = dict(config=json.loads(TARGET.read_text())["config"], reference="sample-golden-batch-v1",
                      after_updates=0, shared_model_code=[], gradient_coverage="full",
                      revision="r1", shape=[2, 1024], output_dtype="bf16", gradient_dtype="bf16",
                      metrics={"output.relative_l2": 0.001, "gradient.cosine": 0.31},
                      independent=True, outputs_ok=True, gradients_ok=True)
        def check(attempt, code):
            record = dict(attempt=attempt, revision="r1", updates=0, parity=parity)
            (self.root / "early.json").write_text(json.dumps(record))
            return self.cli("check-parity", "--result", "early.json", code=code)
        check(2, 2)
        self.assertIn("gradient.cosine measured 0.31, min 0.999", str(check(1, 1)["gaps"]))
        self.assertEqual(self.cli("resume")["last_attempt"]["status"], "pending")
        self.finish(1, "failed", "--device")
        check(1, 2)
        self.start("train")
        parity["metrics"]["gradient.cosine"] = 1.0
        self.assertTrue(check(2, 0)["independent_parity"])
        self.assertEqual(self.cli("resume")["last_attempt"]["status"], "pending")

    def test_exploration_does_not_consume_the_first_target(self):
        self.init()
        for phase in ("parity", "train"):
            self.assertIn("--target", self.start(phase, code=2))
        self.assertIsNone(self.cli("resume")["last_attempt"])
        self.start("smoke")
        self.finish(1, "failed", "--device")
        self.start("train", "--target", TARGET)

    def test_invalid_fixed_shapes_and_empty_metric_names(self):
        self.init()
        target = json.loads(TARGET.read_text())
        for shape in ([], [True, 2], [1, 0], "2x8"):
            bad = dict(target, config=dict(target["config"], input_shape=shape))
            (self.root / "bad.json").write_text(json.dumps(bad))
            self.start("parity", "--target", "bad.json", code=2)
        limits = target["limits"]
        limits["gradient."] = limits.pop("gradient.cosine")
        (self.root / "bad.json").write_text(json.dumps(target))
        self.start("parity", "--target", "bad.json", code=2)
        del target["limits"]
        (self.root / "bad.json").write_text(json.dumps(target))
        self.assertIn("limits", self.start("train", "--target", "bad.json", code=2))
        self.assertIsNone(self.cli("resume")["last_attempt"])

    def test_invalid_target_or_no_device_evidence(self):
        self.init()
        (self.root / "bad.json").write_text('{"updates":true,"config":{}}')
        self.start("train", "--target", "bad.json", code=2)
        self.assertIsNone(self.cli("resume")["last_attempt"])
        self.start("train", "--target", TARGET)
        self.finish(1, "passed")
        self.assertIn("device", str(self.report({})["gaps"]))
