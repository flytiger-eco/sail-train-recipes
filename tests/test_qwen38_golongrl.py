"""Network-free checks. No Ray cluster, Docker daemon or accelerators required."""

import importlib.util
from itertools import product
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "best_practice/qwen3.8-flash-next/rl/verl"
SPEC = importlib.util.spec_from_file_location("preflight", RECIPE / "preflight.py")
preflight = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(preflight)


def render(**options):
    return subprocess.run(
        ["bash", str(RECIPE / "train.sh"), "--dry-run"],
        env={"PATH": os.environ["PATH"], **options},
        capture_output=True,
        text=True,
    )


class Qwen38GoLongRL(unittest.TestCase):
    def test_profiles(self):
        cases = (
            ("810e", "32k", 16, 8, 16, 4096, 0),
            ("810e", "64k", 16, 8, 2, 8192, 0),
            ("m890p", "32k", 8, 4, 16, 8192, 1),
            ("m890p", "64k", 8, 8, 2, 8192, 1),
        )
        for board, band, cards, sp, batch, budget, ple in cases:
            with self.subTest(board=board, band=band):
                result = render(BOARD=board, BAND=band, DRY_RUN_LAYERS="support memory qsa operators")
                self.assertEqual(result.returncode, 0, result.stderr)
                summary, *args = result.stdout.splitlines()
                self.assertIn(f"CARDS={cards} SP={sp} EP=8 PLE=8 PLE_CPU={ple}", summary)
                self.assertIn(f"data.train_batch_size={batch}", args)
                self.assertIn(f"actor_rollout_ref.actor.ppo_mini_batch_size={batch}", args)
                self.assertIn(f"actor_rollout_ref.actor.ppo_max_token_len_per_gpu={budget}", args)
                self.assertIn("actor_rollout_ref.rollout.quantization.moe=null", args)
                self.assertIn("actor_rollout_ref.rollout.dtype=bfloat16", args)
                self.assertIn("trainer.save_freq=-1", args)

    def test_full_bands(self):
        for band, sp, prompt, response, tokens in (
            ("32k", 4, 28600, 4096, 8192),
            ("64k", 4, 61380, 4096, 16384),
            ("128k", 8, 122800, 8192, 16384),
            ("256k", 8, 253900, 8192, 32768),
        ):
            for role, memory in product(("head", "worker"), (0, 1)):
                with self.subTest(band=band, role=role, memory=memory):
                    out = render(BOARD="m890p", PAIR_ROLE=role, BAND=band, STEPS="3",
                                 DRY_RUN_LAYERS="support memory" if memory else "support")
                    self.assertEqual(out.returncode, 0, out.stderr)
                    self.assertIn(f"SP={sp} EP=8 PLE=8 PLE_CPU=0", out.stdout)
                    self.assertIn(f"MEMORY={memory} QSA=0 OPERATORS=0", out.stdout)
                    self.assertIn(f"data.max_prompt_length={prompt}", out.stdout)
                    self.assertIn(f"data.max_response_length={response}", out.stdout)
                    self.assertIn(f"actor.ppo_max_token_len_per_gpu={tokens}", out.stdout)
                    self.assertIn("train_batch_size=16", out.stdout)
                    self.assertIn("ppo_mini_batch_size=16", out.stdout)
                    self.assertIn("rollout.n=8", out.stdout)
                    self.assertEqual("state_offload:cpu" in out.stdout, not memory)

    def test_32k_actor_budget(self):
        for role in ("head", "worker"):
            env = dict(BOARD="m890p", BAND="32k", PAIR_ROLE=role, STEPS="3",
                       DRY_RUN_LAYERS="support memory qsa operators")
            baseline = render(**env)
            self.assertEqual(baseline.returncode, 0, baseline.stderr)
            self.assertIn("SP=4 EP=8 PLE=8 PLE_CPU=0 MEMORY=1 QSA=1 OPERATORS=1", baseline.stdout)
            self.assertIn("actor.veomni.enable_full_shard=True\n", baseline.stdout)
            for field in ("tensor_model_parallel_size=8", "data_parallel_size=1", "expert_parallel_size=1",
                          "enable_prefix_caching=True", "log_prob_max_token_len_per_gpu=32768"):
                self.assertIn(f"actor_rollout_ref.rollout.{field}\n", baseline.stdout)
            key = "actor_rollout_ref.actor.ppo_max_token_len_per_gpu="
            self.assertEqual(baseline.stdout.count(key + "8192\n"), 1)
            for tokens in ("8192", "14336", "16384"):
                with self.subTest(role=role, tokens=tokens):
                    run = render(**env, M890_ACTOR_TOKENS=tokens, M890_SP="4", PLE_CPU="0")
                    self.assertEqual(run.returncode, 0, run.stderr)
                    self.assertEqual(run.stdout, baseline.stdout.replace(key + "8192\n", key + tokens + "\n"))
                    cpu = render(**env, M890_ACTOR_TOKENS=tokens, PLE_CPU="1")
                    self.assertEqual(cpu.returncode, 0, cpu.stderr)
                    self.assertEqual(cpu.stdout, run.stdout.replace("PLE_CPU=0", "PLE_CPU=1"))

    def test_invalid_actor_budget(self):
        env = dict(BOARD="m890p", BAND="32k", PAIR_ROLE="worker", M890_ACTOR_TOKENS="16384")
        for change in (dict(BOARD="810e", PAIR_ROLE=""), dict(PAIR_ROLE=""), dict(BAND="64k"),
                       dict(M890_SP="2"), dict(M890_SP="8"), dict(M890_ACTOR_TOKENS="16k"),
                       dict(M890_ACTOR_TOKENS="0"), dict(M890_ACTOR_TOKENS="8192+8192")):
            with self.subTest(change=change):
                out = render(**{**env, **change})
                self.assertNotEqual(out.returncode, 0)
                self.assertIn("M890_ACTOR_TOKENS", out.stderr)

    def test_two_node_communication_and_rollout(self):
        expected = {
            "32k": ((16, 3), (16, 3)),
            "64k": ((8, 3), (16, 14)),
            "128k": ((4, 6), (12, 24)),
            "256k": ((2, 10), (8, 28)),
        }
        for band, role in product(expected, ("head", "worker")):
            for mode, (seq, kv) in zip(("standard", "wide"), expected[band]):
                with self.subTest(role=role, band=band, mode=mode):
                    out = render(BOARD="m890p", PAIR_ROLE=role, BAND=band, M890_ROLLOUT=mode)
                    self.assertEqual(out.returncode, 0, out.stderr)
                    self.assertIn("CUDA_DEVICE_MAX_CONNECTIONS=1 TORCH_NCCL_BLOCKING_WAIT=1", out.stdout)
                    self.assertIn(f"rollout.max_num_seqs={seq}\n", out.stdout)
                    self.assertIn(f"kv_cache_memory_bytes={kv * 1024**3}\n", out.stdout)
                    self.assertIn("rollout.n=8\n", out.stdout)

    def test_two_node_cpu_ple(self):
        for role in ("head", "worker"):
            for layers in ("support memory", "support memory qsa operators"):
                with self.subTest(role=role, layers=layers):
                    opts = dict(BOARD="m890p", BAND="32k", PAIR_ROLE=role, DRY_RUN_LAYERS=layers)
                    default = render(**opts)
                    off = render(**opts, PLE_CPU="0")
                    on = render(**opts, PLE_CPU="1")
                    for result in (default, off, on):
                        self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(default.stdout, off.stdout)
                    self.assertIn("PLE_CPU=1 MEMORY=1", on.stdout)
                    self.assertIn("engram_config={cpu_offload:false}", on.stdout)
                    self.assertEqual(on.stdout.replace("PLE_CPU=1", "PLE_CPU=0"), off.stdout)
            bad = render(BOARD="m890p", PAIR_ROLE=role, DRY_RUN_LAYERS="support qsa operators", PLE_CPU="1")
            self.assertIn("CPU PLE requires the memory patch", bad.stderr)
            self.assertNotEqual(bad.returncode, 0)
            invalid = render(BOARD="m890p", PAIR_ROLE=role, DRY_RUN_LAYERS="support memory", PLE_CPU="2")
            self.assertNotEqual(invalid.returncode, 0)

    def test_two_node_limits(self):
        for opts in (dict(BATCH="2"), dict(PLE_CPU="1"), dict(BAND="128k", M890_SP="4"),
                     dict(CHANNELS="9"), dict(PAIR_RUN_ID="../old"), dict(M890_ROLLOUT="invalid")):
            self.assertNotEqual(render(BOARD="m890p", PAIR_ROLE="head", **opts).returncode, 0)

    def test_invalid_options(self):
        for options in (
            dict(BAND="128k"),
            dict(BOARD="unknown"),
            dict(BAND="64k", BATCH="16"),
            dict(PLE_CPU="1", BOARD="810e"),
            dict(STEPS="0"),
        ):
            with self.subTest(options=options):
                self.assertNotEqual(render(**options).returncode, 0)

    def test_layers(self):
        for memory, qsa, operators in product((0, 1), repeat=3):
            layers = "support" + " memory" * memory + " qsa" * qsa + " operators" * operators
            with self.subTest(layers=layers):
                result = render(BOARD="m890p", BATCH="2", DRY_RUN_LAYERS=layers)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(f"MEMORY={memory} QSA={qsa} OPERATORS={operators} DEEPEP=0", result.stdout)
                self.assertIn("veomni.optimizer_offload=False", result.stdout)
                self.assertEqual("state_offload:cpu" in result.stdout, not memory)
                self.assertIn(f"SP={4 if memory else 8} EP=8", result.stdout)
                self.assertIn(f"PLE_CPU={memory}", result.stdout)
                self.assertIn(f"BIND_CPU={'auto' if operators else '0'}", result.stdout)
                forced = render(DRY_RUN_LAYERS=layers, DEEPEP="1")
                self.assertNotEqual(forced.returncode, 0)
                self.assertIn("no DeepEP option", forced.stderr)
                required = render(DRY_RUN_LAYERS=layers, BIND_CPU="1")
                self.assertEqual(required.returncode == 0, bool(operators))
                disabled = render(DRY_RUN_LAYERS=layers, BIND_CPU="0")
                self.assertEqual(disabled.returncode, 0, disabled.stderr)
                self.assertIn("BIND_CPU=0", disabled.stdout)

    def test_m890_32k_native_adam(self):
        options = dict(BOARD="m890p", BAND="32k", BATCH="2", STEPS="3")
        base = render(**options, DRY_RUN_LAYERS="support")
        self.assertEqual(base.returncode, 0, base.stderr)
        self.assertIn("state_offload_device_memory_fraction:0.45", base.stdout)
        self.assertIn("veomni.param_offload=False", base.stdout)
        self.assertIn("ppo_max_token_len_per_gpu=4096", base.stdout)
        self.assertIn("trainer.total_training_steps=3", base.stdout)
        match = render(**options, DRY_RUN_LAYERS="support memory", M890_SP="8")
        self.assertEqual(match.returncode, 0, match.stderr)
        self.assertIn("ppo_max_token_len_per_gpu=4096", match.stdout)
        self.assertNotIn("state_offload:cpu", match.stdout)
        self.assertNotEqual(render(**options, M890_SP="16").returncode, 0)
        for board, band in (("810e", "32k"), ("810e", "64k"), ("m890p", "64k")):
            other = render(BOARD=board, BAND=band, DRY_RUN_LAYERS="support")
            self.assertEqual(other.returncode, 0, other.stderr)
            self.assertNotIn("state_offload:cpu", other.stdout)
            self.assertNotIn("veomni.optimizer_offload=False", other.stdout)

    def test_independent_operator_patches(self):
        patches = sorted((ROOT / "dockers/patches").glob("qwen38-golongrl-*.patch"))
        self.assertEqual(len(patches), 4)
        for path in patches:
            text = path.read_text()
            self.assertNotIn("VEOMNI_PPU_PERMUTE_BWD", text)
            self.assertNotIn("veomni/distributed/moe/", text)
            self.assertNotIn("VEOMNI_PPU_DEEPEP", text)
            self.assertNotIn("deep_route", text)
            self.assertNotIn("linear_cross_entropy", text)
            for name in ("ppu_affinity.py", "bind_local_worker", "VERL_PPU_BIND_LAYOUT"):
                self.assertEqual(name in text, "04-operators" in path.name)
            for name in ("ppu_selected_gqa.py", "VEOMNI_PPU_QSA_SELECTED_GQA"):
                self.assertEqual(name in text, "03-qsa" in path.name)
            if "03-qsa" in path.name:
                files = re.findall(r"^diff --git a/(\S+)", text, re.M)
                self.assertEqual(len(files), 2)
                self.assertTrue(all(p.startswith("veomni/ops/kernels/qsa_attention/") for p in files))
        self.assertNotEqual(render(BIND_CPU="invalid").returncode, 0)

    @patch.object(preflight.time, "sleep")
    @patch.object(preflight.subprocess, "check_output")
    @patch.object(preflight, "check_idle")
    @patch.object(preflight, "topology_matches", return_value=True)
    def test_affinity_without_swap(self, topology, _idle, _snapshot, _sleep):
        with patch.dict(os.environ, BIND_CPU="auto"):
            self.assertEqual(preflight.preflight("m890p", False, False), "off")
            topology.assert_not_called()
            self.assertEqual(preflight.preflight("m890p", False, True), "m890p")
        with patch.dict(os.environ, BIND_CPU="1"):
            with self.assertRaisesRegex(SystemExit, "patch 04"):
                preflight.preflight("m890p", False, False)
            topology.return_value = False
            with self.assertRaisesRegex(SystemExit, "topology"):
                preflight.preflight("m890p", False, True)

    def test_idle_guard(self):
        for board, count, name in (("810e", 16, "PPU-ZW810E"), ("m890p", 8, "ZW-M890P")):
            table = "".join(f"| {card}  {name} |\n| 0MiB / 98304MiB | 0% |\n" for card in range(count))
            idle = table + "No running processes found"
            preflight.check_idle(idle, board)
            for bad in (
                table,
                idle.replace("0MiB", "128MiB", 1),
                idle.replace("0%", "5%", 1),
                idle.replace(name, "unknown", 1),
            ):
                with self.assertRaises(SystemExit):
                    preflight.check_idle(bad, board)

    def test_shell_syntax(self):
        for script in RECIPE.glob("*.sh"):
            subprocess.run(["bash", "-n", str(script)], check=True)

    def test_reward_tag_check(self):
        support = ROOT / "dockers/patches/qwen38-golongrl-01-support.patch"
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["git", "apply", "--whitespace=error", "--include=verl/utils/reward_score/golongrl/*",
                            str(support)], cwd=tmp, check=True)
            source = Path(tmp) / "verl/utils/reward_score/golongrl/__init__.py"
            spec = importlib.util.spec_from_file_location("golongrl", source)
            reward = importlib.util.module_from_spec(spec)
            with patch.dict("sys.modules", {"golongrl": reward}):
                spec.loader.exec_module(reward)
                for prefix, expected in (("<think>x</think>", 1), ("x</think>", 1), ("", 0),
                                         ("<think>", 0), ("</think></think>", 0), ("<think><think></think>", 0)):
                    with self.subTest(prefix=prefix):
                        self.assertEqual(reward.compute_score("EM", prefix + "42", "42"), expected)
                        answer = prefix + "The correct answer is (A)"
                        self.assertEqual(reward.compute_score("selection", answer, "A"), expected)
                self.assertEqual(reward.compute_score("EM", "</think>41", "42"), 0)

    def test_missing_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = subprocess.run(
                ["bash", str(RECIPE / "prepare_weights.sh")],
                env={"PATH": os.environ["PATH"], "HF_MODEL_PATH": tmp},
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(run.returncode, 0)
            self.assertIn("HF_MODEL_PATH", run.stderr)
