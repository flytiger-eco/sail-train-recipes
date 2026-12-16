"""Exercise launch argument construction without initializing the runtime."""

import json
import os
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "best_practice"
    / "qwen4"
    / "tune_35b_a3b.sh"
)


class TestQwen4Recipe(unittest.TestCase):
    def launch(self, **options):
        return subprocess.run(
            ["bash", str(SCRIPT)],
            env={"PATH": os.environ["PATH"], "TUNE_DRY_RUN": "1", **options},
            text=True,
            capture_output=True,
        )

    def command(self, **options):
        result = self.launch(**options)
        self.assertEqual(result.returncode, 0, result.stderr)
        args = shlex.split(result.stdout.split("TUNE_DRY_RUN_CMD:", 1)[1])
        flags = [arg for arg in args if arg.startswith("--")]
        self.assertEqual(len(set(flags)), len(flags), "Duplicate option in launch command")
        return args

    def test_35b_shape(self):
        args = self.command()
        for flag, expected in {
            "--hybrid-layer-pattern": "GEGEGEQE" * 10,
            "--num-experts": "256",
            "--moe-router-topk": "8",
            "--mtp-num-layers": "0",
            "--seq-length": "4096",
            "--micro-batch-size": "1",
            "--global-batch-size": "512",
            "--expert-model-parallel-size": "8",
            "--moe-megakernel-backend": "te_ppu_rtc",
            "--cross-entropy-fusion-impl": "tiled",
        }.items():
            self.assertEqual(args[args.index(flag) + 1], expected, flag)
        self.assertIn("--bf16", args)
        self.assertIn("--standalone", args)
        self.assertIn("--engram-cpu-offload", args)

    def test_parallel_layout(self):
        args = self.command(NNODES="2", NODE_RANK="1", MASTER_ADDR="rank0")
        self.assertNotIn("--standalone", args)
        for flag, value in {
            "--nnodes": "2", "--node-rank": "1", "--master-addr": "rank0",
            "--expert-model-parallel-size": "16", "--global-batch-size": "512",
            "--moe-flex-dispatcher-backend": "deepep", "--moe-flex-dispatcher-num-sms": "36",
        }.items():
            self.assertEqual(args[args.index(flag) + 1], value, flag)
        args = self.command(MOE_BACKEND="deepep", TP="2", CE_IMPL="native", GA="3", MBS="2")
        self.assertIn("--sequence-parallel", args)
        self.assertEqual(args[args.index("--global-batch-size") + 1], "24")

    def test_8k_deepep_memory_settings(self):
        dual = dict(NNODES="2", NODE_RANK="0", MASTER_ADDR="rank0")
        args = self.command(**dual, SEQ_LEN="8192")
        for flag, expected in {
            "--recompute-granularity": "full",
            "--recompute-method": "block",
            "--recompute-num-layers": "12",
            "--qsa-indexer-loss-chunk": "1024",
            "--global-batch-size": "512",
            "--expert-model-parallel-size": "16",
            "--moe-flex-dispatcher-backend": "deepep",
        }.items():
            self.assertEqual(args[args.index(flag) + 1], expected, flag)
        self.assertNotIn("--no-gradient-accumulation-fusion", args)

        for options in (
            {}, dual, {"SEQ_LEN": "8192"},
            dict(dual, SEQ_LEN="8192", MOE_BACKEND="megamoe", EP="8"),
            dict(dual, SEQ_LEN="8192", EP="8"),
        ):
            with self.subTest(options=options):
                args = self.command(**options)
                self.assertNotIn("--recompute-granularity", args)
                self.assertNotIn("--qsa-indexer-loss-chunk", args)

    def test_triton_backend_name(self):
        for options in ({}, {"QSA_BACKEND": "triton"}):
            with self.subTest(options=options):
                result = self.launch(**options)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("QSA_BACKEND=triton ", result.stdout)
                self.assertIn("--qsa-use-sparse-attention", result.stdout)

    def test_backend_isolation(self):
        mega = self.command(FUSE_WGRAD="1", GDN_SPLIT_GEMM="1")
        self.assertIn("--gdn-split-gemm", mega)
        options = json.loads(mega[mega.index("--moe-megakernel-backend-config") + 1])
        self.assertIs(options["fuse_wgrad_accumulation"], True)
        self.assertIn("--accumulate-allreduce-grads-in-fp32", mega)
        self.assertNotIn("--moe-flex-dispatcher-backend", mega)
        self.assertNotIn("--moe-token-dispatcher-type", mega)
        args = self.command(MOE_BACKEND="deepep")
        self.assertNotIn("--moe-megakernel-backend", args)
        self.assertEqual(args[args.index("--moe-token-dispatcher-type") + 1], "flex")
        self.assertEqual(args[args.index("--moe-flex-dispatcher-backend") + 1], "deepep")

    def test_real_dataset_has_no_mock_flags(self):
        args = self.command(
            BENCH_MODE="0", DATA_PATH="/tmp/input shard", TOKENIZER_MODEL="tokenizer"
        )
        self.assertEqual(args[args.index("--data-path") + 1], "/tmp/input shard")
        self.assertNotIn("--mock-data", args)
        self.assertNotIn("--moe-router-force-load-balancing", args)
        self.assertIn("--mock-data", self.command())
        args = self.command(ENGRAM_LOOKUP="trainable")
        self.assertIn("--no-engram-cpu-offload", args)
        self.assertNotIn("--engram-cpu-offload", args)

    def test_invalid_combinations_fail_before_launch(self):
        for options in (
            {"BENCH_MODE": "0"},
            {"DATA_PATH": "unused"},
            {"BENCH_MODE": "bad"},
            {"MOE_BACKEND": "deepep", "FUSE_WGRAD": "1"},
            {"FUSE_WGRAD": "yes"},
            {"GDN_SPLIT_GEMM": "yes"},
            {"MOE_BACKEND": "alltoall"},
            {"ENGRAM_LOOKUP": "unknown"},
            {"ITERS": "0"},
            {"NNODES": "2", "NODE_RANK": "1"},
            {"NNODES": "2", "MASTER_ADDR": "rank0"},
            {"NODE_RANK": "1"},
            {"GA": "0"},
            {"EP": "3"},
            {"TP": "2", "CE_IMPL": "native"},
            {"PP": "3"},
            {"QSA_BACKEND": "unknown"},
            {"CE_IMPL": "unknown"},
            {"MOE_BACKEND": "unknown"},
        ):
            with self.subTest(options=options):
                result = self.launch(**options)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("TUNE_DRY_RUN_CMD", result.stdout)

    def test_launch_checks_and_exit_status(self):
        # Stand in for torchrun so the non-dry-run branch cannot start workers.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pretrain_hybrid.py").touch()
            python = root / "python"
            python.write_text('#!/bin/sh\necho "$MCORE_QSA_SPARSE_BACKEND $NVTE_MOE_EP8_FUSED"\nexit 17\n')
            python.chmod(0o755)
            options = dict(
                TUNE_DRY_RUN="0",
                PATH=tmp + os.pathsep + os.environ["PATH"],
                MEGATRON_LM_PATH=tmp,
                OUTPUT_DIR=str(root / "training logs"),
            )
            kernels = root / "megatron/core/ops/attention/qsa/kernels"
            kernels.mkdir(parents=True)
            kernel = kernels / "block_sparse_attention.py"
            kernel.write_text("last_tile = block_last.long().clamp(min=0, max=limit) // bk")
            self.assertIn("Missing Triton QSA", self.launch(**options).stderr)
            (kernels / "adapter.py").touch()
            self.assertIn("tile-index", self.launch(**options).stderr)
            kernel.write_text("last_tile = (block_last.long() // bk).clamp(min=0, max=limit)")
            self.assertEqual(self.launch(QSA_BACKEND="triton", **options).returncode, 17)
            result = self.launch(**options)
            self.assertEqual(result.returncode, 17, result.stderr)
            self.assertIn("triton 1", result.stdout)
            log = next(root.rglob("train_node0.log"))
            self.assertEqual(log.read_text(), "triton 1\n")

    def test_flash_backends(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pretrain_hybrid.py").touch()
            kernels = root / "megatron/core/ops/attention/qsa/kernels"
            kernels.mkdir(parents=True)
            (kernels / "adapter.py").touch()
            (kernels / "block_sparse_attention.py").touch()
            python = root / "python"
            python.write_text('#!/bin/sh\necho "${MCORE_QSA_SPARSE_BACKEND-unset} $*"\n')
            python.chmod(0o755)
            env = dict(
                PATH=tmp + os.pathsep + os.environ["PATH"],
                MEGATRON_LM_PATH=tmp,
                MASTER_ADDR="rank0",
                LOG_DIR=tmp,
                MCORE_QSA_SPARSE_BACKEND="stale",
            )
            for name in ("proxy_1n8gpu", "full_64gpu"):
                script = SCRIPT.with_name(f"tune_qwen38_next_flash_{name}.sh")
                for backend in (None, "triton", "ppu_fa3", "dense", "unknown"):
                    with self.subTest(script=name, backend=backend):
                        options = {} if backend is None else {"QSA_BACKEND": backend}
                        run = subprocess.run(
                            ["bash", str(script)], env={**env, **options}, cwd=tmp,
                            text=True, capture_output=True,
                        )
                        if backend == "unknown":
                            self.assertEqual(run.returncode, 2)
                            self.assertIn("QSA_BACKEND", run.stderr)
                            continue
                        self.assertEqual(run.returncode, 0, run.stderr)
                        expected = "unset" if backend == "dense" else backend or "triton"
                        args = run.stdout.split()
                        self.assertEqual(args[0], expected)
                        self.assertEqual("--qsa-use-sparse-attention" in args, backend != "dense")
                        self.assertEqual(args[args.index("--qsa-indexer-loss-impl") + 1], "layout")
