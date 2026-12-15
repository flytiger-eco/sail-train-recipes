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
            miles = (
                root / "megatron/core/transformer/experimental_attention_variant/ops"
                / "miles_qsa_block_sparse_attn.py"
            )
            miles.parent.mkdir(parents=True)
            python = root / "python"
            python.write_text('#!/bin/sh\necho "$MCORE_QSA_SPARSE_BACKEND $NVTE_MOE_EP8_FUSED"\nexit 17\n')
            python.chmod(0o755)
            options = dict(
                TUNE_DRY_RUN="0",
                PATH=tmp + os.pathsep + os.environ["PATH"],
                MEGATRON_LM_PATH=tmp,
                OUTPUT_DIR=str(root / "training logs"),
            )
            miles.write_text("first_tile = block_first.long().clamp(min=0, max=limit) // bk")
            self.assertIn("tile-index", self.launch(**options).stderr)
            miles.write_text("first_tile = (block_first.long() // bk).clamp(min=0, max=limit)")
            self.assertIn("QSA v2", self.launch(QSA_BACKEND="miles_triton_v2", **options).stderr)
            kernels = root / "megatron/core/ops/attention/qsa/kernels"
            kernels.mkdir(parents=True)
            moved = kernels / "block_sparse_attention.py"
            moved.write_text("last_tile = block_last.long().clamp(min=0, max=limit) // bk")
            self.assertIn("tile-index", self.launch(**options).stderr)
            moved.write_text(miles.read_text())
            (kernels / "forward.py").touch()
            self.assertEqual(self.launch(QSA_BACKEND="miles_triton_v2", **options).returncode, 17)
            result = self.launch(**options)
            self.assertEqual(result.returncode, 17, result.stderr)
            self.assertIn("miles_triton 1", result.stdout)
            log = next(root.rglob("train_node0.log"))
            self.assertEqual(log.read_text(), "miles_triton 1\n")
