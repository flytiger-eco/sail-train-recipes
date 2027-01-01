"""Exercise the step observer with local stand-ins. No framework or device required."""

import hashlib
import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch


SOURCE = Path(__file__).resolve().parents[1] / "skills/ppu-model-onboarding/scripts/training_checks.py"
SPEC = importlib.util.spec_from_file_location("training_checks", SOURCE)
observer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(observer)


def train_step():
    return 1


class TrainingPathTests(unittest.TestCase):
    def test_fingerprint_comes_from_the_definition_file(self):
        self.assertEqual(observer.source_sha256(train_step), hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        with self.assertRaises(TypeError):
            observer.source_sha256(len)

    def test_parent_reads_weight_before_the_replacement_is_called(self):
        class Parent:
            lookup = None

            def forward(self, ids):
                dst = self.lookup.weight.device
                return self.other(self.lookup(ids.to(dst)), self.other.bias)

        class Wrapper:
            @property
            def weight(self):
                raise AssertionError("inspection must not materialize the table")

        check = observer.check_child_reads
        with self.assertRaisesRegex(ValueError, "weight"):
            check(Parent(), "lookup", object())
        self.assertEqual(check(Parent(), "lookup", Wrapper()), ["weight"])
        with self.assertRaisesRegex(ValueError, "direct child"):
            check(Parent(), "model.lookup", Wrapper())
        with self.assertRaisesRegex(ValueError, "direct child"):
            check(Parent(), "typo", Wrapper())

    def test_probe_sparse_lookups_by_owned_rows_not_flat_offsets(self):
        probe = observer.embedding_probe_rows
        # The untreated uniform sample misses both changed rows.
        rows = [0, 101, 101, 50000, 20000000]
        self.assertTrue(set(observer.sample_indices(20000000, 8192)).isdisjoint({1, 49900}))
        self.assertEqual(probe(rows, 100, 20000000, 5), ([1, 49900], 0))
        self.assertEqual(probe([4, 6, 4, 5], 4, 7, 2), ([0, 2], None))
        self.assertEqual(probe([8], 4, 7, 2), ([], 0))
        self.assertEqual(probe([8], 4, 4, 2), ([], None))
        for args in (([False], 1, 2, 1), ([-1], 1, 2, 1), ([], 2, 1, 1), ([], 0, 1, 0)):
            with self.assertRaises(ValueError):
                probe(*args)

    def test_preflight_stops_peers_and_preserves_the_original_failure(self):
        class Status:
            def __init__(self, values, **kwargs):
                self.value = values[0]

            def fill_(self, rank):
                self.value = rank

            def item(self):
                return self.value

        reduced = []

        def reduce(status, op):
            reduced.append(status.item())
            status.fill_(min(reduced))

        dist = types.SimpleNamespace(is_initialized=lambda: True, get_rank=lambda: 0,
                                     get_world_size=lambda: 2, all_reduce=reduce,
                                     ReduceOp=types.SimpleNamespace(MIN="min"))
        torch = types.SimpleNamespace(tensor=Status, int32="int32", distributed=dist)
        with patch.dict(sys.modules, {"torch": torch, "torch.distributed": dist}):
            with observer.distributed_preflight("cpu"):
                pass
            with self.assertRaisesRegex(RuntimeError, "rank 0") as error:
                with observer.distributed_preflight("cpu"):
                    raise SystemExit(2)
            self.assertIsInstance(error.exception.__cause__, SystemExit)
            with self.assertRaisesRegex(RuntimeError, "rank 0"):
                with observer.distributed_preflight("cpu"):
                    pass
        self.assertEqual(reduced, [2, 0, 2])

    def test_init_callback_uses_the_current_child_and_only_direct_parameters(self):
        class Module:
            def __init__(self, **params):
                self.params = params

            def named_parameters(self, *, recurse, remove_duplicate):
                if recurse or remove_duplicate:
                    raise AssertionError("unexpected traversal")
                return self.params.items()

        left, right = Module(bias=object()), Module(bias=object())
        root = Module()
        root.named_modules = lambda remove_duplicate: [
            ("", root), ("attention.left", left), ("attention.right", right)]
        resolve = observer.direct_parameter_keys(root, "layers.1")
        self.assertEqual(resolve(root), [])
        for side, module in (("left", left), ("right", right)):
            self.assertEqual(resolve(module),
                             [(f"layers.1.attention.{side}.bias", "bias", module.params["bias"])])
        with self.assertRaisesRegex(ValueError, "outside"):
            resolve(Module())
        right.params["bias"] = left.params["bias"]
        with self.assertRaisesRegex(ValueError, "shared"):
            observer.direct_parameter_keys(root)
        left.params.clear()
        with self.assertRaisesRegex(ValueError, "names changed"):
            resolve(left)

    def test_attention_mask_cannot_swap_or_expand_score_axes(self):
        shape = (2, 37, 4, 512)
        observer.check_mask_shape(shape, (1, 37, 1, 512))
        observer.check_mask_shape(shape, (1, 512))
        for wrong in [(1, 37, 512, 1), (1, *shape), (2, 37, 4, 513)]:
            with self.assertRaisesRegex(ValueError, "cannot broadcast"):
                observer.check_mask_shape(shape, wrong)

    def test_pre_capacity_routing_pairs_include_token_and_slot(self):
        ids = [[3, 1], [2, 1], [2, 3]]
        observer.check_routes(ids, 3, [2, 0], [1, 0])
        observer.check_routes(ids, 4, [], [])
        for tokens, slots in [([0, 1], [0, 2]), ([0, 0], [0, 0]), ([0, 2], [0]), ([0], [0])]:
            with self.assertRaisesRegex(ValueError, "routing mismatch"):
                observer.check_routes(ids, 3, tokens, slots)

    def test_integer_samples_never_round_up_to_tensor_length(self):
        for n in (1, 5, 64, 2**29, 2**54 + 7):
            ids = observer.sample_indices(n, 64)
            self.assertEqual(len(ids), min(n, 64))
            self.assertEqual(ids, sorted(set(ids)))
            self.assertEqual((ids[0], ids[-1]), (0, n - 1))
        self.assertEqual(observer.sample_indices(99, 1), [0])
        for args in [(0, 3), (1, 0), (True, 3), (1, 1.5)]:
            with self.assertRaises(ValueError):
                observer.sample_indices(*args)

    def test_custom_decoder_requires_layer_gradient_and_optimizer_evidence(self):
        calls = ["megatron.core.tensor_parallel.layers.forward",
                 "megatron.core.distributed.finalize_model_grads.finalize_model_grads",
                 "megatron.core.optimizer.optimizer.step"]
        self.assertTrue(observer.observed_path("megatron", calls))
        self.assertFalse(observer.observed_path("swift", calls))
        for index in range(len(calls)):
            partial = calls[:index] + calls[index + 1:]
            self.assertFalse(observer.observed_path("megatron", partial * 2))

    def test_collect_only_executed_calls_for_selected_framework(self):
        mcore = types.FunctionType(train_step.__code__, {"__name__": "megatron.training.training"})
        swift = types.FunctionType(train_step.__code__, {"__name__": "swift.megatron.trainers.base"})
        old = sys.getprofile()
        if old is not None:
            self.skipTest("this test needs an unused Python profiler slot")
        with observer.observe_step("megatron") as calls:
            train_step()
            swift()
            self.assertEqual(calls, [])
            self.assertEqual(mcore(), 1)
            mcore()
        self.assertEqual(calls, ["megatron.training.training.train_step"])
        self.assertIs(sys.getprofile(), old)
        with self.assertRaisesRegex(ValueError, "worker"):
            with observer.observe_step("swift") as calls:
                swift()
                raise ValueError("worker")
        self.assertEqual(calls, ["swift.megatron.trainers.base.train_step"])
        self.assertIs(sys.getprofile(), old)

    def test_only_a_swift_receiver_can_claim_an_inherited_transformers_step(self):
        if sys.getprofile() is not None:
            self.skipTest("requires a free Python profiler slot")

        def training_step(self):
            return 1

        inherited = types.FunctionType(training_step.__code__, {"__name__": "transformers.trainer"})
        base = type("Base", (), {"training_step": inherited})
        trainer = type("Trainer", (base,), {"__module__": "swift.trainers.trainer"})
        with observer.observe_step("swift") as calls:
            base().training_step()
            self.assertFalse(calls)
            trainer().training_step()
        self.assertEqual(calls, ["swift.trainers.trainer.Trainer.training_step"])
        self.assertTrue(observer.observed_path("swift", calls))

    def test_never_replace_an_active_profiler(self):
        with patch.object(sys, "getprofile", return_value=object()), patch.object(sys, "setprofile") as install:
            with self.assertRaisesRegex(RuntimeError, "profiler"):
                with observer.observe_step("megatron"):
                    pass
            install.assert_not_called()

    def test_swift_callback_closes_the_first_step_and_restores_on_failure(self):
        if sys.getprofile() is not None:
            self.skipTest("requires a free Python profiler slot")
        from unittest.mock import Mock

        trainer = Mock()
        control = types.SimpleNamespace(should_training_stop=False)
        module = types.SimpleNamespace(TrainerCallback=object)
        step = types.FunctionType(train_step.__code__, {"__name__": "swift.trainers.trainer"})
        with patch.dict(sys.modules, transformers=module):
            with observer.observe_swift_step(trainer) as calls:
                cb = trainer.add_callback.call_args.args[0]
                cb.on_step_begin(None, None, control)
                step()
                cb.on_step_end(None, None, control)
                self.assertIsNone(sys.getprofile())
                cb.on_step_begin(None, None, control)
                self.assertIsNone(sys.getprofile())
            self.assertEqual(calls, ["swift.trainers.trainer.train_step"])
            self.assertFalse(control.should_training_stop)
            trainer.remove_callback.assert_called_once_with(cb)
            with self.assertRaisesRegex(RuntimeError, "no complete"):
                with observer.observe_swift_step(trainer):
                    cb = trainer.add_callback.call_args.args[0]
                    cb.on_step_begin(None, None, control)
                    cb.on_step_end(None, None, control)
            self.assertTrue(control.should_training_stop)
            with self.assertRaisesRegex(ValueError, "forward"):
                with observer.observe_swift_step(trainer):
                    trainer.add_callback.call_args.args[0].on_step_begin(None, None, control)
                    raise ValueError("forward")
            self.assertIsNone(sys.getprofile())
            self.assertEqual(trainer.remove_callback.call_count, 3)
