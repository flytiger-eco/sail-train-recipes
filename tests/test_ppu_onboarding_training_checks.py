"""Exercise the step observer with local stand-ins. No framework or device required."""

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

    def test_never_replace_an_active_profiler(self):
        with patch.object(sys, "getprofile", return_value=object()), patch.object(sys, "setprofile") as install:
            with self.assertRaisesRegex(RuntimeError, "profiler"):
                with observer.observe_step("megatron"):
                    pass
            install.assert_not_called()
