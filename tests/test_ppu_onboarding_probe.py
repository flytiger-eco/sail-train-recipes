"""Check device selection and failure reporting without importing real PyTorch."""

from contextlib import redirect_stderr, redirect_stdout
import importlib.util
from io import StringIO
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch


SCRIPT = (Path(__file__).resolve().parents[1] / "skills" / "ppu-model-onboarding"
          / "scripts" / "probe_torch.py")
SPEC = importlib.util.spec_from_file_location("probe_torch", SCRIPT)
PROBE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROBE)


class DeviceProbeTests(unittest.TestCase):
    def setUp(self):
        self.torch = MagicMock()
        self.torch.__version__ = "test"
        self.torch.cuda.is_available.return_value = True
        self.torch.cuda.device_count.return_value = 2
        self.torch.cuda.get_device_name.return_value = "simulated"
        self.torch.device.return_value = "cuda:1"
        self.torch.bfloat16 = "bf16"
        self.left = self.torch.ones.return_value
        self.right = self.torch.ones_like.return_value
        self.product = self.left.__matmul__.return_value
        for value in (self.product, self.left.grad, self.right.grad):
            value.device = "cuda:1"
            value.dtype = "bf16"
            value.tolist.return_value = [[2, 2], [2, 2]]

    def run_probe(self, expected_code, *extra):
        out, err = StringIO(), StringIO()
        with patch.dict(sys.modules, {"torch": self.torch}), patch.object(
                sys, "argv", [str(SCRIPT), "--device-index", "1", "--dtype", "bf16", *extra]):
            with redirect_stdout(out), redirect_stderr(err):
                self.assertEqual(PROBE.main(), expected_code, err.getvalue())
        if expected_code:
            self.assertEqual(out.getvalue(), "")
            return err.getvalue()
        return json.loads(out.getvalue())

    def test_bound_device_and_synchronized_backward(self):
        result = self.run_probe(0)
        self.assertEqual(result["device_name"], "simulated")
        self.assertEqual(result["device_index"], 1)
        self.assertEqual(result["scope"], "torch_matmul_backward")
        self.torch.device.assert_called_once_with("cuda", 1)
        self.torch.ones.assert_called_once_with((2, 2), device="cuda:1", dtype="bf16",
                                                requires_grad=True)
        self.torch.ones_like.assert_called_once_with(self.left, requires_grad=True)
        self.left.__matmul__.assert_called_once_with(self.right)
        self.product.sum.return_value.backward.assert_called_once_with()
        self.torch.cuda.synchronize.assert_called_once_with(1)

    def test_missing_or_out_of_range_device_stops_before_allocation(self):
        self.torch.cuda.is_available.return_value = False
        self.assertIn("unavailable", self.run_probe(1))
        self.torch.cuda.is_available.return_value = True
        self.torch.cuda.device_count.return_value = 1
        self.assertIn("unavailable", self.run_probe(1))
        self.torch.ones.assert_not_called()

    @unittest.skipUnless(PROBE.os.name == "posix", "POSIX user database")
    def test_unmapped_user_stops_before_native_device_discovery(self):
        with patch("pwd.getpwuid", side_effect=KeyError("unknown")):
            self.assertIn("unmapped process UID", self.run_probe(1))
        self.torch.cuda.is_available.assert_not_called()

    def test_cpu_fallback_or_wrong_dtype_cannot_pass(self):
        self.product.device = "cpu"
        self.assertIn("product", self.run_probe(1))
        self.product.device = "cuda:1"
        self.left.grad.dtype = "fp32"
        self.assertIn("left.grad", self.run_probe(1))

    def test_hostname_check_is_optional_and_precedes_device_init(self):
        with patch.object(PROBE.socket, "getaddrinfo", side_effect=OSError("lookup failed")):
            self.assertIn("rendezvous", self.run_probe(1, "--check-hostname"))
            self.torch.cuda.is_available.assert_not_called()
            self.assertNotIn("hostname_lookup", self.run_probe(0))
        with patch.object(PROBE.socket, "getaddrinfo", return_value=[object()]):
            self.assertEqual(self.run_probe(0, "--check-hostname")["hostname_lookup"], "resolved")

    def test_wrong_output_or_gradient_cannot_pass(self):
        for name, value in (("product", self.product), ("left.grad", self.left.grad),
                            ("right.grad", self.right.grad)):
            with self.subTest(name=name):
                value.tolist.return_value = [[2, 2], [2, 0]]
                self.assertIn(name, self.run_probe(1))
                value.tolist.return_value = [[2, 2], [2, 2]]

    def test_async_failure_cannot_pass(self):
        self.torch.cuda.synchronize.side_effect = RuntimeError("device fault")
        self.assertIn("device fault", self.run_probe(1))
