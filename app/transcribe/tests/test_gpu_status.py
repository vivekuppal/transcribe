"""Tests for the choice of the PyTorch build, and the message about GPU use at startup."""

import contextlib
import io
import subprocess
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sdk import nvidia_gpu
from sdk import transcriber_models as tm


class TestGpuStatus(unittest.TestCase):
    def status(self, available, cuda_build, gpu_present):
        output = io.StringIO()
        with patch.object(torch.cuda, "is_available", return_value=available), \
                patch.object(torch.version, "cuda", cuda_build), \
                patch.object(tm.nvidia_gpu, "is_present", return_value=gpu_present), \
                contextlib.redirect_stdout(output):
            tm.print_gpu_status()
        return output.getvalue()

    def test_gpu_in_use(self):
        text = self.status(True, "12.6", True)
        self.assertIn("using GPU: True", text)
        self.assertNotIn("WARNING", text)

    def test_no_nvidia_gpu(self):
        text = self.status(False, None, False)
        self.assertIn("using GPU: False", text)
        self.assertNotIn("WARNING", text)

    def test_pytorch_without_gpu_support(self):
        self.assertIn("Run setup.bat again", self.status(False, None, True))

    def test_driver_problem(self):
        self.assertIn("Check the NVIDIA driver", self.status(False, "12.6", True))


class TestPytorchBuild(unittest.TestCase):
    def build(self, *gpus, returncode=0, knows_capability=True):
        """The build for GPUs with these compute capabilities."""
        def run(command, **_):
            if "--query-gpu=name" in command:
                output, code = "NVIDIA GeForce\n" * len(gpus), returncode
            elif knows_capability:
                output, code = "".join(f"{gpu}\n" for gpu in gpus), returncode
            else:
                output, code = 'Field "compute_cap" is not a valid field to query.\n', 2
            return SimpleNamespace(returncode=code, stdout=output or "No devices were found\n")

        with patch.object(nvidia_gpu.subprocess, "run", side_effect=run):
            return nvidia_gpu.pytorch_build()

    def test_most_nvidia_cards(self):
        self.assertEqual(self.build("6.1"), "cu126")
        self.assertEqual(self.build("7.5"), "cu126")
        self.assertEqual(self.build("8.9"), "cu126")

    def test_rtx_50_series(self):
        self.assertEqual(self.build("12.0"), "cu128")
        self.assertEqual(self.build("7.5", "12.0"), "cu128")

    def test_driver_that_does_not_report_the_capability(self):
        self.assertEqual(self.build("7.5", knows_capability=False), "cu126")

    def test_nvidia_smi_without_a_gpu(self):
        self.assertEqual(self.build(returncode=6), "cpu")       # "No devices were found"
        self.assertEqual(self.build("7.5", returncode=9), "cpu")        # driver does not work

    def test_no_nvidia_smi_or_no_answer(self):
        for error in (FileNotFoundError(), subprocess.TimeoutExpired("nvidia-smi", 20)):
            with patch.object(nvidia_gpu.subprocess, "run", side_effect=error):
                self.assertEqual(nvidia_gpu.pytorch_build(), "cpu")


if __name__ == "__main__":
    unittest.main()
