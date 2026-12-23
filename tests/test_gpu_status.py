"""Tests for the choice of the PyTorch build, and the message about GPU use at startup."""

import contextlib
import io
import runpy
import subprocess
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from transcribe.stt import nvidia_gpu
from transcribe.stt import gpu


class TestGpuStatus(unittest.TestCase):
    def status(self, available, cuda_build, gpu_present, is_rtx_50=False):
        output = io.StringIO()
        with patch.object(torch.cuda, "is_available", return_value=available), \
                patch.object(torch.version, "cuda", cuda_build), \
                patch.object(gpu.nvidia_gpu, "is_present", return_value=gpu_present), \
                patch.object(gpu.nvidia_gpu, "needs_cuda_packages", return_value=is_rtx_50), \
                contextlib.redirect_stdout(output):
            gpu.print_gpu_status()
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

    def test_rtx_50_series(self):
        text = self.status(False, None, True, is_rtx_50=True)
        self.assertIn("-stt faster-whisper", text)
        self.assertNotIn("setup.bat", text)     # it would install the same again

    def test_driver_problem(self):
        self.assertIn("Check the NVIDIA driver", self.status(False, "12.6", True))


class TestPytorchBuild(unittest.TestCase):
    def build(self, *gpus, returncode=0, knows_capability=True):
        """The build for GPUs with these compute capabilities. Checks what setup.bat reads, too."""
        def run(command, **_):
            if "--query-gpu=name" in command:
                output, code = "NVIDIA GeForce\n" * len(gpus), returncode
            elif knows_capability:
                output, code = "".join(f"{gpu}\n" for gpu in gpus), returncode
            else:
                output, code = 'Field "compute_cap" is not a valid field to query.\n', 2
            return SimpleNamespace(returncode=code, stdout=output or "No devices were found\n")

        output = io.StringIO()
        with patch.object(subprocess, "run", side_effect=run), contextlib.redirect_stdout(output):
            build = nvidia_gpu.pytorch_build()
            runpy.run_path(nvidia_gpu.__file__, run_name="__main__")
        printed_build, version, *self.packages = output.getvalue().split()
        self.assertEqual(printed_build, build)
        # Earlier versions have the vulnerability CVE-2025-3000.
        self.assertGreaterEqual(tuple(map(int, version.split("."))), (2, 13))
        return build

    def test_most_nvidia_cards(self):
        self.assertEqual(self.build("6.1"), "cu126")
        self.assertEqual(self.build("7.5"), "cu126")
        self.assertEqual(self.build("8.9"), "cu126")
        self.assertEqual(self.packages, [])

    def test_rtx_50_series_gets_the_cuda_libraries_without_an_old_pytorch(self):
        for gpus in (("12.0",), ("7.5", "12.0")):
            with self.subTest(gpus=gpus):
                self.assertEqual(self.build(*gpus), "cpu")
                self.assertEqual([package.split("==")[0] for package in self.packages],
                                 ["nvidia-cublas-cu12", "nvidia-cudnn-cu12", "nvidia-cuda-runtime-cu12"])

    def test_driver_that_does_not_report_the_capability(self):
        self.assertEqual(self.build("7.5", knows_capability=False), "cu126")

    def test_nvidia_smi_without_a_gpu(self):
        self.assertEqual(self.build(returncode=6), "cpu")       # "No devices were found"
        self.assertEqual(self.build("7.5", returncode=9), "cpu")        # driver does not work
        self.assertEqual(self.packages, [])

    def test_no_nvidia_smi_or_no_answer(self):
        for error in (FileNotFoundError(), subprocess.TimeoutExpired("nvidia-smi", 20)):
            with patch.object(nvidia_gpu.subprocess, "run", side_effect=error):
                self.assertEqual(nvidia_gpu.pytorch_build(), "cpu")


if __name__ == "__main__":
    unittest.main()
