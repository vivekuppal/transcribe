"""Tests for the message about GPU use at startup."""

import contextlib
import io
import unittest
from unittest.mock import patch

from sdk import transcriber_models as tm


class TestGpuStatus(unittest.TestCase):
    def status(self, available, cuda_build, nvidia_smi):
        output = io.StringIO()
        with patch.object(tm.torch.cuda, "is_available", return_value=available), \
                patch.object(tm.torch.version, "cuda", cuda_build), \
                patch.object(tm.shutil, "which", return_value=nvidia_smi), \
                contextlib.redirect_stdout(output):
            tm.print_gpu_status()
        return output.getvalue()

    def test_gpu_in_use(self):
        text = self.status(True, "12.6", "nvidia-smi.exe")
        self.assertIn("using GPU: True", text)
        self.assertNotIn("WARNING", text)

    def test_no_nvidia_gpu(self):
        text = self.status(False, None, None)
        self.assertIn("using GPU: False", text)
        self.assertNotIn("WARNING", text)

    def test_pytorch_without_gpu_support(self):
        self.assertIn("Run setup.bat again", self.status(False, None, "nvidia-smi.exe"))

    def test_driver_problem(self):
        self.assertIn("Update the NVIDIA driver", self.status(False, "12.6", "nvidia-smi.exe"))


if __name__ == "__main__":
    unittest.main()
