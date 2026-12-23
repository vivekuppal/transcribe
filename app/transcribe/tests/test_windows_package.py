"""Tests for the Windows package. They do not build it."""

import importlib.util
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from sdk import transcriber_models as tm
from tsutils import utilities

BUILD_FOLDER = Path(__file__).resolve().parents[3] / "build"


def load_build_script():
    spec = importlib.util.spec_from_file_location("build_script", BUILD_FOLDER / "build.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestFoldersInThePackage(unittest.TestCase):
    def test_package_folder(self):
        self.assertIsNone(utilities.get_package_folder())
        program = os.path.join("C:", "Transcribe", "transcribe.exe")
        with patch.object(sys, "frozen", True, create=True), patch.object(sys, "executable", program):
            self.assertEqual(utilities.get_package_folder(), os.path.dirname(program))

    def test_gpu_libraries_and_whisper_cpp_are_in_the_package_folder(self):
        with patch.object(utilities, "get_package_folder", return_value="package"), \
                patch.object(tm.subprocess, "call", return_value=1) as call, patch("builtins.print"), \
                patch("builtins.open"):
            self.assertEqual(tm.pytorch_library_folder(), os.path.join("package", "gpu"))
            model = tm.WhisperCPPSTTModel.__new__(tm.WhisperCPPSTTModel)
            model.model_filename, model.lang = "model.bin", "en"
            model.get_transcription("missing.wav")
        self.assertEqual(call.call_args.args[0][0], os.path.join("package", "bin", "main.exe"))

    def test_missing_whisper_is_explained(self):
        with patch.dict(sys.modules, {"whisper": None}), self.assertRaisesRegex(RuntimeError, "-stt faster-whisper"):
            tm.WhisperSTTModel({})


class TestBuildScript(unittest.TestCase):
    def setUp(self):
        self.build = load_build_script()
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name) / "transcribe"
        self.folder.mkdir()
        (self.folder / "transcribe.exe").write_bytes(b"program")
        self.target = Path(temporary.name) / "package.zip"

    def test_settings_of_this_computer_are_not_used(self):
        (self.folder / "override.yaml").write_text("OpenAI: {api_key: secret}", encoding="utf-8")
        with patch.object(self.build, "git", return_value=b"committed settings") as git:
            self.build.add_files(self.folder, "abc1234")
        self.assertEqual((self.folder / "override.yaml").read_bytes(), b"")
        self.assertEqual((self.folder / "parameters.yaml").read_bytes(), b"committed settings")
        git.assert_called_once_with("show", "HEAD:app/transcribe/parameters.yaml")

    def test_package_has_an_empty_override_yaml_and_the_gpu_libraries(self):
        (self.folder / "override.yaml").write_bytes(b"")
        library = self.folder.parent / "cublas64_12.dll"
        library.write_bytes(b"library")
        with patch("builtins.print"):
            self.build.write_zip(self.target, self.folder, [library])
        with zipfile.ZipFile(self.target) as package:
            self.assertEqual(sorted(package.namelist()), ["transcribe/gpu/cublas64_12.dll", "transcribe/override.yaml",
                                                          "transcribe/transcribe.exe"])
            self.assertEqual(package.read("transcribe/override.yaml"), b"")

    def test_package_with_private_files_is_not_kept(self):
        for name, content in (("override.yaml", b"OpenAI: {api_key: secret}"), ("uid.lock", b"id"),
                              ("_internal/override.yaml", b"")):
            with self.subTest(name=name):
                (self.folder / "override.yaml").write_bytes(b"")
                path = self.folder / name
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(content)
                with self.assertRaises(SystemExit):
                    self.build.write_zip(self.target, self.folder, [])
                self.assertFalse(self.target.exists())
                path.unlink()


if __name__ == "__main__":
    unittest.main()
