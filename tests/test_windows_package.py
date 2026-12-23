"""Tests for the Windows package. They do not build it."""

import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from transcribe.version import VERSION
from transcribe.stt import nvidia_gpu
from transcribe.stt import gpu, whisper_cpp
from transcribe.stt.whisper_local import WhisperSTTModel
from transcribe.common import utilities

BUILD_FOLDER = Path(__file__).resolve().parents[1] / "build"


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
                patch.object(whisper_cpp.subprocess, "call", return_value=1) as call, patch("builtins.print"), \
                patch("builtins.open"):
            self.assertEqual(gpu.cuda_library_folders(), [os.path.join("package", "gpu")])
            model = whisper_cpp.WhisperCPPSTTModel.__new__(whisper_cpp.WhisperCPPSTTModel)
            model.model_filename, model.lang = "model.bin", "en"
            model.get_transcription("missing.wav")
        self.assertEqual(call.call_args.args[0][0], os.path.join("package", "bin", "main.exe"))

    def test_missing_whisper_is_explained(self):
        with patch.dict(sys.modules, {"whisper": None}), self.assertRaisesRegex(RuntimeError, "-stt faster-whisper"):
            WhisperSTTModel({})


class TestSettingsOfThePackage(unittest.TestCase):
    # Runs main() like transcribe.exe. The settings are read again, as if no import had read them.
    PROGRAM = """
import sys
sys.frozen, sys.executable, sys.argv = True, sys.argv[1] + "/transcribe.exe", ["transcribe.exe"]
from transcribe.common import utilities
from transcribe.config import configuration
utilities.get_data_path = lambda *_, **__: sys.executable + ".data/"
import transcribe.main as program
configuration.Config._instance = None
program.create_app_runtime = lambda: None
program.handle_batch_tasks = lambda args, config: print("engine", config["General"]["stt"]) or True
program.main()
"""

    def test_settings_come_from_the_package_folder_and_not_from_the_current_one(self):
        repository = BUILD_FOLDER.parent
        parameters = (repository / "src" / "transcribe" / "config" / "parameters.yaml").read_text(encoding="utf-8")
        for has_other_settings in (False, True):
            with self.subTest(has_other_settings=has_other_settings), tempfile.TemporaryDirectory() as temporary:
                package, current = Path(temporary) / "package", Path(temporary) / "current"
                package.mkdir()
                current.mkdir()
                (package / "parameters.yaml").write_text(parameters, encoding="utf-8")
                (package / "override.yaml").write_text("General: {stt: deepgram}", encoding="utf-8")
                if has_other_settings:
                    (current / "parameters.yaml").write_text(parameters, encoding="utf-8")
                    (current / "override.yaml").write_text("General: {stt: whisper.cpp}", encoding="utf-8")
                result = subprocess.run([sys.executable, "-W", "ignore", "-c", self.PROGRAM, str(package)],
                                        cwd=current, env={**os.environ, "PYTHONPATH": str(repository / "src")},
                                        capture_output=True, text=True, timeout=60, check=False)
                self.assertIn("engine deepgram", result.stdout, result.stderr)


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
        self.assertEqual((self.folder / "version.txt").read_text(encoding="utf-8"), "abc1234")
        self.assertIn(f"Transcribe {VERSION} (abc1234)", (self.folder / "README.txt").read_text(encoding="utf-8"))
        self.assertEqual((self.folder / "override.yaml").read_bytes(), b"")
        self.assertEqual((self.folder / "parameters.yaml").read_bytes(), b"committed settings")
        git.assert_called_once_with("show", "HEAD:src/transcribe/config/parameters.yaml")

    def test_whisper_cpp_of_the_user_is_not_in_the_package(self):
        source = self.folder.parent / "bin"
        (source / "Release").mkdir(parents=True)
        for name in ("main.exe", "Release/whisper-server.exe"):
            (source / name).touch()
        copy = shutil.copytree
        with patch.object(self.build, "git", return_value=b""), patch.object(
                self.build.shutil, "copytree", side_effect=lambda _, *others, **options: copy(source, *others, **options)):
            self.build.add_files(self.folder, "abc1234")
        self.assertEqual([path.name for path in (self.folder / "bin").iterdir()], ["main.exe"])

    def test_package_has_the_licenses(self):
        with patch.object(self.build, "git", return_value=b""):
            self.build.add_files(self.folder, "abc1234")
        self.build.write_zip(self.target, self.folder, [])
        with zipfile.ZipFile(self.target) as package:
            self.assertIn(b"MIT License", package.read("transcribe/LICENSE.txt"))
            license_text = package.read("transcribe/licenses/SpeechRecognition.txt")
        self.assertIn(b"Anthony Zhang", license_text)
        self.assertIn(b"Redistributions in binary form", license_text)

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
                self.target.write_bytes(b"older package")
                with self.assertRaises(SystemExit), patch.object(self.build.zipfile, "ZipFile") as archive:
                    self.build.write_zip(self.target, self.folder, [])
                archive.assert_not_called()     # nothing private is written, not even for a moment
                self.assert_no_package()
                path.unlink()

    def test_gpu_libraries_are_downloaded_once(self):
        tools = self.folder.parent / "tools"
        names = list(self.build.GPU_LIBRARIES)

        def download(command, **_):
            wheels = Path(command[command.index("--dest") + 1])
            for number, name in enumerate(names):
                with zipfile.ZipFile(wheels / f"nvidia_{number}.whl", "w") as wheel:
                    wheel.writestr(f"nvidia/part/bin/{name}", name)
                    wheel.writestr("nvidia/part/bin/other.dll", "not needed")

        with patch.object(self.build, "TOOLS", tools), patch("builtins.print"), \
                patch.object(self.build.subprocess, "run", side_effect=download) as run:
            missing = names.pop()
            with self.assertRaisesRegex(SystemExit, missing):
                self.build.get_gpu_libraries()
            self.assertEqual(list(tools.iterdir()), [])

            names.append(missing)
            run.reset_mock()
            for _ in range(2):
                libraries = self.build.get_gpu_libraries()
            run.assert_called_once()
        for package in nvidia_gpu.CUDA_PACKAGES:        # the same versions as in setup.bat
            self.assertIn(package, run.call_args.args[0])
        self.assertEqual([(path.name, path.read_text(encoding="utf-8")) for path in libraries],
                         [(name, name) for name in self.build.GPU_LIBRARIES])
        self.assertEqual(sorted(libraries[0].parent.iterdir()), sorted(libraries))
        self.assertEqual(list(tools.iterdir()), [libraries[0].parent])      # the packages are not kept

    def assert_no_package(self):
        self.assertEqual([path.name for path in self.target.parent.iterdir()], [self.folder.name])

    def test_packages_that_are_not_installed_do_not_stop_the_build(self):
        for is_installed in (True, False):
            with (self.subTest(is_installed=is_installed), patch.object(self.build.shutil, "copy2"),
                  patch.object(self.build.importlib.util, "find_spec",
                               side_effect=lambda name: name != "hf_xet" or is_installed or None),
                  patch.object(self.build.subprocess, "run") as run):
                self.build.build_program()
                command = run.call_args.args[0]
                self.assertIn("huggingface_hub", command)
                self.assertEqual("hf_xet" in command, is_installed)

    def test_interrupted_write_leaves_no_package(self):
        (self.folder / "override.yaml").write_bytes(b"")
        write = zipfile.ZipFile.write
        for error in (OSError(28, "No space left on device"), KeyboardInterrupt()):
            def fail_at_the_program(package, path, name, error=error):
                self.assertFalse(self.target.exists())
                write(package, path, name)
                if name.endswith("transcribe.exe"):
                    raise error

            with self.subTest(error=error), patch.object(zipfile.ZipFile, "write", fail_at_the_program):
                self.target.write_bytes(b"older package")
                with self.assertRaises(type(error)):
                    self.build.write_zip(self.target, self.folder, [])
                self.assert_no_package()

    def test_settings_that_change_during_the_write_are_not_kept(self):
        (self.folder / "override.yaml").write_bytes(b"")
        write = zipfile.ZipFile.write

        def change_and_write(package, path, name):
            (self.folder / "override.yaml").write_text("OpenAI: {api_key: secret}", encoding="utf-8")
            write(package, path, name)

        with patch.object(zipfile.ZipFile, "write", change_and_write), self.assertRaises(SystemExit):
            self.build.write_zip(self.target, self.folder, [])
        self.assert_no_package()


if __name__ == "__main__":
    unittest.main()
