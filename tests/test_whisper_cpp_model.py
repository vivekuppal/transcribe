"""Tests for the engine that uses the server program of whisper.cpp."""

import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from transcribe.cli import batch
from transcribe.stt import whisper_cpp
from transcribe.stt.whisper_server import WhisperServer

RESULT = {"transcription": [{"offsets": {"from": 0, "to": 900}, "text": " Hello."}]}


class TestWhisperCpp(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.repository = os.path.join(folder.name, "repository")
        self.has_gpu = False
        Path(folder.name, "ggml-base.bin").touch()
        for patcher in (patch.object(whisper_cpp.utilities, "get_data_path", return_value=folder.name),
                        patch.object(whisper_cpp, "MODELS_DIR", folder.name + os.sep),
                        patch.object(whisper_cpp, "REPOSITORY", self.repository),
                        patch.object(whisper_cpp.nvidia_gpu, "is_present", side_effect=lambda: self.has_gpu),
                        patch.object(WhisperServer, "start")):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.model, _ = self.create()

    def create(self):
        """Returns the engine and what was printed."""
        with contextlib.redirect_stdout(io.StringIO()) as output:
            model = whisper_cpp.WhisperCPPSTTModel(
                {"audio_lang": "English", "local_transcripton_model_file": "ggml-base"})
        return model, output.getvalue()

    def test_program(self):
        folder = os.path.join(self.repository, "bin")
        for has_gpu in (False, True):
            with self.subTest(has_gpu=has_gpu):
                self.has_gpu = has_gpu
                model, output = self.create()
                self.assertEqual(model.server.program, os.path.join(folder, "whisper-server.exe"))
                self.assertEqual("NVIDIA" in output, has_gpu)
        program = Path(folder, "Release", "whisper-server.exe")     # added by the user
        program.parent.mkdir(parents=True)
        program.touch()
        model, output = self.create()
        self.assertEqual(model.server.program, str(program))
        self.assertIn(str(program), output)
        self.assertNotIn("NVIDIA", output)

    def test_program_in_the_windows_package(self):
        with patch.object(whisper_cpp.utilities, "get_package_folder", return_value="package"):
            self.assertEqual(self.create()[0].server.program, os.path.join("package", "bin", "whisper-server.exe"))

    def test_included_program_is_complete(self):
        names = {path.name for path in (Path(__file__).resolve().parents[1] / "bin").iterdir()}
        self.assertLessEqual({"whisper-server.exe", "whisper.dll", "ggml.dll", "ggml-base.dll", "ggml-cpu-x64.dll",
                              "LICENSE.txt"}, names)

    def transcribe_file(self, response):
        """Transcribe a file from the command line. Returns the contents of the text file."""
        audio = os.path.join(self.folder, "audio.wav")
        Path(audio).write_bytes(bytes(100))
        config = {"General": {"stt": "whisper.cpp", "use_api": False}}
        args = SimpleNamespace(transcribe=audio, output_file="text.txt")
        with patch.object(batch, "convert_audio_to_16khz", return_value=audio), \
                patch.object(batch, "create_stt_model", return_value=self.model), \
                patch.object(WhisperServer, "transcribe", side_effect=[response]), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.chdir(self.folder):
            batch.transcribe_audio_file(args, config)
        return Path(self.folder, "text.txt").read_text(encoding="utf-8")

    def test_file_is_transcribed_with_a_line_for_each_segment(self):
        segments = [{"text": " Hello."}, {"text": " [BLANK_AUDIO]"}, {"text": " How are you?"}]
        self.assertEqual(self.transcribe_file({"transcription": segments}), "Hello.\nHow are you?\n")

    def test_failure_to_transcribe_a_file_is_reported(self):
        with self.assertRaises(SystemExit):
            self.transcribe_file(OSError("gone"))

    def test_missing_file_is_reported(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertIsNone(self.model.get_transcription(os.path.join(self.folder, "missing.wav")))
        self.assertIn("missing.wav", output.getvalue())

    def test_program_gets_the_code_of_the_language(self):
        for language, code in (("English", "en"), ("french", "fr"), ("de", "de"), ("hebrew", "he"), ("iw", "he"),
                               ("auto", "auto"), ("Mandarin", "zh"), ("yue", "yue")):
            with self.subTest(language=language), \
                    patch.object(WhisperServer, "transcribe", return_value=RESULT) as transcribe:
                self.model.set_lang(language)
                self.assertEqual(self.model.transcribe_pcm(bytes(32000)), RESULT)
                self.assertEqual(transcribe.call_args.args[1], code)

    def test_problem_is_reported_again_after_it_was_gone(self):
        with patch.object(WhisperServer, "transcribe", side_effect=[OSError("x"), OSError("x"), RESULT, OSError("x")]), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            results = [self.model.transcribe_pcm(bytes(32000)) for _ in range(4)]
        self.assertEqual(results, [None, None, RESULT, None])
        self.assertEqual(output.getvalue().count("[ERROR]"), 2)


if __name__ == "__main__":
    unittest.main()
