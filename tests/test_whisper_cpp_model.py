"""Tests for running the whisper.cpp program."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from transcribe.cli import batch
from transcribe.stt import whisper_cpp

RESULT = {"transcription": [{"offsets": {"from": 0, "to": 900}, "text": " Hello."}]}


class TestWhisperCpp(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        os.makedirs(os.path.join(folder.name, "logs"))
        self.folder = folder.name
        for patcher in (patch.object(whisper_cpp.utilities, "get_data_path", return_value=folder.name),
                        patch.object(tempfile, "tempdir", folder.name)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.model = object.__new__(whisper_cpp.WhisperCPPSTTModel)
        self.model.model_filename = "ggml-base.bin"
        self.model.lang = "en"

    def transcribe(self, exit_code=0, result=None, error=None, after=None, transcribe=None):
        """Transcribe with a program that ends like this. Returns the response and what was printed."""
        def call(command, env, **_):
            self.path = env["PATH"]
            self.language = command[command.index("-l") + 1]
            if error:
                raise error
            if result is not None:
                with open(command[1] + ".json", "w", encoding="utf-8") as file:
                    file.write(result)
            if after:
                after(command[1] + ".json")
            return exit_code

        output = io.StringIO()
        with patch.object(whisper_cpp.subprocess, "call", side_effect=call), contextlib.redirect_stdout(output):
            response = transcribe() if transcribe else self.model.transcribe_pcm(bytes(32000))
        return response, output.getvalue()

    def test_result(self):
        self.assertEqual(self.transcribe(result=json.dumps(RESULT)), (RESULT, ""))

    def test_result_is_kept_when_its_file_cannot_be_deleted(self):
        def hold(path):     # Windows does not delete a file that is open
            file = open(path, encoding="utf-8")  # pylint: disable=R1732
            self.addCleanup(file.close)

        self.assertEqual(self.transcribe(result=json.dumps(RESULT), after=hold), (RESULT, ""))
        with patch.object(whisper_cpp.os, "unlink", side_effect=PermissionError("in use")):
            response, output = self.transcribe(
                result=json.dumps(RESULT),
                transcribe=lambda: self.model.get_transcription(os.path.join(self.folder, "a.wav")))
        self.assertEqual((response, output), (RESULT, ""))

    def transcribe_file(self, **program):
        """Transcribe a file from the command line. Returns the text file and what was printed."""
        audio, text = (os.path.join(self.folder, name) for name in ("audio.wav", "text.txt"))
        with open(audio, "wb") as file:
            file.write(bytes(100))
        config = {"General": {"stt": "whisper.cpp", "use_api": False}}
        args = SimpleNamespace(transcribe=audio, output_file="text.txt")
        with patch.object(batch, "convert_audio_to_16khz", return_value=audio), \
                patch.object(batch, "create_stt_model", return_value=self.model), \
                contextlib.chdir(self.folder):
            _, output = self.transcribe(transcribe=lambda: batch.transcribe_audio_file(args, config), **program)
        with open(text, encoding="utf-8") as file:
            return file.read(), output

    def test_file_is_transcribed_with_a_line_for_each_segment(self):
        segments = [{"text": " Hello."}, {"text": " [BLANK_AUDIO]"}, {"text": " How are you?"}]
        self.assertEqual(self.transcribe_file(result=json.dumps({"transcription": segments}))[0],
                         "Hello.\nHow are you?\n")

    def test_failure_to_transcribe_a_file_is_reported(self):
        with self.assertRaises(SystemExit):
            self.transcribe_file(exit_code=0xC0000135)

    def test_program_gets_the_code_of_the_language(self):
        for language, code in (("English", "en"), ("french", "fr"), ("de", "de"), ("hebrew", "he"), ("iw", "he"),
                               ("auto", "auto"), ("Mandarin", "zh"), ("yue", "yue")):
            with self.subTest(language=language):
                self.model.set_lang(language)
                self.transcribe(result=json.dumps(RESULT))
                self.assertEqual(self.language, code)

    def test_cuda_libraries_of_pytorch_are_found_after_installed_ones(self):
        with patch.dict(os.environ, {"PATH": "installed"}):
            self.transcribe(result=json.dumps(RESULT))
        self.assertEqual(self.path.split(os.pathsep),
                         ["installed", os.path.join(os.path.dirname(torch.__file__), "lib")])

    def test_missing_libraries_are_reported_once(self):
        response, output = self.transcribe(exit_code=0xC0000135)
        self.assertIsNone(response)
        self.assertIn("a required DLL is missing", output)
        self.assertIn("CUDA 12", output)
        self.assertEqual(self.transcribe(exit_code=0xC0000135), (None, ""))

        self.transcribe(result=json.dumps(RESULT))
        self.assertIn("CUDA 12", self.transcribe(exit_code=0xC0000135)[1])

    def test_other_failures_are_reported(self):
        for failure, message in (({"exit_code": 3}, "exit code 3"), ({"exit_code": 0}, "did not produce a result"),
                                 ({"result": "{"}, "Could not run"), ({"error": FileNotFoundError("gone")}, "gone")):
            with self.subTest(message):
                response, output = self.transcribe(**failure)
                self.assertIsNone(response)
                self.assertIn(message, output)


if __name__ == "__main__":
    unittest.main()
