"""Tests for running the whisper.cpp program."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from sdk import transcriber_models as tm

RESULT = {"transcription": [{"offsets": {"from": 0, "to": 900}, "text": " Hello."}]}


class TestWhisperCpp(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        os.makedirs(os.path.join(folder.name, "logs"))
        patcher = patch.object(tm.utilities, "get_data_path", return_value=folder.name)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.model = object.__new__(tm.WhisperCPPSTTModel)
        self.model.model_filename = "ggml-base.bin"
        self.model.lang = "en"

    def transcribe(self, exit_code=0, result=None, error=None):
        """Transcribe with a program that ends like this. Returns the response and what was printed."""
        def call(command, env, **_):
            self.path = env["PATH"]
            self.language = command[command.index("-l") + 1]
            if error:
                raise error
            if result is not None:
                with open(command[1] + ".json", "w", encoding="utf-8") as file:
                    file.write(result)
            return exit_code

        output = io.StringIO()
        with patch.object(tm.subprocess, "call", side_effect=call), contextlib.redirect_stdout(output):
            response = self.model.transcribe_pcm(bytes(32000))
        return response, output.getvalue()

    def test_result(self):
        self.assertEqual(self.transcribe(result=json.dumps(RESULT)), (RESULT, ""))

    def test_program_gets_the_code_of_the_language(self):
        for language, code in (("English", "en"), ("french", "fr"), ("de", "de"), ("hebrew", "he"), ("iw", "he"),
                               ("auto", "auto")):
            with self.subTest(language=language):
                self.model.set_lang(language)
                self.transcribe(result=json.dumps(RESULT))
                self.assertEqual(self.language, code)

    def test_cuda_libraries_of_pytorch_are_found_after_installed_ones(self):
        with patch.dict(os.environ, {"PATH": "installed"}):
            self.transcribe(result=json.dumps(RESULT))
        self.assertEqual(self.path.split(os.pathsep),
                         ["installed", os.path.join(os.path.dirname(tm.torch.__file__), "lib")])

    def test_missing_cuda_libraries_are_reported_once(self):
        response, output = self.transcribe(exit_code=0xC0000135)
        self.assertIsNone(response)
        self.assertIn("CUDA 12 libraries are missing", output)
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
