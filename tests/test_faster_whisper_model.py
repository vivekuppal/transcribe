"""Tests for the faster-whisper engine. The library is replaced, so it does not have to be installed."""

import contextlib
import errno
import io
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import requests

from transcribe.cli import batch
from transcribe.conversation import transcriber_factory as stt
from transcribe.stt import whisper_faster, whisper_local

MODEL_FILES = ("model.bin", "config.json", "tokenizer.json", "vocabulary.txt")


def segment(**values):
    return SimpleNamespace(compression_ratio=1.0, no_speech_prob=0.1, avg_logprob=-0.2, temperature=0, **values)


class TestFasterWhisper(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.library = MagicMock(download_model=MagicMock(side_effect=self.download))
        self.library.WhisperModel.return_value.transcribe.return_value = (
            iter([segment(start=0.0, end=1.5, text=" Hello."), segment(start=1.5, end=3.0, text=" Bye.")]),
            SimpleNamespace(language="en"))
        self.is_gpu_present = False
        self.load_library = MagicMock()
        for patcher in (patch.dict(sys.modules, {"faster_whisper": self.library}),
                        patch.object(whisper_faster, "MODELS_DIR", folder.name),
                        patch.object(whisper_local, "find_speech", return_value=None),
                        patch.object(whisper_faster.importlib.util, "find_spec", self.find_spec),
                        patch.object(whisper_faster.nvidia_gpu, "is_present", lambda: self.is_gpu_present),
                        patch.object(whisper_faster.ctypes, "WinDLL", self.load_library, create=True),
                        patch.dict(os.environ)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def find_spec(self, name):
        """The packages of NVIDIA are in the temporary folder."""
        return SimpleNamespace(origin="torch/x.py", submodule_search_locations=[self.folder] if name == "nvidia" else [])

    def download(self, _name, output_dir):
        os.makedirs(output_dir, exist_ok=True)
        for name in MODEL_FILES:
            with open(os.path.join(output_dir, name), "w", encoding="utf-8"):
                pass

    def create(self, audio_lang="English"):
        """Returns the model and what was printed."""
        config = {"OpenAI": {"local_transcripton_model_file": "base", "audio_lang": audio_lang}}
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            model = stt.create_stt_model("faster-whisper", config, api=False)
        return model, output.getvalue()

    def devices(self):
        return [call.kwargs["device"] for call in self.library.WhisperModel.call_args_list]

    def test_package_without_gpu_libraries_says_which_package_to_use(self):
        self.is_gpu_present = True
        with patch.object(whisper_faster.utilities, "get_package_folder", return_value=self.folder):
            output = self.create()[1]
            self.assertIn("gpu+cpu package", output)
            self.assertEqual(self.devices(), ["cpu"])
            os.mkdir(os.path.join(self.folder, "gpu"))
            self.create()
            self.assertEqual(self.devices(), ["cpu", "cuda"])

    def test_model_is_downloaded_once(self):
        self.create()
        self.create()
        self.library.download_model.assert_called_once_with(
            "base", output_dir=os.path.join(self.folder, "faster-whisper-base"))

    def test_interrupted_download_continues(self):
        self.create()
        os.remove(os.path.join(self.folder, "faster-whisper-base", "model.bin"))
        self.create()
        self.assertEqual(self.library.download_model.call_count, 2)

    def failed_download(self, error):
        """Returns what is printed."""
        self.library.download_model.side_effect = error
        with patch("builtins.print") as output, self.assertRaises(SystemExit):
            self.create()
        return output.call_args.args[0]

    def test_failed_connection_is_explained(self):
        class HubError(requests.HTTPError, FileNotFoundError):
            """The library reports a missing connection with such a type."""

        for error in (requests.ConnectionError("no route"), HubError("no route"), ConnectionError("no route"),
                      TimeoutError("no route")):
            with self.subTest(error=type(error)):
                output = self.failed_download(error)
                self.assertIn("no route", output)
                self.assertIn("internet connection", output)
                self.assertIn("-stt whisper", output)

    def test_failed_storage_is_not_reported_as_a_connection_problem(self):
        for error in (OSError(errno.ENOSPC, "No space left on device"), PermissionError("Access is denied"),
                      FileExistsError("A file has this name"), OSError("I/O error")):
            with self.subTest(error=error):
                output = self.failed_download(error)
                self.assertIn(str(error), output)
                self.assertIn(os.path.join(self.folder, "faster-whisper-base"), output)
                self.assertNotIn("internet", output)

    def test_interrupted_download_without_a_connection_is_explained(self):
        self.create()
        os.remove(os.path.join(self.folder, "faster-whisper-base", "model.bin"))
        # The library returns the folder without an error.
        self.assertIn("internet connection", self.failed_download(lambda *_, **__: None))
        self.assertEqual(self.library.WhisperModel.call_count, 1)

    def test_result_has_the_text_and_the_times(self):
        model, _ = self.create()
        result = model.normalize_response(model.transcribe_pcm(bytes(3200)), audio_start_seconds=10)

        self.assertEqual((result.provider, result.text, result.exact_times), ("faster-whisper", "Hello. Bye.", True))
        self.assertEqual([(segment.start_seconds, segment.end_seconds, segment.text) for segment in result.segments],
                         [(10, 11.5, "Hello."), (11.5, 13, "Bye.")])

    def test_sentences_of_a_file(self):
        model, _ = self.create()
        self.assertEqual(model.get_sentences("audio.wav"), ["0:00:00 - 0:00:01:  Hello.", "0:00:01 - 0:00:03:  Bye."])

    def test_language_is_given_as_a_code(self):
        model, _ = self.create()
        transcribe = model.audio_model.transcribe
        transcribe.return_value = ([], SimpleNamespace(language="en"))
        for language, code in (("English", "en"), ("french", "fr"), ("iw", "he"), ("auto", None)):
            with self.subTest(language=language):
                model.set_lang(language)
                model.transcribe_pcm(bytes(3200))
                self.assertEqual(transcribe.call_args.kwargs["language"], code)

    def test_failed_transcription_is_reported(self):
        model, _ = self.create()
        model.audio_model.transcribe.side_effect = RuntimeError("out of memory")
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            response = model.transcribe_pcm(bytes(3200))
        self.assertEqual(model.normalize_response(response).text, "")
        self.assertIn("out of memory", output.getvalue())

    def test_failed_transcription_of_a_file_is_reported(self):
        path = os.path.join(self.folder, "audio.wav")
        with open(path, "wb") as file:
            file.write(b"not audio")
        args = SimpleNamespace(transcribe=path, output_file="unused.txt")
        config = {"General": {"stt": "faster-whisper", "use_api": False},
                  "OpenAI": {"local_transcripton_model_file": "base", "audio_lang": "English"}}
        for error in (ValueError("Invalid data found when processing input"), RuntimeError("out of memory")):
            with self.subTest(error=error):
                self.library.WhisperModel.return_value.transcribe.side_effect = error
                output = io.StringIO()
                with contextlib.redirect_stdout(output), self.assertRaises(SystemExit) as exit_:
                    batch.transcribe_audio_file(args, config)
                self.assertEqual(exit_.exception.code, 1)
                self.assertIn(str(error), output.getvalue())
                self.assertIn("Error during Transcription!", output.getvalue())
        self.assertFalse(os.path.exists("unused.txt"))

    def test_cpu_is_used_when_the_gpu_fails_during_a_transcription(self):
        self.is_gpu_present = True
        gpu, cpu = MagicMock(), MagicMock()
        self.library.WhisperModel.side_effect = lambda *_, device, **__: gpu if device == "cuda" else cpu
        cpu.transcribe.return_value = ([segment(start=0.0, end=1.0, text=" Hello.")], SimpleNamespace(language="en"))

        def fail_while_reading():       # as faster-whisper does, because the segments are a generator
            raise RuntimeError("CUDA failed with error out of memory")
            yield       # pylint: disable=unreachable
        gpu.transcribe.side_effect = lambda *_, **__: (fail_while_reading(), SimpleNamespace(language="en"))
        model, _ = self.create()
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            texts = [model.process_response(model.transcribe_pcm(bytes(3200))) for _ in range(2)]
        self.assertEqual(texts, ["Hello.", "Hello."])
        self.assertEqual(self.devices(), ["cuda", "cpu"])
        self.assertEqual(gpu.transcribe.call_count, 1)
        self.assertIn("out of memory", output.getvalue())

    def test_gpu_stays_in_use_after_another_error(self):
        self.is_gpu_present = True
        model, _ = self.create()
        transcribe = model.audio_model.transcribe
        for message, device in (("invalid input shape", "cuda"), ("Library cublas64_12.dll is not found", "cpu")):
            with self.subTest(message=message), contextlib.redirect_stdout(io.StringIO()) as output:
                transcribe.side_effect = RuntimeError(message)
                model.transcribe_pcm(bytes(3200))
                self.assertEqual(self.devices()[-1], device)
                self.assertIn(message, output.getvalue())

    def test_cpu_is_used_without_a_gpu(self):
        _, output = self.create()
        self.assertEqual(self.devices(), ["cpu"])
        self.assertIn("using GPU: False", output)
        self.assertNotIn("WARNING", output)

    def test_gpu_is_used_with_the_libraries_of_pytorch(self):
        self.is_gpu_present = True
        path = os.environ["PATH"]
        for has_libraries in (True, False):
            with self.subTest(has_libraries=has_libraries), \
                    patch.object(whisper_faster.os.path, "exists", return_value=has_libraries):
                self.library.WhisperModel.reset_mock()
                self.load_library.reset_mock()
                _, output = self.create()
                self.assertEqual(self.devices(), ["cuda"])
                self.assertEqual([os.path.dirname(call.args[0]) for call in self.load_library.call_args_list],
                                 [os.path.join("torch", "lib") if has_libraries else ""] * 2)
                self.assertIn("using GPU: True", output)
        self.assertEqual(os.environ["PATH"], path)

    def test_gpu_is_used_with_the_packages_of_nvidia(self):
        self.is_gpu_present = True
        libraries = [os.path.join(self.folder, name, "bin", library)
                     for name, library in (("cublas", "cublas64_12.dll"), ("cudnn", "cudnn64_9.dll"))]
        for library in libraries:
            os.makedirs(os.path.dirname(library))
            with open(library, "w", encoding="utf-8"):
                pass
        self.create()
        self.assertEqual([call.args[0] for call in self.load_library.call_args_list], libraries)
        self.assertEqual(self.devices(), ["cuda"])

    def test_cpu_is_used_when_the_gpu_fails(self):
        self.is_gpu_present = True
        for name, failing in (("library", self.load_library), ("model", self.library.WhisperModel)):
            with self.subTest(name):
                self.library.WhisperModel.reset_mock()
                error = OSError("cudnn64_9.dll is missing")
                failing.side_effect = [error, MagicMock()] if name == "model" else error
                _, output = self.create()
                failing.side_effect = None
                self.assertEqual(self.devices()[-1], "cpu")
                self.assertIn("cannot use the NVIDIA GPU", output)
                self.assertIn("cudnn64_9.dll is missing", output)

    def test_missing_package_is_explained(self):
        with patch.object(whisper_faster.importlib.util, "find_spec", return_value=None), \
                self.assertRaisesRegex(RuntimeError, "requirements.txt"):
            self.create()


if __name__ == "__main__":
    unittest.main()
