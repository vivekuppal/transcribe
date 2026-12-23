"""Tests for a fast start of the program."""

import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import requests

from app.transcribe import interactions
from app.transcribe.cli import batch
from app.transcribe.desktop import runtime as desktop_runtime
from sdk.stt import whisper_local
from sdk.audio_recorder import BaseRecorder

ROOT = Path(__file__).resolve().parents[3]


class Recorder(BaseRecorder):
    """A recorder with a device that takes some time to open."""

    def __init__(self, seconds_to_open):    # pylint: disable=super-init-not-called
        self.source = SimpleNamespace(stream=None)
        self.seconds_to_open = seconds_to_open
        self.started_at = None

    def get_name(self):
        return "fake"

    def record_audio(self, audio_queue):
        self.started_at = time.monotonic()
        if self.seconds_to_open is not None:
            threading.Timer(self.seconds_to_open, setattr, (self.source, "stream", "open")).start()
        return lambda wait_for_stop=True: None


class TestStartup(unittest.TestCase):
    def test_slow_libraries_are_not_imported_at_the_start(self):
        code = ("import sys, app.transcribe.main; "
                "print([name for name in ('torch', 'whisper') if name in sys.modules])")
        result = subprocess.run([sys.executable, "-W", "ignore", "-c", code], cwd=ROOT, text=True,
                                capture_output=True, check=True)
        self.assertEqual(result.stdout.splitlines()[-1], "[]")

    def test_github_page_is_loaded_without_delaying_the_start(self):
        answer = threading.Event()

        def slow_get(*_, **__):
            answer.wait(5)
            return SimpleNamespace(status_code=200)

        with patch.object(interactions.requests, "get", side_effect=slow_get) as get:
            thread = interactions.params(None)      # returns while the request still waits
            self.assertTrue(thread.is_alive())
            self.assertTrue(thread.daemon)      # does not delay the exit
            answer.set()
            thread.join(5)
        self.assertEqual(get.call_args.args, ("https://github.com/vivekuppal/transcribe",))

    def test_only_short_commands_wait_for_the_request_and_not_for_long(self):
        answer = threading.Event()
        self.addCleanup(answer.set)
        for is_command, request_seconds, waits in ((True, 0.3, 0.3), (True, 5, 0.6), (False, 5, 0)):
            args = SimpleNamespace(list_devices=is_command, save_api_key=None, validate_api_key=None, transcribe=None)
            with self.subTest(is_command=is_command, request_seconds=request_seconds), \
                    patch.object(interactions, "_load_github_page", lambda: answer.wait(request_seconds)), \
                    patch.object(batch.ar, "print_detailed_audio_info"), patch("builtins.print"), \
                    patch.object(batch, "USAGE_SECONDS", 0.6):
                started_at = time.monotonic()
                self.assertEqual(batch.handle_batch_tasks(args, {}), is_command)
                self.assertAlmostEqual(time.monotonic() - started_at, waits, delta=0.15)

    def test_failed_request_does_not_stop_the_start(self):
        for error in (requests.exceptions.ReadTimeout("slow"), requests.exceptions.ConnectionError("offline")):
            with self.subTest(error=error), patch.object(interactions.requests, "get", side_effect=error), \
                    patch("builtins.print") as output, patch.object(threading, "excepthook") as unhandled:
                interactions.params(None).join(5)
                output.assert_called_once()
                unhandled.assert_not_called()

    def test_language_change_does_not_load_the_model_again(self):
        config = {"local_transcripton_model_file": "base", "audio_lang": "en", "api_key": None}
        with patch("whisper.load_model") as load, patch.object(whisper_local, "print_gpu_status"), \
                patch.object(whisper_local.WhisperSTTModel, "download_model"):
            model = whisper_local.WhisperSTTModel(config)
            model.set_lang("French")

        load.assert_called_once()
        with patch.object(whisper_local, "find_speech", return_value=None):
            model.transcribe_pcm(bytes(3200))
        self.assertEqual(model.audio_model.transcribe.call_args.kwargs["language"], "French")

    def start_capture(self, seconds_to_open):
        """Returns the time between the start of the microphone and of the speaker."""
        microphone, speaker = Recorder(seconds_to_open), Recorder(0)
        desktop_runtime.start_audio_capture(SimpleNamespace(
            user_audio_recorder=microphone, speaker_audio_recorder=speaker, audio_queue=None))
        return speaker.started_at - microphone.started_at

    def test_speaker_opens_as_soon_as_the_microphone_is_open(self):
        seconds = self.start_capture(0.3)
        self.assertGreaterEqual(seconds, 0.29)
        self.assertLess(seconds, 0.8)

    def test_speaker_opens_when_the_microphone_does_not(self):
        self.assertAlmostEqual(self.start_capture(None), 2, delta=0.5)


if __name__ == "__main__":
    unittest.main()
