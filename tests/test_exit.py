"""Tests that the program ends when it is closed."""

import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import transcribe.audio.speech_recognition as sr
from transcribe.ui import runtime as desktop_runtime


class SilentSpeaker(sr.AudioSource):
    """Windows delivers no audio of a speaker while nothing is played, so a read does not return."""
    SAMPLE_RATE, SAMPLE_WIDTH, CHUNK = 48000, 2, 2

    def __init__(self):     # pylint: disable=super-init-not-called
        self.sound = threading.Event()
        self.stream = self

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def read(self, _):
        self.sound.wait()
        return b""


class TestExit(unittest.TestCase):
    def test_exit_does_not_wait_for_the_next_sound(self):
        speaker = SilentSpeaker()
        self.addCleanup(speaker.sound.set)
        stop = sr.Recognizer().listen_in_background(speaker, "Speaker", MagicMock())
        order = []
        microphone = SimpleNamespace(write_wav_data_to_file=lambda: order.append("mic file"),
                                     stop_record_func=lambda wait_for_stop: order.append(f"mic {wait_for_stop}"))
        recorder = SimpleNamespace(write_wav_data_to_file=lambda: order.append("speaker file"), stop_record_func=stop)
        runtime = SimpleNamespace(transcriber=None, user_audio_recorder=microphone, speaker_audio_recorder=recorder)

        started_at = time.monotonic()
        with patch.object(desktop_runtime, "AppDB") as database:
            desktop_runtime.shutdown(runtime)

        self.assertLess(time.monotonic() - started_at, 3)
        self.assertEqual(order, ["mic False", "mic True", "mic file", "speaker file"])
        database.return_value.shutdown_app.assert_called_once()


if __name__ == "__main__":
    unittest.main()
