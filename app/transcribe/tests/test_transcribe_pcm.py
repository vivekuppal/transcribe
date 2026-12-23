"""Tests for transcribing captured audio from memory."""

import contextlib
import importlib.util
import io
import os
import queue
import threading
import unittest
import wave
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import numpy as np
import openai

from app.transcribe.audio_transcriber import WhisperTranscriber
from app.transcribe.desktop import runtime as desktop_runtime
from sdk import transcriber_models as tm

PCM = np.array([0, 16384, -32768, 32767] * 4000, dtype="<i2").tobytes()     # one second


def read_wav(contents):
    with wave.open(io.BytesIO(contents), "rb") as wav_file:
        return wav_file.getframerate(), wav_file.getnchannels(), wav_file.readframes(wav_file.getnframes())


def model_of(model_class, **attributes):
    """Create a model without loading an engine."""
    model = model_class.__new__(model_class)
    vars(model).update(attributes)
    return model


class TestTranscribePcm(unittest.TestCase):
    def test_local_whisper_gets_samples_instead_of_a_file(self):
        model = model_of(tm.WhisperSTTModel, audio_model=MagicMock(), lang="en")

        with patch.object(tm, "has_speech", return_value=True):
            response = model.transcribe_pcm(PCM)

        self.assertIs(response, model.audio_model.transcribe.return_value)
        samples = model.audio_model.transcribe.call_args.args[0]
        self.assertEqual(samples.dtype, np.float32)
        np.testing.assert_allclose(samples[:4], [0, 0.5, -1, 32767 / 32768])

    def test_local_whisper_does_not_invent_text_for_noise(self):
        """Without the check, 6 s of noise became one sentence 14 times."""
        noise = (np.random.default_rng(1).standard_normal(6 * 16000) * 1200).astype("<i2").tobytes()
        model = model_of(tm.WhisperSTTModel, audio_model=MagicMock(), lang="en")
        for is_installed in (True, False):
            with self.subTest(is_installed=is_installed), contextlib.ExitStack() as patches:
                if not is_installed:
                    patches.enter_context(patch.object(tm.importlib.util, "find_spec", return_value=None))
                elif importlib.util.find_spec("faster_whisper") is None:
                    self.skipTest("faster-whisper is not installed")
                response = model.transcribe_pcm(noise)
                if is_installed:
                    model.audio_model.transcribe.assert_not_called()
                    self.assertEqual(model.normalize_response(response).text, "")
                else:
                    model.audio_model.transcribe.assert_called_once()

    def test_local_whisper_tries_again_when_text_repeats(self):
        model = model_of(tm.WhisperSTTModel, audio_model=MagicMock(), lang="en")
        with patch.object(tm, "has_speech", return_value=True):
            model.transcribe_pcm(PCM)
        self.assertEqual(model.audio_model.transcribe.call_args.kwargs["temperature"], (0, 0.6, 0.9))

    def test_whisper_api_uploads_a_wav_file(self):
        requests = []

        def respond(request):
            requests.append(request.read())
            return httpx.Response(200, json={"text": "hello"})

        client = openai.OpenAI(api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(respond)))
        model = model_of(tm.APIWhisperSTTModel, stt_client=client)

        response = model.transcribe_pcm(PCM)

        self.assertEqual(model.process_response(response), "hello")
        self.assertIn(b'filename="audio.wav"', requests[0])
        self.assertIn(b"whisper-1", requests[0])
        self.assertEqual(read_wav(requests[0][requests[0].index(b"RIFF"):]), (16000, 1, PCM))

    def test_deepgram_reply_is_returned(self):
        model = model_of(tm.DeepgramSTTModel, audio_model=MagicMock(), model="nova-3")
        transcribe_file = model.audio_model.listen.prerecorded.v.return_value.transcribe_file

        response = model.transcribe_pcm(PCM)

        self.assertIs(response, transcribe_file.return_value)
        self.assertEqual(read_wav(transcribe_file.call_args.args[0]["buffer"]), (16000, 1, PCM))

    def test_engines_that_read_files_get_a_wav_file_that_is_cleaned_up(self):
        paths = []

        class FileModel(tm.STTModelInterface):
            def get_transcription(self, wav_file_path):
                paths.append(wav_file_path)
                with open(wav_file_path + ".json", "w", encoding="utf-8") as output:   # as whisper.cpp does
                    output.write("{}")
                with open(wav_file_path, "rb") as wav_file:
                    return read_wav(wav_file.read())

        self.assertEqual(FileModel().transcribe_pcm(PCM), (16000, 1, PCM))
        self.assertFalse(os.path.exists(os.path.dirname(paths[0])))


class TestTranscriberUsesMemory(unittest.TestCase):
    def test_captured_audio_reaches_the_model_and_the_transcript(self):
        received = threading.Event()
        conversation = SimpleNamespace(update_conversation=MagicMock(side_effect=lambda **_: received.set()))
        model = model_of(tm.WhisperSTTModel, audio_model=MagicMock(), lang="en")
        model.audio_model.transcribe.return_value = {"text": "hello", "segments": []}
        transcriber = WhisperTranscriber(None, None, model, conversation, {
            "General": {"clear_transcript_periodically": False, "clear_transcript_interval_seconds": 90}})
        audio_queue = queue.Queue()
        audio_queue.put(("You", PCM, datetime(2026, 1, 1)))

        with patch("tempfile.mkstemp") as mkstemp, patch("tempfile.mkdtemp") as mkdtemp, \
                patch.object(tm, "has_speech", return_value=True):
            threading.Thread(target=transcriber.transcribe_audio_queue, args=(audio_queue,), daemon=True).start()
            self.assertTrue(received.wait(5))

        mkstemp.assert_not_called()
        mkdtemp.assert_not_called()
        self.assertEqual(conversation.update_conversation.call_args.kwargs["text"], "hello")


class TestFfmpegRequirement(unittest.TestCase):
    def test_only_sensevoice_needs_ffmpeg_for_live_transcription(self):
        for stt, needs_ffmpeg in (("whisper", False), ("deepgram", False), ("whisper.cpp", False),
                                  ("openai-realtime", False), ("SenseVoice", True)):
            with self.subTest(stt=stt), \
                    patch.object(desktop_runtime, "ensure_ffmpeg_available") as ensure_ffmpeg, \
                    patch.object(desktop_runtime, "initiate_db"), \
                    patch.object(desktop_runtime, "create_transcriber"), \
                    patch.object(desktop_runtime.utilities, "delete_files"):
                desktop_runtime.initialize_desktop_runtime(
                    MagicMock(), {"General": {"stt": stt, "use_api": False}})
                self.assertEqual(ensure_ffmpeg.called, needs_ffmpeg)


if __name__ == "__main__":
    unittest.main()
