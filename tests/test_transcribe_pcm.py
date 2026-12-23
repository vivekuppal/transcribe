"""Tests for transcribing captured audio from memory."""

import contextlib
import io
import os
import queue
import tempfile
import threading
import unittest
import wave
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import httpx2
import numpy as np
import openai
from deepgram import DeepgramClient

from transcribe.conversation.audio_transcriber import WhisperTranscriber
from transcribe.ui import runtime as desktop_runtime
from transcribe.stt import whisper_local
from transcribe.stt.base import STTModelInterface
from transcribe.stt.deepgram_api import DeepgramSTTModel
from transcribe.stt.whisper_api import APIWhisperSTTModel
from transcribe.stt.whisper_local import WhisperSTTModel

PCM = np.array([0, 16384, -32768, 32767] * 4000, dtype="<i2").tobytes()     # one second
ENGLISH_FILE = os.path.join(os.path.dirname(__file__), "english.wav")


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
        model = model_of(WhisperSTTModel, audio_model=MagicMock(), lang="en")

        with patch.object(whisper_local, "find_speech", return_value=None):
            response = model.transcribe_pcm(PCM)

        self.assertIs(response, model.audio_model.transcribe.return_value)
        samples = model.audio_model.transcribe.call_args.args[0]
        self.assertEqual(samples.dtype, np.float32)
        np.testing.assert_allclose(samples[:4], [0, 0.5, -1, 32767 / 32768])

    def test_whisper_api_uploads_a_wav_file(self):
        requests = []

        def respond(request):
            requests.append(request.read())
            return httpx2.Response(200, json={"text": "hello"})

        client = openai.OpenAI(api_key="test", http_client=httpx2.Client(transport=httpx2.MockTransport(respond)))
        model = model_of(APIWhisperSTTModel, stt_client=client)

        response = model.transcribe_pcm(PCM)

        self.assertEqual(model.process_response(response), "hello")
        self.assertIn(b'filename="audio.wav"', requests[0])
        self.assertIn(b"whisper-1", requests[0])
        self.assertEqual(read_wav(requests[0][requests[0].index(b"RIFF"):]), (16000, 1, PCM))

    def test_deepgram_reply_is_returned(self):
        model = model_of(DeepgramSTTModel, audio_model=MagicMock(), model="nova-3")
        transcribe_file = model.audio_model.listen.v1.media.transcribe_file

        response = model.transcribe_pcm(PCM)

        self.assertIs(response, transcribe_file.return_value)
        self.assertEqual(read_wav(transcribe_file.call_args.kwargs["request"]), (16000, 1, PCM))

    def deepgram_with_server(self, status, reply):
        """The real library, with a server that always gives this reply. Nothing leaves the computer."""
        requests = []

        def answer(request):
            requests.append(request)
            return httpx.Response(status, json=reply)

        client = httpx.Client(transport=httpx.MockTransport(answer))
        return model_of(DeepgramSTTModel, model="nova-3", lang="en",
                        audio_model=DeepgramClient(api_key="key", httpx_client=client)), requests

    def test_deepgram_request_and_reply(self):
        utterance = {"start": 0.5, "end": 1.5, "transcript": "Hello."}
        model, requests = self.deepgram_with_server(200, {"metadata": {}, "results": {
            "channels": [{"alternatives": [{"transcript": "Hello."}]}], "utterances": [utterance]}})

        result = model.normalize_response(model.transcribe_pcm(PCM), 8.0, 10.0)

        self.assertEqual([(s.text, s.start_seconds, s.end_seconds) for s in result.segments], [("Hello.", 8.5, 9.5)])
        self.assertEqual(requests[0].url.path, "/v1/listen")
        self.assertEqual(dict(requests[0].url.params), {"model": "nova-3", **dict.fromkeys(
            ("smart_format", "utterances", "punctuate", "paragraphs", "detect_language"), "true")})
        self.assertEqual(read_wav(requests[0].content), (16000, 1, PCM))
        with tempfile.TemporaryDirectory() as folder, \
                patch("transcribe.stt.deepgram_api.utilities.get_data_path", return_value=folder):
            os.mkdir(os.path.join(folder, "logs"))
            self.assertEqual(model.get_sentences(ENGLISH_FILE), ["0:00:00 - 0:00:01 : Hello."])
        self.assertEqual(requests[1].url.params["language"], "en")

    def test_deepgram_error_is_short_and_there_is_no_second_try(self):
        for status in (401, 503):
            model, requests = self.deepgram_with_server(status, {"err_msg": "Invalid credentials."})
            with self.subTest(status=status), contextlib.redirect_stdout(io.StringIO()) as output:
                self.assertIsNone(model.transcribe_pcm(PCM))
                self.assertEqual(output.getvalue(), f"[ERROR] Deepgram: Invalid credentials. (Status: {status})\n")
                self.assertEqual(len(requests), 1)

    def test_engines_that_read_files_get_a_wav_file_that_is_cleaned_up(self):
        paths = []

        class FileModel(STTModelInterface):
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
        model = model_of(WhisperSTTModel, audio_model=MagicMock(), lang="en")
        model.audio_model.transcribe.return_value = {"text": "hello", "segments": []}
        transcriber = WhisperTranscriber(None, None, model, conversation, {
            "General": {"clear_transcript_periodically": False, "clear_transcript_interval_seconds": 90}})
        audio_queue = queue.Queue()
        audio_queue.put(("You", PCM, datetime(2026, 1, 1)))

        with patch("tempfile.mkstemp") as mkstemp, patch("tempfile.mkdtemp") as mkdtemp, \
                patch.object(whisper_local, "find_speech", return_value=None):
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
