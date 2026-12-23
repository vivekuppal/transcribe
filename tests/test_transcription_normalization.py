"""Tests for provider response normalization."""

import unittest
from types import SimpleNamespace

from deepgram.core.unchecked_base_model import construct_type
from deepgram.types.listen_v1response import ListenV1Response
from openai.types.audio import TranscriptionSegment, TranscriptionVerbose

from transcribe.stt.deepgram_api import DeepgramSTTModel
from transcribe.stt.sensevoice import SenseVoiceSTTModel
from transcribe.stt.whisper_api import APIWhisperSTTModel
from transcribe.stt.whisper_cpp import WhisperCPPSTTModel
from transcribe.stt.whisper_local import WhisperSTTModel


class TestTranscriptionNormalization(unittest.TestCase):
    def test_whisper_local_segments_are_normalized(self):
        model = object.__new__(WhisperSTTModel)
        response = {
            "text": "First. Second!",
            "segments": [
                {"id": 0, "start": 0.0, "end": 1.0, "text": "First."},
                {"id": 1, "start": 1.0, "end": 2.5, "text": "Second!"},
            ],
        }

        result = model.normalize_response(response, audio_start_seconds=10.0, audio_end_seconds=12.5)

        self.assertEqual(result.provider, "whisper")
        self.assertEqual(result.text, "First. Second!")
        self.assertEqual(result.segments[0].start_seconds, 10.0)
        self.assertEqual(result.segments[-1].end_seconds, 12.5)

    def test_whisper_api_text_only_response_uses_window_segment(self):
        model = object.__new__(APIWhisperSTTModel)
        response = SimpleNamespace(text="One response")

        result = model.normalize_response(response, audio_start_seconds=2.0, audio_end_seconds=5.0)

        self.assertEqual(result.provider, "whisper-api")
        self.assertEqual(result.segments[0].text, "One response")
        self.assertEqual(result.segments[0].start_seconds, 2.0)
        self.assertEqual(result.segments[0].end_seconds, 5.0)

    def test_whispercpp_offsets_are_normalized_from_milliseconds(self):
        model = object.__new__(WhisperCPPSTTModel)
        response = {
            "transcription": [
                {"offsets": {"from": 0, "to": 1200}, "text": "First."},
                {"offsets": {"from": 1200, "to": 3000}, "text": "Second."},
            ]
        }

        result = model.normalize_response(response, audio_start_seconds=4.0, audio_end_seconds=7.0)

        self.assertEqual(result.provider, "whisper.cpp")
        self.assertEqual(result.text, "First.Second.")
        self.assertEqual(result.segments[0].start_seconds, 4.0)
        self.assertEqual(result.segments[-1].end_seconds, 7.0)

    def test_sensevoice_segments_are_normalized(self):
        model = object.__new__(SenseVoiceSTTModel)
        response = {
            "text": "First. Second!",
            "segments": [
                {"id": 0, "start": 0.0, "end": 1.0, "text": "First."},
                {"id": 1, "start": 1.0, "end": 2.0, "text": "Second!"},
            ],
        }

        result = model.normalize_response(response, audio_start_seconds=1.0, audio_end_seconds=3.0)

        self.assertEqual(result.provider, "sensevoice")
        self.assertEqual([segment.text for segment in result.segments], ["First.", "Second!"])
        self.assertEqual(result.segments[0].start_seconds, 1.0)

    def test_deepgram_utterances_are_normalized(self):
        model = object.__new__(DeepgramSTTModel)
        alternative = SimpleNamespace(transcript="First. Second.")
        response = SimpleNamespace(
            results=SimpleNamespace(
                channels=[SimpleNamespace(alternatives=[alternative])],
                utterances=[
                    {"start": 0.0, "end": 1.25, "transcript": "First."},
                    {"start": 1.25, "end": 2.5, "transcript": "Second."},
                ],
            )
        )

        result = model.normalize_response(response, audio_start_seconds=8.0, audio_end_seconds=10.5)

        self.assertEqual(result.provider, "deepgram")
        self.assertEqual(result.text, "First. Second.")
        self.assertEqual(result.segments[0].start_seconds, 8.0)
        self.assertEqual(result.segments[-1].end_seconds, 10.5)

    def test_deepgram_sentences_are_preferred_to_utterances(self):
        model = object.__new__(DeepgramSTTModel)
        response = construct_type(type_=ListenV1Response, object_={"results": {
            "channels": [{"alternatives": [{
                "transcript": "First. Second.",
                "paragraphs": {"transcript": "First. Second.", "paragraphs": [{
                    "start": 0.0, "end": 2.5, "num_words": 2, "sentences": [
                        {"text": "First.", "start": 0.0, "end": 1.25},
                        {"text": "Second.", "start": 1.5, "end": 2.5},
                    ]}]},
            }]}],
            "utterances": [{"start": 0.0, "end": 2.5, "transcript": "First. Second."}],
        }})

        result = model.normalize_response(response, audio_start_seconds=8.0, audio_end_seconds=10.5)

        self.assertEqual([(s.text, s.start_seconds, s.end_seconds) for s in result.segments],
                         [("First.", 8.0, 9.25), ("Second.", 9.5, 10.5)])

    def test_whisper_api_segments_are_normalized(self):
        model = object.__new__(APIWhisperSTTModel)
        response = TranscriptionVerbose.construct(text="First. Second.", segments=[
            TranscriptionSegment.construct(id=0, start=0.0, end=1.0, text=" First."),
            TranscriptionSegment.construct(id=1, start=1.5, end=2.5, text=" Second."),
        ])

        result = model.normalize_response(response, audio_start_seconds=8.0, audio_end_seconds=10.5)

        self.assertEqual([(s.text, s.start_seconds, s.end_seconds) for s in result.segments],
                         [("First.", 8.0, 9.0), ("Second.", 9.5, 10.5)])

    def test_only_sensevoice_times_are_estimates(self):
        response = {"text": "First. Second.", "segments": []}
        self.assertFalse(object.__new__(SenseVoiceSTTModel).normalize_response(response).exact_times)
        self.assertTrue(object.__new__(WhisperSTTModel).normalize_response(response).exact_times)


if __name__ == "__main__":
    unittest.main()
