"""Tests for live transcription behavior inside AudioTranscriber."""

import datetime
import unittest
from types import SimpleNamespace

from transcribe.conversation.audio_transcriber import WhisperTranscriber


class FakeSource:
    SAMPLE_RATE = 10
    SAMPLE_WIDTH = 2
    channels = 1


class FakeConversation:
    def __init__(self):
        self.updates = []
        self.cleared = False

    def update_conversation(self, persona, time_spoken, text, update_previous=False):
        self.updates.append(
            {
                "persona": persona,
                "time_spoken": time_spoken,
                "text": text,
                "update_previous": update_previous,
            }
        )

    def clear_conversation_data(self):
        self.cleared = True


class TestAudioTranscriberLiveBehavior(unittest.TestCase):
    def setUp(self):
        self.conversation = FakeConversation()
        self.transcriber = WhisperTranscriber(
            FakeSource(),
            FakeSource(),
            model=SimpleNamespace(supports_concurrent_requests=False),
            convo=self.conversation,
            config={
                "General": {
                    "clear_transcript_periodically": False,
                    "clear_transcript_interval_seconds": 90,
                    "live_transcription_window_seconds": 0.1,
                    "live_transcription_commit_seconds": 10,
                    "live_transcription_mutable_tail_seconds": 5,
                    "live_transcription_stability_passes": 2,
                }
            },
        )

    def test_audio_buffer_is_trimmed_by_configured_window(self):
        source = self.transcriber._sources["You"]
        audio = bytes(range(200)) * 64      # 0.4 s of 16 kHz mono 16-bit audio

        source.add(audio, datetime.datetime(2026, 1, 1), self.transcriber._window_bytes)

        self.assertEqual(source.audio, audio[-3200:])       # the last 0.1 s
        self.assertAlmostEqual(source.start_seconds, 0.3)

    def test_update_transcript_can_force_insert_or_update(self):
        now = datetime.datetime.utcnow()

        self.transcriber.update_transcript("You", "first", now, update_previous=False)
        self.transcriber.update_transcript("You", "first corrected", now, update_previous=True)

        self.assertFalse(self.conversation.updates[0]["update_previous"])
        self.assertTrue(self.conversation.updates[1]["update_previous"])

    def test_clear_transcript_data_resets_live_state_and_audio_window(self):
        source = self.transcriber._sources["You"]
        source.add(b"1234" * 1000, datetime.datetime(2026, 1, 1), self.transcriber._window_bytes)
        self.transcriber.live_transcript_manager.process_hypothesis(
            "You",
            _hypothesis("hello"),
            new_phrase=True,
        )

        self.transcriber.clear_transcript_data()

        self.assertEqual(source.audio, b"")
        self.assertEqual(source.start_seconds, 0.0)
        self.assertTrue(self.conversation.cleared)


def _hypothesis(text):
    from transcribe.stt.transcription_result import TranscriptionHypothesis

    return TranscriptionHypothesis(provider="test", text=text)


if __name__ == "__main__":
    unittest.main()
