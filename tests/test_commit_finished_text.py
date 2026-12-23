"""Tests for keeping requests short while somebody speaks without a pause."""

import math
import unittest
from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np

from transcribe.conversation.audio_transcriber import BYTES_PER_SECOND, WhisperTranscriber
from transcribe.stt.transcription_result import TranscriptSegment, TranscriptionHypothesis

WORD_SECONDS = 0.5
SENTENCE_WORDS = 6
NOW = datetime(2026, 1, 1)


def speech(words):
    """Audio with one level per word, and a pause of 0.1 s after each sentence."""
    audio = np.repeat(np.arange(1, words + 1, dtype="<i2") * 50, int(WORD_SECONDS * 16000))
    sentence = int(SENTENCE_WORDS * WORD_SECONDS * 16000)
    for end in range(sentence, audio.size + 1, sentence):
        audio[end - 1600:end] = 0
    return audio.tobytes()


def text_of(words, full_stop="."):
    return " ".join(f"word{n}{full_stop if n % SENTENCE_WORDS == 0 else ''}" for n in range(1, words + 1))


class FakeEngine:
    """Recognizes the words of speech(), with times that are wrong by a fixed error."""
    supports_concurrent_requests = False

    def __init__(self, exact_times=True, full_stop=".", time_error=0.0, change_times=None):
        self.exact_times = exact_times
        self.full_stop = full_stop
        self.change_times = change_times
        self.time_error = time_error
        self.request_seconds = []

    def transcribe_pcm(self, pcm):
        self.request_seconds.append(len(pcm) / BYTES_PER_SECOND)
        samples = np.frombuffer(pcm, dtype="<i2")
        words = []
        for level in np.unique(samples[samples > 0]):
            places = np.flatnonzero(samples == level)
            if places.size > 2400:      # shorter pieces of a word are not recognized
                words.append((int(level) // 50, places[0] / 16000, places[-1] / 16000))
        return words

    def process_response(self, response):
        return " ".join(self.word(number) for number, _, _ in response)

    def word(self, number):
        return f"word{number}{self.full_stop if number % SENTENCE_WORDS == 0 else ''}"

    def normalize_response(self, response, audio_start_seconds, audio_end_seconds):
        segments = []
        for number, start, end in response:
            if not segments or segments[-1][0] != (number - 1) // SENTENCE_WORDS:
                segments.append([(number - 1) // SENTENCE_WORDS, start, end, []])
            segments[-1][2] = end
            segments[-1][3].append(self.word(number))
        times = [(audio_start_seconds + start + self.time_error, audio_start_seconds + end + self.time_error)
                 for _, start, end, _ in segments]
        if self.change_times:
            times = self.change_times(times)
        return TranscriptionHypothesis(
            "fake", self.process_response(response),
            [TranscriptSegment(index, *times[index], " ".join(segment[3])) for index, segment in enumerate(segments)],
            audio_start_seconds, audio_end_seconds, self.exact_times)


class TestCommitFinishedText(unittest.TestCase):
    def transcribe(self, engine, words, **settings):
        """Transcribe speech that arrives in pieces of 3 seconds. Returns the transcript rows."""
        self.rows = []

        def update(persona, time_spoken, text, update_previous):
            if update_previous and self.rows:
                self.rows.pop()
            self.rows.append(text)

        conversation = SimpleNamespace(update_conversation=update, clear_conversation_data=lambda: self.rows.clear())
        self.transcriber = WhisperTranscriber(None, None, engine, conversation, {"General": {
            "clear_transcript_periodically": False, "clear_transcript_interval_seconds": 90, **settings}})
        self.source = self.transcriber._sources["You"]
        audio = speech(words)
        for start in range(0, len(audio), 3 * BYTES_PER_SECOND):
            self.source.add(audio[start:start + 3 * BYTES_PER_SECOND],
                            NOW + timedelta(seconds=start / BYTES_PER_SECOND), self.transcriber._window_bytes)
            self.transcriber._transcribe_pending("You")
        return self.rows

    def test_two_minutes_of_speech_stay_in_one_row_with_short_requests(self):
        for time_error in (-0.3, 0.0, 0.3):
            with self.subTest(time_error=time_error):
                engine = FakeEngine(time_error=time_error)
                self.assertEqual(self.transcribe(engine, 240), [text_of(240)])
                self.assertLessEqual(max(engine.request_seconds), 15)

    def test_cut_is_in_the_pause_between_sentences(self):
        self.transcribe(FakeEngine(time_error=0.3), 24)
        self.assertGreater(self.source.start_seconds, 0)
        after_sentence = self.source.start_seconds % (SENTENCE_WORDS * WORD_SECONDS)
        self.assertGreater(after_sentence, 2.9)

    def test_speech_without_sentences_is_cut_later(self):
        engine = FakeEngine(full_stop="")
        self.assertEqual(self.transcribe(engine, 240), [text_of(240, full_stop="")])
        self.assertGreater(max(engine.request_seconds), 15)
        self.assertLessEqual(max(engine.request_seconds), 24)

    def test_estimated_times_are_not_used(self):
        engine = FakeEngine(exact_times=False)
        self.assertEqual(self.transcribe(engine, 120), [text_of(120)])
        self.assertEqual(max(engine.request_seconds), 30)

    def test_sentence_can_end_with_a_quote_or_bracket(self):
        for full_stop in ('."', ".\u201d", "?)", "\u3002\u300d"):
            with self.subTest(full_stop=full_stop):
                engine = FakeEngine(full_stop=full_stop)
                self.assertEqual(self.transcribe(engine, 120), [text_of(120, full_stop=full_stop)])
                self.assertLessEqual(max(engine.request_seconds), 15)

    def test_audio_is_kept_when_times_are_not_valid(self):
        cases = {
            "missing": lambda times: [(0.0, 0.0) for _ in times],
            "at the start": lambda times: [(self.source.start_seconds,) * 2 for _ in times],
            "before the audio": lambda times: [(start - 60, end - 60) for start, end in times],
            "after the audio": lambda times: times[:1] + [(start + 60, end + 60) for start, end in times[1:]],
            "not in order": lambda times: times[::-1],
            "end before start": lambda times: [(end, start) for start, end in times],
            "not a number": lambda times: [(math.nan, end) for _, end in times],
        }
        for name, change_times in cases.items():
            with self.subTest(name):
                engine = FakeEngine(change_times=change_times)
                self.assertEqual(self.transcribe(engine, 50), [text_of(50)])
                self.assertEqual(self.source.start_seconds, 0)

    def test_quietest_point_stays_inside_the_audio(self):
        self.transcribe(FakeEngine(), 6)
        self.assertEqual(self.source.end_seconds, 3)
        for start, end in ((-5, -1), (3.5, 9), (1.0, 1.01), (2.0, 1.0)):
            self.assertIsNone(self.source.quietest_point(start, end))
        self.assertAlmostEqual(self.source.quietest_point(2.5, 9), 2.95, delta=0.05)

    def test_can_be_turned_off(self):
        engine = FakeEngine()
        self.transcribe(engine, 120, live_transcription_commit_seconds=0)
        self.assertEqual(max(engine.request_seconds), 30)

    def test_clear_forgets_finished_text(self):
        self.transcribe(FakeEngine(), 48)
        self.assertGreater(self.source.start_seconds, 0)
        self.transcriber.clear_transcript_data()
        self.source.add(speech(6), datetime.utcnow() + timedelta(seconds=1), self.transcriber._window_bytes)
        self.transcriber._transcribe_pending("You")
        self.assertEqual(self.rows, [text_of(6)])

    def test_next_phrase_starts_a_new_row(self):
        self.transcribe(FakeEngine(), 48)
        self.source.add(speech(6), NOW + timedelta(seconds=60), self.transcriber._window_bytes)
        self.transcriber._transcribe_pending("You")
        self.assertEqual(self.rows, [text_of(48), text_of(6)])


if __name__ == "__main__":
    unittest.main()
