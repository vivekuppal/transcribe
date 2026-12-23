"""Tests for when a response is requested."""

import queue
import threading
import time
import unittest
from datetime import datetime, timedelta
from unittest.mock import patch

import numpy as np

import transcribe.audio.speech_recognition as sr
from transcribe.llm import gpt_responder
from transcribe.conversation.audio_transcriber import WhisperTranscriber

from transcribe.conversation.transcriber import TranscriberInterface
from transcribe.audio.audio_recorder import BaseRecorder
from tests.test_source_workers import FakeConversation, FakeModel, phrase

NOW = datetime(2026, 1, 1)


def wait_until(condition, timeout=5):
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("timed out")
        time.sleep(0.002)


class FakeTranscriber:
    """Has the text that the test says it has."""
    has_finished_text = TranscriberInterface.has_finished_text
    mark_text_as_read = TranscriberInterface.mark_text_as_read

    unread_since = None

    def change(self):
        if self.unread_since is None:
            self.unread_since = time.monotonic()


class SlowTranscriber(FakeTranscriber):
    """Nobody pauses."""

    def has_finished_text(self, speaking):
        return False


class TestResponder(unittest.TestCase):
    def start(self, transcriber, interval, enabled=True):
        patcher = patch.object(gpt_responder, "POLL_SECONDS", 0.005)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.transcriber = transcriber
        self.requests = []
        self.responder = gpt_responder.GPTResponder.__new__(gpt_responder.GPTResponder)
        self.responder.enabled = enabled
        self.responder.llm_response_interval = interval
        self.request_seconds = 0

        def generate():
            self.requests.append(time.monotonic())
            time.sleep(self.request_seconds)

        self.responder.generate_response_from_transcript = generate
        threading.Thread(target=self.responder.respond_to_transcriber, args=(transcriber,), daemon=True).start()
        self.started = time.monotonic()

    def test_finished_text_gets_a_response_immediately(self):
        self.start(FakeTranscriber(), interval=60)
        time.sleep(0.05)
        self.assertEqual(self.requests, [])

        self.transcriber.change()
        wait_until(lambda: self.requests)

    def test_requests_are_an_interval_apart(self):
        self.start(FakeTranscriber(), interval=0.4)
        self.transcriber.change()
        wait_until(lambda: self.requests)
        self.transcriber.change()
        wait_until(lambda: len(self.requests) == 2)

        self.assertGreaterEqual(self.requests[1] - self.requests[0], 0.39)
        time.sleep(0.5)
        self.assertEqual(len(self.requests), 2)     # there is no new text

    def test_new_interval_is_used_immediately(self):
        self.start(FakeTranscriber(), interval=60)
        self.transcriber.change()
        wait_until(lambda: self.requests)
        self.transcriber.change()
        time.sleep(0.05)
        self.responder.update_response_interval(0.01)

        wait_until(lambda: len(self.requests) == 2)

    def test_speech_without_pauses_gets_a_response_after_the_interval(self):
        self.start(SlowTranscriber(), interval=0.3)
        self.transcriber.change()
        wait_until(lambda: self.requests)

        self.assertGreaterEqual(self.requests[0] - self.started, 0.29)

    def test_text_that_is_cleared_gets_no_response(self):
        self.start(SlowTranscriber(), interval=0.2)
        self.transcriber.change()
        time.sleep(0.05)
        self.transcriber.mark_text_as_read()
        time.sleep(0.3)
        self.assertEqual(self.requests, [])

        self.transcriber.change()
        wait_until(lambda: self.requests)

    def test_text_after_a_clear_waits_for_its_own_interval(self):
        self.start(SlowTranscriber(), interval=0.4)
        self.transcriber.change()
        time.sleep(0.3)
        self.transcriber.mark_text_as_read()
        self.transcriber.change()
        changed_at = time.monotonic()
        wait_until(lambda: self.requests)

        self.assertGreaterEqual(self.requests[0] - changed_at, 0.39)

    def test_time_of_a_slow_request_counts_for_text_that_waits(self):
        self.start(SlowTranscriber(), interval=0.3)
        self.request_seconds = 0.8
        self.transcriber.change()
        wait_until(lambda: self.requests)
        time.sleep(0.1)
        self.transcriber.change()       # waits for more than an interval when the request ends
        wait_until(lambda: len(self.requests) == 2)

        self.assertLess(self.requests[1] - self.requests[0], 0.8 + 0.2)

    def test_text_from_before_responses_were_enabled_gets_none(self):
        self.start(FakeTranscriber(), interval=60, enabled=False)
        self.transcriber.change()
        wait_until(lambda: self.transcriber.unread_since is None)
        self.responder.enabled = True
        time.sleep(0.05)
        self.assertEqual(self.requests, [])

        self.transcriber.change()
        wait_until(lambda: self.requests)


class TestFinishedText(unittest.TestCase):
    def setUp(self):
        self.model = FakeModel()
        self.transcriber = WhisperTranscriber(None, None, self.model, FakeConversation(), {
            "General": {"clear_transcript_periodically": False, "clear_transcript_interval_seconds": 90}})
        self.audio_queue = queue.Queue()
        threading.Thread(target=self.transcriber.transcribe_audio_queue, args=(self.audio_queue,), daemon=True).start()

    def speak(self, source, number, seconds=0):
        self.audio_queue.put((source, phrase(number), NOW + timedelta(seconds=seconds)))

    def test_text_is_finished_after_the_person_stops(self):
        self.assertFalse(self.transcriber.has_finished_text(set()))
        self.speak("Speaker", 1)
        wait_until(lambda: self.transcriber.has_finished_text(set()))

        self.assertFalse(self.transcriber.has_finished_text({"Speaker"}))
        self.assertTrue(self.transcriber.has_finished_text({"You"}))       # starts to answer
        self.transcriber.mark_text_as_read()
        self.assertFalse(self.transcriber.has_finished_text(set()))
        self.assertIsNone(self.transcriber.unread_since)

    def test_text_is_not_finished_while_audio_waits(self):
        self.speak("Speaker", 1)
        wait_until(lambda: self.transcriber.has_finished_text(set()))
        release = self.model.hold(1)        # the next request has all audio of the phrase
        self.speak("Speaker", 2, seconds=3)
        self.assertFalse(self.transcriber.has_finished_text(set()))
        wait_until(lambda: len(self.model.requests) == 2)
        self.assertFalse(self.transcriber.has_finished_text(set()))
        release.set()

        wait_until(lambda: self.transcriber.has_finished_text(set()))

    def test_text_of_a_new_phrase_does_not_hide_unread_text(self):
        self.speak("Speaker", 1)
        wait_until(lambda: self.transcriber.has_finished_text(set()))
        self.model.answer = lambda numbers: ""      # noise
        self.speak("Speaker", 2, seconds=60)

        wait_until(lambda: len(self.model.requests) == 2 and self.transcriber.has_finished_text(set()))

    def test_response_covers_the_text_of_somebody_who_still_speaks(self):
        self.speak("Speaker", 1)
        self.speak("You", 2)
        wait_until(lambda: self.transcriber.has_finished_text({"You"}) and self.transcriber.has_finished_text({"Speaker"}))
        self.transcriber.mark_text_as_read()        # for the response to the speaker, while the user speaks

        self.model.answer = lambda numbers: "word2"     # the last piece adds no words
        self.speak("You", 3, seconds=3)
        wait_until(lambda: len(self.model.requests) == 3 and not self.transcriber._sources["You"].queue.unfinished_tasks)
        self.assertFalse(self.transcriber.has_finished_text(set()))

        self.model.answer = lambda numbers: "word2 word3"       # there are new words
        self.speak("You", 4, seconds=6)
        wait_until(lambda: self.transcriber.has_finished_text(set()))
        self.assertFalse(self.transcriber.has_finished_text({"You"}))

    def test_unread_since_is_the_first_change(self):
        self.speak("Speaker", 1)
        wait_until(lambda: self.transcriber.has_finished_text(set()))
        first = self.transcriber.unread_since
        self.speak("Speaker", 2, seconds=3)
        self.speak("You", 3)
        wait_until(lambda: len(self.model.requests) == 3 and self.transcriber.has_finished_text({"Speaker"}))
        self.assertEqual(self.transcriber.unread_since, first)

        self.transcriber.clear_transcript_data()
        self.assertIsNone(self.transcriber.unread_since)

    def test_cleared_text_is_not_new(self):
        self.speak("Speaker", 1)
        wait_until(lambda: self.transcriber.has_finished_text(set()))
        self.transcriber.clear_transcript_data()

        self.assertFalse(self.transcriber.has_finished_text(set()))
        self.assertIsNone(self.transcriber.unread_since)


class TestSpeechDetection(unittest.TestCase):
    """Speech is known to the recorder, which cuts it into pieces."""

    def listen(self, *parts):
        """Capture (seconds, is speech) parts. Returns the state of the recorder after each 0.1 s,
        and when the pieces arrived."""
        steps = [np.full(1600, 5000 if speech else 0, dtype="<i2").tobytes()
                 for seconds, speech in parts for _ in range(round(seconds * 10))]
        states, pieces = [], []

        class Source(sr.AudioSource):
            SAMPLE_RATE, SAMPLE_WIDTH, CHUNK, channels = 16000, 2, 1600, 1

            def __init__(self):
                self.stream = self

            def __enter__(self):
                return self

            def __exit__(self, *_):
                pass

            def read(self, _):
                states.append(recorder.is_speaking)
                if len(states) > len(steps):
                    stop(wait_for_stop=False)
                    done.set()
                    return bytes(3200)
                return steps[len(states) - 1]

        class Pieces:
            def put_nowait(self, _):
                pieces.append((len(states), recorder.is_speaking))

        done, ready = threading.Event(), threading.Event()
        recorder = BaseRecorder.__new__(BaseRecorder)
        recorder.recorder = sr.Recognizer()
        recorder.recorder.dynamic_energy_threshold = False
        recorder.source, recorder.source_name = Source(), "You"
        recorder.enabled, recorder.audio_file_name = True, None
        recorder.config = {"General": {"stt": "whisper", "transcript_audio_duration_seconds": 3}}
        original = recorder.source.__class__.__enter__
        recorder.source.__class__.__enter__ = lambda source: (ready.wait(5), original(source))[1]
        stop = recorder.record_audio(Pieces())
        ready.set()
        self.assertTrue(done.wait(5))
        return states, pieces

    def test_speech_ends_with_a_pause(self):
        states, pieces = self.listen((1, False), (1.5, True), (2, False))

        first, last = states.index(True), len(states) - 1 - states[::-1].index(True)
        self.assertAlmostEqual(first, 11, delta=1)
        self.assertAlmostEqual(last, 34, delta=1)       # after a pause of 0.8 seconds
        self.assertEqual([speaking for _, speaking in pieces], [True])      # the piece is there first

    def test_speech_goes_on_when_a_piece_is_cut(self):
        states, pieces = self.listen((7, True), (2, False))

        self.assertEqual(len(pieces), 3)
        self.assertTrue(all(states[1:78]))
        self.assertFalse(states[82])

    def test_speech_that_ends_where_it_is_cut(self):
        states, pieces = self.listen((3.1, True), (2, False))

        self.assertEqual(len(pieces), 1)
        self.assertFalse(states[42])

    def test_short_noise_is_not_speech(self):
        states, pieces = self.listen((1, False), (0.1, True), (2, False))

        self.assertEqual(pieces, [])
        self.assertFalse(states[22])


if __name__ == "__main__":
    unittest.main()
