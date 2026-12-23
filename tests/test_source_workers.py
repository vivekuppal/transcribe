"""Tests for transcribing the microphone and the speaker on separate workers."""

import queue
import threading
import time
import unittest
from datetime import datetime, timedelta

import numpy as np

from transcribe.conversation.audio_transcriber import WhisperTranscriber
from transcribe.stt.transcription_result import TranscriptionHypothesis

NOW = datetime(2026, 1, 1)


def phrase(number, seconds=3):
    """Audio that can be recognized by its number."""
    return np.full(seconds * 16000, number, dtype="<i2").tobytes()


def numbers_in(pcm):
    """The numbers of the phrases in a request, in order."""
    samples = np.frombuffer(pcm, dtype="<i2")
    return [int(samples[i]) for i in range(0, samples.size, 48000)]


class FakeModel:
    """Engine that reports the requests it gets, and can be made to wait."""

    def __init__(self, concurrent=False, answer=None):
        self.supports_concurrent_requests = concurrent
        self.answer = answer or (lambda numbers: " ".join(f"word{number}" for number in numbers))
        self.requests = []
        self.started = queue.Queue()
        self.held = {}              # first number of a request -> event it waits for
        self.running = 0
        self.most_running = 0
        self.lock = threading.Lock()

    def hold(self, number):
        self.held[number] = threading.Event()
        return self.held[number]

    def transcribe_pcm(self, pcm):
        numbers = numbers_in(pcm)
        with self.lock:
            self.requests.append(numbers)
            self.running += 1
            self.most_running = max(self.most_running, self.running)
        self.started.put(numbers)
        if numbers[0] in self.held:
            self.held.pop(numbers[0]).wait(5)
        with self.lock:
            self.running -= 1
        return self.answer(numbers)

    def process_response(self, response):
        return response

    def normalize_response(self, response, audio_start_seconds, audio_end_seconds):
        return TranscriptionHypothesis("fake", response, [], audio_start_seconds, audio_end_seconds)


class FakeConversation:
    def __init__(self):
        self.rows = {"You": [], "Speaker": []}

    def update_conversation(self, persona, time_spoken, text, update_previous):
        if update_previous and self.rows[persona]:
            self.rows[persona].pop()
        self.rows[persona].append(text)

    def clear_conversation_data(self):
        self.rows = {"You": [], "Speaker": []}


class TestSourceWorkers(unittest.TestCase):
    def start(self, model):
        self.model = model
        self.conversation = FakeConversation()
        self.transcriber = WhisperTranscriber(None, None, model, self.conversation, {
            "General": {"clear_transcript_periodically": False, "clear_transcript_interval_seconds": 90}})
        self.audio_queue = queue.Queue()
        threading.Thread(target=self.transcriber.transcribe_audio_queue, args=(self.audio_queue,), daemon=True).start()

    def speak(self, source, number, seconds=0, start=NOW):
        self.audio_queue.put((source, phrase(number), start + timedelta(seconds=seconds)))

    def wait_until(self, condition):
        deadline = time.monotonic() + 5
        while not condition():
            self.assertLess(time.monotonic(), deadline, "timed out")
            time.sleep(0.005)

    def wait_until_waiting(self, source, count):
        """Wait until audio was handed to the worker of its source."""
        self.wait_until(lambda: self.transcriber._sources[source].queue.qsize() == count)

    def test_waiting_audio_goes_into_one_request(self):
        self.start(FakeModel())
        release = self.model.hold(1)
        self.speak("You", 1)
        self.model.started.get(timeout=5)
        for number in (2, 3, 4):
            self.speak("You", number, seconds=3 * (number - 1))
        self.wait_until_waiting("You", 3)
        release.set()

        self.wait_until(lambda: self.conversation.rows["You"] == ["word1 word2 word3 word4"])
        self.assertEqual(self.model.requests, [[1], [1, 2, 3, 4]])

    def test_slow_speaker_does_not_hold_back_the_microphone(self):
        self.start(FakeModel(concurrent=True))
        release = self.model.hold(1)
        self.speak("Speaker", 1)
        self.model.started.get(timeout=5)
        self.speak("You", 2)

        self.wait_until(lambda: self.conversation.rows["You"] == ["word2"])
        self.assertEqual(self.conversation.rows["Speaker"], [])
        release.set()
        self.wait_until(lambda: self.conversation.rows["Speaker"] == ["word1"])

    def test_local_engine_gets_one_request_at_a_time_and_both_sources_get_turns(self):
        def answer(numbers):
            time.sleep(0.02)
            return f"word{numbers[-1]}"

        self.start(FakeModel(answer=answer))
        for number in range(1, 200):
            self.speak("Speaker", number, seconds=3 * number)
        self.model.started.get(timeout=5)
        self.speak("You", 1000)

        self.wait_until(lambda: self.conversation.rows["You"])
        self.assertLess(len(self.model.requests), 10)
        self.assertEqual(self.model.most_running, 1)

    def test_long_backlog_loses_no_audio_and_keeps_overlap(self):
        self.start(FakeModel())
        release = self.model.hold(1)
        self.speak("Speaker", 1)
        self.model.started.get(timeout=5)
        for number in range(2, 41):         # two minutes
            self.speak("Speaker", number, seconds=3 * (number - 1))
        self.wait_until_waiting("Speaker", 39)
        release.set()

        everything = " ".join(f"word{number}" for number in range(1, 41))
        self.wait_until(lambda: self.conversation.rows["Speaker"] == [everything])
        requests = self.model.requests
        self.assertLess(len(requests), 12)
        self.assertLessEqual(max(len(request) for request in requests), 10)      # 30 seconds
        for previous, following in zip(requests[3:], requests[4:]):
            self.assertGreaterEqual(len(set(previous) & set(following)), 5)

    def test_pause_in_waiting_audio_starts_a_new_row(self):
        self.start(FakeModel())
        release = self.model.hold(1)
        self.speak("You", 1)
        self.model.started.get(timeout=5)
        self.speak("You", 2, seconds=3)
        self.speak("You", 3, seconds=20)
        self.wait_until_waiting("You", 2)
        release.set()

        self.wait_until(lambda: self.conversation.rows["You"] == ["word1 word2", "word3"])

    def test_phrase_without_text_at_first_does_not_replace_the_previous_row(self):
        for first_result in ("", "you"):        # Whisper often hears "you" in silence
            with self.subTest(first_result=first_result):
                self.start(FakeModel(answer=lambda numbers, first_result=first_result:
                                     first_result if numbers == [2] else f"word{numbers[-1]}"))
                self.speak("You", 1)
                self.wait_until(lambda: self.conversation.rows["You"] == ["word1"])
                self.speak("You", 2, seconds=20)
                self.wait_until(lambda: len(self.model.requests) == 2)
                self.speak("You", 3, seconds=23)

                self.wait_until(lambda: len(self.conversation.rows["You"]) == 2)
                self.assertEqual(self.conversation.rows["You"], ["word1", "word3"])

    def test_clear_discards_running_requests_and_waiting_audio(self):
        self.start(FakeModel())
        release = self.model.hold(1)
        now = datetime.utcnow()
        self.speak("You", 1, start=now)
        self.model.started.get(timeout=5)
        self.speak("You", 2, start=now)
        self.wait_until_waiting("You", 1)

        self.transcriber.clear_transcriber_context(self.audio_queue)
        self.speak("Speaker", 3, start=now)     # captured before the clear, delivered after it
        release.set()
        self.speak("You", 4, seconds=1, start=datetime.utcnow())

        self.wait_until(lambda: self.conversation.rows["You"])
        self.assertEqual(self.conversation.rows, {"You": ["word4"], "Speaker": []})
        self.assertEqual(self.model.requests, [[1], [4]])

    def test_worker_continues_after_a_failed_request(self):
        def answer(numbers):
            if numbers == [1]:
                raise RuntimeError("engine failed")
            return f"word{numbers[-1]}"

        self.start(FakeModel(answer=answer))
        self.speak("You", 1)
        self.wait_until(lambda: len(self.model.requests) == 1)
        self.speak("You", 2, seconds=3)

        self.wait_until(lambda: self.conversation.rows["You"] == ["word2"])
        self.assertEqual(self.model.requests[1], [1, 2])        # failed audio is sent again

    def test_audio_captured_while_paused_is_ignored(self):
        self.start(FakeModel())
        self.transcriber.set_transcription_enabled(False)
        self.speak("You", 1)
        self.wait_until(lambda: self.audio_queue.empty())
        self.wait_until_waiting("You", 0)
        time.sleep(0.05)
        self.transcriber.set_transcription_enabled(True)
        self.speak("You", 2, seconds=3)

        self.wait_until(lambda: self.conversation.rows["You"] == ["word2"])
        self.assertEqual(self.model.requests, [[2]])


if __name__ == "__main__":
    unittest.main()
