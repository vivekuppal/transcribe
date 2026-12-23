"""Tests that Whisper does not invent text for noise, and that no speech is lost because of it."""

import contextlib
import importlib.util
import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from transcribe.stt import speech as speech_finder, whisper_local
from transcribe.stt.whisper_faster import FasterWhisperSTTModel
from transcribe.stt.whisper_local import WhisperSTTModel

RATE = 16000
ENGLISH_FILE = os.path.join(os.path.dirname(__file__), "english.wav")
REPEATED = 10.2         # compression ratio of one sentence 14 times


def segment(text, start=0.0, end=2.0, ratio=1.0, no_speech=0.1, temperature=0, probability=-0.2):
    return {"id": 0, "text": text, "start": start, "end": end, "compression_ratio": ratio, "no_speech_prob": no_speech,
            "temperature": temperature, "avg_logprob": probability}


def noises(seconds):
    """Different kinds of noise with the same volume."""
    random = np.random.default_rng(1)
    count = int(seconds * RATE)
    times = np.arange(count) / RATE
    white = random.standard_normal(count)
    frequencies = np.maximum(np.fft.rfftfreq(count, 1 / RATE), 1)
    clicks = white * 0.02
    for start in range(1000, count - 500, 4000):
        clicks[start:start + 500] += random.standard_normal(500) * np.exp(-np.arange(500) / 60)
    kinds = {
        "white": white,
        "pink": np.fft.irfft(np.fft.rfft(white) / frequencies ** 0.5, count),
        "brown": np.fft.irfft(np.fft.rfft(white) / frequencies, count),
        "hum": np.sin(2 * np.pi * 50 * times) + np.sin(2 * np.pi * 150 * times) / 3,
        "clicks": clicks,
    }
    return {name: (samples / samples.std() * 0.04).astype(np.float32) for name, samples in kinds.items()}


class TestInventedText(unittest.TestCase):
    def engines(self, segments):
        """Both local engines, with a library that returns these segments."""
        whisper = WhisperSTTModel.__new__(WhisperSTTModel)
        whisper.lang, whisper.audio_model = "en", MagicMock()
        whisper.audio_model.transcribe.return_value = {
            "text": "".join(item["text"] for item in segments), "segments": segments, "language": "en"}
        faster = FasterWhisperSTTModel.__new__(FasterWhisperSTTModel)
        faster.lang, faster.device, faster.audio_model = "en", "cpu", MagicMock()
        faster.audio_model.transcribe.side_effect = lambda *_, **__: (
            iter([SimpleNamespace(**item) for item in segments]), SimpleNamespace(language="en"))
        return whisper, faster

    def check(self, speech, segments, expected):
        for model in self.engines(segments):
            with self.subTest(provider=model.provider), patch.object(whisper_local, "find_speech", return_value=speech):
                result = model.normalize_response(model.transcribe_pcm(bytes(3200)))
                self.assertEqual(result.text, expected)
                self.assertEqual("".join(item.text for item in result.segments).replace(" ", ""), expected.replace(" ", ""))

    def test_repeated_text_without_speech_is_dropped(self):
        self.check([], [segment(" A little bit more.", ratio=REPEATED), segment(" A little bit more.", ratio=REPEATED)], "")

    def test_limits_without_speech(self):
        for ratio, no_speech, is_kept in ((1.0, 0.79, True), (1.0, 0.8, True), (1.0, 0.81, False),
                                          (2.39, 0.1, True), (2.4, 0.1, True), (2.41, 0.1, False)):
            with self.subTest(ratio=ratio, no_speech=no_speech):
                self.check([], [segment(" Yes.", ratio=ratio, no_speech=no_speech)], "Yes." if is_kept else "")

    def test_short_quiet_word_that_the_detection_misses_is_kept(self):
        self.check([], [segment(" No.", ratio=0.27, no_speech=0.71)], "No.")

    def test_text_at_the_time_of_speech_is_kept_whatever_whisper_says(self):
        self.check([(0.5, 1.0)], [segment(" No no no.", ratio=REPEATED, no_speech=0.99)], "No no no.")

    def test_only_the_text_of_the_noise_is_dropped(self):
        self.check([(5.0, 7.0)], [segment(" Invented.", 0, 5, no_speech=0.9), segment(" Hello.", 5, 7, no_speech=0.9),
                                  segment(" Invented.", 7, 9, no_speech=0.9)], "Hello.")

    def test_nothing_is_dropped_if_speech_is_not_known(self):
        self.check(None, [segment(" Hello.", ratio=REPEATED, no_speech=0.99)], "Hello.")
        with patch.object(speech_finder.importlib.util, "find_spec", return_value=None):
            self.assertIsNone(speech_finder.find_speech(np.zeros(RATE, np.float32)))

    def check_tries(self, speech, results, expected_text, expected_temperatures, seconds=1, file=None):
        """The library returns these results one after the other."""
        for model in self.engines([]):
            library = model.audio_model.transcribe
            library.side_effect = [{"text": "".join(item["text"] for item in segments), "segments": segments,
                                    "language": "en"} for segments in results]
            if model.provider == "faster-whisper":
                library.side_effect = [(iter([SimpleNamespace(**item) for item in segments]),
                                        SimpleNamespace(language="en")) for segments in results]
            with self.subTest(provider=model.provider, speech=speech), \
                    patch.object(whisper_local, "find_speech", return_value=speech):
                result = model.get_transcription(file) if file else model.transcribe_pcm(bytes(2 * RATE * seconds))
                self.assertEqual(result["text"], expected_text)
                self.assertEqual([call.kwargs["temperature"] for call in library.call_args_list],
                                 expected_temperatures)

    def test_it_only_tries_again_if_text_repeats_while_somebody_speaks(self):
        repeated, better = [segment(" Yes. Yes.", ratio=2.41)], [segment(" Yes.", temperature=0.6)]
        for speech in ([(0, 1)], None):
            self.check_tries(speech, [repeated, better], " Yes.", [0, (0, 0.6, 0.9)])
            self.check_tries(speech, [[segment(" Yes.", ratio=2.4)]], " Yes.", [0])
        self.check_tries([], [repeated], "", [0])

    def test_unlikely_text_of_the_first_try_is_kept(self):
        self.check_tries([(0, 1)], [[segment(" Quiet words.", probability=-1.5)]], " Quiet words.", [0])

    def test_unlikely_text_of_a_later_try_is_dropped(self):
        repeated = [segment(" Yes. Yes.", ratio=REPEATED)]
        for temperature, probability, text in ((0.6, -1.0, " Yes."), (0.6, -1.01, ""), (0.9, -3.7, ""), (0, -1.5, " Yes.")):
            with self.subTest(temperature=temperature, probability=probability):
                again = [segment(" Yes.", temperature=temperature, probability=probability)]
                self.check_tries([(0, 1)], [repeated, again], text, [0, (0, 0.6, 0.9)])

    def test_files_are_transcribed_as_before(self):
        """Whatever the length is: live audio can be longer than a file."""
        unlikely = [segment(" Yes.", temperature=0.9, probability=-1.5)]
        with patch.object(WhisperSTTModel, "_read_file", return_value=np.zeros(RATE, np.float32)), \
                patch.object(FasterWhisperSTTModel, "_read_file", return_value=np.zeros(RATE, np.float32)):
            self.check_tries([(0, 1)], [unlikely], " Yes.", [(0, 0.6, 0.9)], file="short.wav")
        for seconds in (1, 40):
            self.check_tries([(0, 1)], [unlikely], " Yes.", [0], seconds=seconds)


@unittest.skipIf(importlib.util.find_spec("faster_whisper") is None, "faster-whisper is not installed")
class TestFindSpeech(unittest.TestCase):
    """With the real detection. It is a part of the package and needs no download."""

    @classmethod
    def setUpClass(cls):
        from faster_whisper import decode_audio     # pylint: disable=import-outside-toplevel
        with contextlib.suppress(OSError):
            cls.speech = decode_audio(ENGLISH_FILE)

    def test_noise_and_silence_are_not_speech(self):
        for seconds in (1, 6):
            for name, samples in {**noises(seconds), "silence": np.zeros(seconds * RATE, np.float32)}.items():
                with self.subTest(name, seconds=seconds):
                    self.assertEqual(speech_finder.find_speech(samples), [])

    def test_speech_is_found_at_different_volumes(self):
        for volume in (1, 0.1, 0.01):
            with self.subTest(volume=volume):
                self.assertTrue(speech_finder.find_speech(self.speech * np.float32(volume)))

    def test_speech_is_found_between_noise(self):
        noise = noises(4)["pink"] * np.float32(0.2)
        (start, *_), *_ = found = speech_finder.find_speech(np.concatenate([noise, self.speech, noise]))
        end = found[-1][1]
        self.assertGreater(start, 3)
        self.assertLess(end, 4 + self.speech.size / RATE + 1)


if __name__ == "__main__":
    unittest.main()
