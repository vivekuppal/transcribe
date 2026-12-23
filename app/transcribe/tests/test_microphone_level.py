"""Tests that speech from the microphone is captured whatever the background noise is."""

import unittest

import numpy as np

import custom_speech_recognition as sr
from sdk.audio_recorder import MicrophoneRecognizer

RATE = 16000
RANDOM = np.random.default_rng(1)


def noise(seconds, level, exponent=0.5):
    """With an exponent of 1, most of it is a rumble."""
    count = int(seconds * RATE)
    frequencies = np.maximum(np.fft.rfftfreq(count, 1 / RATE), 20)
    samples = np.fft.irfft(np.fft.rfft(RANDOM.standard_normal(count)) / frequencies ** exponent, count)
    return samples / samples.std() * level


def voice(seconds, level):
    """A tone with overtones, in syllables of 0.2 s with short gaps."""
    times = np.arange(int(seconds * RATE)) / RATE
    samples = sum(np.sin(2 * np.pi * 150 * overtone * times) / overtone for overtone in range(1, 12))
    samples = samples * (times % 0.3 < 0.2)
    return samples / samples.std() * level


class Source(sr.AudioSource):
    SAMPLE_RATE, SAMPLE_WIDTH, CHUNK = RATE, 2, 1024

    def __init__(self, *parts):     # pylint: disable=super-init-not-called
        self.data = np.concatenate(parts).clip(-32768, 32767).astype("<i2").tobytes()
        self.position = 0
        self.stream = self

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def read(self, count):
        block = self.data[self.position:self.position + 2 * count]
        self.position += 2 * count
        if not block:
            raise EOFError
        return block


def captured_seconds(start, audio):
    """Seconds of audio that are captured, after a start of 1 s."""
    recognizer = MicrophoneRecognizer()
    recognizer.adjust_for_ambient_noise(Source(start))
    source, seconds = Source(audio), 0
    while True:
        try:
            seconds += len(recognizer.listen(source, timeout=1, phrase_time_limit=3).get_raw_data()) / 2 / RATE
        except sr.WaitTimeoutError:
            pass
        except EOFError:
            return seconds


class TestMicrophoneLevel(unittest.TestCase):
    def test_speech_is_captured_whatever_happens_at_the_start(self):
        background = noise(12, 300)
        audio = background + np.concatenate([np.zeros(2 * RATE), voice(8, 900), np.zeros(2 * RATE)])
        for name, start in (("silence", np.zeros(RATE)), ("noise", noise(1, 300)), ("speech", voice(1, 900) + noise(1, 300)),
                            ("loud speech", voice(1, 6000))):
            with self.subTest(start=name):
                self.assertGreater(captured_seconds(start, audio), 7.5)

    def test_quiet_microphone(self):
        audio = np.concatenate([noise(2, 10), voice(6, 120) + noise(6, 10), noise(2, 10)])
        self.assertGreater(captured_seconds(noise(1, 10), audio), 5.5)

    def test_noise_is_not_captured(self):
        for level in (20, 300, 900):
            for exponent in (0, 0.5, 1):
                with self.subTest(level=level, exponent=exponent):
                    self.assertEqual(captured_seconds(noise(1, level, exponent), noise(20, level, exponent)), 0)

    def test_noise_that_starts_later_is_captured_only_for_a_while(self):
        audio = np.concatenate([noise(5, 20), noise(40, 300)])
        self.assertLess(captured_seconds(noise(1, 20), audio), 10)


if __name__ == "__main__":
    unittest.main()
