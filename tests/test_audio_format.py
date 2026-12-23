"""Tests for converting captured audio to 16 kHz mono."""

import os
import queue
import tempfile
import unittest
import wave
from types import SimpleNamespace

import numpy as np

from transcribe.audio import audio_format
from transcribe.audio.audio_recorder import BaseRecorder


def tone(frequency, sample_rate, seconds=1.0, amplitude=16000):
    times = np.arange(int(sample_rate * seconds)) / sample_rate
    return (np.sin(2 * np.pi * frequency * times) * amplitude).astype("<i2")


def samples_of(pcm):
    return np.frombuffer(pcm, dtype="<i2").astype(float)


def loudness(samples):
    return np.sqrt(np.mean(samples[500:-500] ** 2))


class TestTo16kMono(unittest.TestCase):
    def test_channels_are_averaged(self):
        stereo = np.tile(np.array([8000, 4000], dtype="<i2"), 48000).tobytes()

        converted = samples_of(audio_format.to_16k_mono(stereo, 48000, 2))

        self.assertEqual(converted.size, 16000)
        self.assertTrue(np.all(np.abs(converted - 6000) <= 1))

    def test_length_and_pitch_are_kept(self):
        for sample_rate in (8000, 32000, 44100, 48000, 96000):
            with self.subTest(sample_rate=sample_rate):
                converted = samples_of(audio_format.to_16k_mono(tone(440, sample_rate).tobytes(), sample_rate, 1))
                self.assertEqual(converted.size, 16000)
                self.assertEqual(np.argmax(np.abs(np.fft.rfft(converted))), 440)

    def test_sound_above_8khz_does_not_fold_back_into_speech(self):
        for sample_rate in (44100, 48000):
            with self.subTest(sample_rate=sample_rate):
                hiss = audio_format.to_16k_mono(tone(11000, sample_rate).tobytes(), sample_rate, 1)
                speech = audio_format.to_16k_mono(tone(1000, sample_rate).tobytes(), sample_rate, 1)
                self.assertLess(loudness(samples_of(hiss)), 100)
                self.assertGreater(loudness(samples_of(speech)), 11000)

    def test_full_scale_audio_does_not_wrap_around(self):
        loud = np.repeat(np.array([32767, -32768] * 20, dtype="<i2"), 2400).tobytes()

        converted = samples_of(audio_format.to_16k_mono(loud, 48000, 1))

        self.assertGreater(converted[100:700].min(), 30000)
        self.assertLess(converted[900:1500].max(), -30000)

    def test_16k_mono_is_unchanged(self):
        data = tone(440, 16000).tobytes()
        self.assertEqual(audio_format.to_16k_mono(data, 16000, 1), data)

    def test_empty_and_incomplete_frames(self):
        self.assertEqual(audio_format.to_16k_mono(b"", 48000, 2), b"")
        self.assertEqual(audio_format.to_16k_mono(b"\x01\x00\x02", 48000, 2), b"")
        self.assertEqual(audio_format.to_16k_mono(b"\x01\x00\x02", 16000, 1), b"\x01\x00")


class TestRecorderConversion(unittest.TestCase):
    def test_phrases_are_queued_as_16k_mono_and_recorded_in_device_format(self):
        captured = {}
        recorder = BaseRecorder.__new__(BaseRecorder)
        recorder.source = SimpleNamespace(SAMPLE_RATE=48000, SAMPLE_WIDTH=2, channels=2)
        recorder.source_name = "Speaker"
        recorder.enabled = True
        recorder.config = {"General": {"stt": "whisper", "transcript_audio_duration_seconds": 3}}
        recorder.recorder = SimpleNamespace(listen_in_background=lambda **kwargs: captured.update(kwargs))
        stereo = np.repeat(tone(440, 48000), 2).tobytes()
        audio_queue = queue.Queue()

        with tempfile.TemporaryDirectory() as folder:
            recorder.audio_file_name = os.path.join(folder, "speaker.wav")
            recorder.record_audio(audio_queue)
            captured["callback"](None, SimpleNamespace(get_raw_data=lambda: stereo, sample_rate=48000))
            recorder.write_wav_data_to_file()
            with wave.open(recorder.audio_file_name, "rb") as recording:
                self.assertEqual((recording.getframerate(), recording.getnchannels()), (48000, 2))
                self.assertEqual(recording.readframes(recording.getnframes()), stereo)

        source_name, data, _ = audio_queue.get_nowait()
        self.assertEqual(source_name, "Speaker")
        self.assertEqual(len(data), 32000)      # one second


if __name__ == "__main__":
    unittest.main()
