"""Audio format shared by capture and chunked speech to text: 16 kHz, mono, 16-bit PCM.

Speech to text engines work on 16 kHz mono audio. Converting each phrase once, when it is
captured, keeps the rolling buffers small (a 48 kHz stereo buffer is six times larger).
"""

from __future__ import annotations

from functools import lru_cache
import io
import wave

import numpy as np

SAMPLE_RATE = 16000
SAMPLE_WIDTH = 2
CHANNELS = 1

# Keep speech up to ~7 kHz and remove what would fold back above 8 kHz, the limit of 16 kHz audio.
_LOWPASS_CUTOFF_HZ = 7200


@lru_cache(maxsize=None)
def _lowpass_taps(sample_rate: int) -> np.ndarray:
    """Windowed-sinc low-pass filter, about 4 ms long."""
    cutoff = _LOWPASS_CUTOFF_HZ / sample_rate
    length = 4 * round(sample_rate / 1000) + 1
    positions = np.arange(length) - (length - 1) / 2
    taps = np.sinc(2 * cutoff * positions) * np.blackman(length)
    return (taps / taps.sum()).astype(np.float32)


def _resample(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    if sample_rate > SAMPLE_RATE:
        taps = _lowpass_taps(sample_rate)
        # Pad with the edge values so the start and end of a phrase are not faded out.
        padded = np.pad(samples, taps.size // 2, mode="edge")
        samples = np.convolve(padded, taps, mode="valid")
        if sample_rate % SAMPLE_RATE == 0:
            return samples[::sample_rate // SAMPLE_RATE]
    target_length = round(samples.size * SAMPLE_RATE / sample_rate)
    positions = np.arange(target_length) * (sample_rate / SAMPLE_RATE)
    return np.interp(positions, np.arange(samples.size), samples)


def to_16k_mono(pcm: bytes, sample_rate: int, channels: int) -> bytes:
    """Convert interleaved 16-bit PCM to 16 kHz mono 16-bit PCM."""
    frame_size = SAMPLE_WIDTH * channels
    pcm = pcm[:len(pcm) - len(pcm) % frame_size]
    if not pcm or (sample_rate == SAMPLE_RATE and channels == CHANNELS):
        return pcm

    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    if sample_rate != SAMPLE_RATE:
        samples = _resample(samples, sample_rate)
    return np.clip(np.rint(samples), -32768, 32767).astype("<i2").tobytes()


def to_float32(pcm: bytes) -> np.ndarray:
    """Convert 16-bit PCM to float32 samples between -1 and 1."""
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768


def to_wav(pcm: bytes) -> bytes:
    """Return 16 kHz mono 16-bit PCM as the contents of a WAV file."""
    buffer = io.BytesIO()
    write_wav(buffer, pcm)
    return buffer.getvalue()


def write_wav(file, pcm: bytes):
    """Write 16 kHz mono 16-bit PCM to a WAV file, given as a path or a file object."""
    with wave.open(file, "wb") as wav_file:
        wav_file.setnchannels(CHANNELS)  # pylint: disable=E1101
        wav_file.setsampwidth(SAMPLE_WIDTH)  # pylint: disable=E1101
        wav_file.setframerate(SAMPLE_RATE)  # pylint: disable=E1101
        wav_file.writeframes(pcm)  # pylint: disable=E1101
