"""Finds out when somebody speaks."""

import importlib.util

from transcribe.audio import audio_format

# These packages take seconds to import, so only the engines that need them import them.
# pylint: disable=import-outside-toplevel


def find_speech(samples) -> list[tuple[float, float]] | None:
    """When somebody speaks in 16 kHz audio, as (start, end) in seconds. None if this is not known.
    It can miss a short word that is very quiet."""
    if importlib.util.find_spec('faster_whisper') is None:
        return None
    from faster_whisper.vad import get_speech_timestamps
    return [(speech['start'] / audio_format.SAMPLE_RATE, speech['end'] / audio_format.SAMPLE_RATE)
            for speech in get_speech_timestamps(samples)]
