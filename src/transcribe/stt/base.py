"""What all speech to text engines have in common."""

import os
import tempfile
from abc import abstractmethod

from transcribe.audio import audio_format
from transcribe.stt.transcription_result import TranscriptSegment, TranscriptionHypothesis
from transcribe.common import language, utilities

# These packages take seconds to import, so only the engines that need them import them.
# pylint: disable=import-outside-toplevel

MODELS_DIR = f"{utilities.get_data_path(app_name='Transcribe')}/models/"


class STTModelInterface:
    """Interface all Speech To Text Models must adhere to
    """
    # Whether the microphone and the speaker can be transcribed at the same time.
    supports_concurrent_requests = False

    def transcribe_pcm(self, pcm: bytes):
        """Get transcription of 16 kHz mono 16-bit PCM.

        This default is for engines that only read files. Engines that accept
        audio from memory override it.
        """
        # The folder also collects files an engine writes next to its input.
        # A file that is still in use must not cost the transcription.
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            wav_file_path = os.path.join(folder, "audio.wav")
            audio_format.write_wav(wav_file_path, pcm)
            return self.get_transcription(wav_file_path)

    @abstractmethod
    def get_transcription(self, wav_file_path: str):
        """Get transcription from the provided audio file
        """
        pass  # pylint: disable=W0107

    @abstractmethod
    def get_sentences(self, wav_file_path: str):
        """Get transcription from the provided audio file
           as individual sentences
        """
        pass  # pylint: disable=W0107

    @abstractmethod
    def process_response(self, response) -> str:
        """Extract transcription from the response of the specific STT Model
        """
        pass  # pylint: disable=W0107

    @abstractmethod
    def normalize_response(
        self,
        response,
        audio_start_seconds: float = 0.0,
        audio_end_seconds: float = 0.0,
    ) -> TranscriptionHypothesis:
        """Normalize a provider response for live transcription reconciliation."""
        pass  # pylint: disable=W0107


def whisper_language_code(lang: str) -> str:
    """The code that Whisper has for a language, such as en. Accepts names and codes."""
    lang = lang.lower()
    codes = {name: code for code, name in language.LANGUAGES_DICT.items()}
    if lang not in codes and lang not in language.LANGUAGES_DICT and lang != 'auto':
        from whisper.tokenizer import TO_LANGUAGE_CODE      # has other names, such as mandarin
        codes = TO_LANGUAGE_CODE
    lang = codes.get(lang, lang)
    return 'he' if lang == 'iw' else lang       # the language menu has the old code of Hebrew


def segment_from_mapping(segment_id: int, segment: dict, offset_seconds: float = 0.0) -> TranscriptSegment:
    return TranscriptSegment(
        id=int(segment.get("id", segment_id)),
        start_seconds=offset_seconds + float(segment.get("start", 0.0)),
        end_seconds=offset_seconds + float(segment.get("end", 0.0)),
        text=str(segment.get("text", "")).strip(),
        confidence=segment.get("confidence"),
    )


def single_segment(
    text: str,
    audio_start_seconds: float,
    audio_end_seconds: float,
) -> list[TranscriptSegment]:
    text = str(text or "").strip()
    if not text:
        return []
    return [
        TranscriptSegment(
            id=0,
            start_seconds=audio_start_seconds,
            end_seconds=audio_end_seconds,
            text=text,
        )
    ]
