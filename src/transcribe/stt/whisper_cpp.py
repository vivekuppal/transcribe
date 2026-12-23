"""The Whisper models with the programs of whisper.cpp in the bin folder."""

import os
from pathlib import Path

from transcribe.audio import audio_format
from transcribe.stt import nvidia_gpu
from transcribe.stt.base import MODELS_DIR, STTModelInterface, single_segment, whisper_language_code
from transcribe.stt.transcription_result import TranscriptSegment, TranscriptionHypothesis
from transcribe.stt.whisper_server import WhisperServer
from transcribe.common import utilities

REPOSITORY = str(Path(__file__).resolve().parents[3])


class WhisperCPPSTTModel(STTModelInterface):
    """Speech to Text with the server program of whisper.cpp. The included one uses the processor.
    The user can add one that uses the GPU, which is too large to include."""
    PROGRAM = os.path.join("bin", "whisper-server.exe")
    PROGRAM_OF_THE_USER = os.path.join("bin", "Release", "whisper-server.exe")    # as in the zip files of whisper.cpp
    last_error = None

    def __init__(self, stt_model_config: dict):
        self.set_lang(stt_model_config['audio_lang'])
        model = stt_model_config['local_transcripton_model_file']
        self.model_filename = MODELS_DIR + model + ".bin"
        self.model = model

        if not os.path.isfile(self.model_filename):
            print(f'Could not find the transcription model file: {self.model_filename}')
            utilities.ensure_directory_exists(MODELS_DIR)
            file_url = 'https://huggingface.co/ggerganov/whisper.cpp/resolve/main/' + model + '.bin'
            utilities.download_using_bits(file_url=file_url, file_path=self.model_filename)

        self.model = 'base'
        # It is started now, so that the first text comes sooner.
        self.server = WhisperServer(self._find_program(), self.model_filename,
                                    f"{utilities.get_data_path(app_name='Transcribe')}/logs/whisper.cpp.txt")
        try:
            self.server.start()
        except OSError as exception:
            self._report_server(exception)

    def _find_program(self) -> str:
        folder = utilities.get_package_folder() or REPOSITORY
        program = os.path.join(folder, self.PROGRAM_OF_THE_USER)
        if os.path.isfile(program):
            print(f"[INFO] Using Whisper CPP for transcription, with {program}")
            return program
        print("[INFO] Using Whisper CPP for transcription, with the processor.")
        if nvidia_gpu.is_present():
            print('[INFO] It can also use the NVIDIA GPU. See "Whisper.cpp with an NVIDIA GPU" in README.md.')
        return os.path.join(folder, self.PROGRAM)

    def transcribe_pcm(self, pcm: bytes):
        """Get transcription of 16 kHz mono 16-bit PCM."""
        return self._ask_server(audio_format.to_wav(pcm), WhisperServer.LIVE_SECONDS)

    def _ask_server(self, audio: bytes, timeout: float | None = None):
        try:
            response = self.server.transcribe(audio, self.lang, timeout)
        except (OSError, ValueError, KeyError) as exception:
            self._report_server(exception)
            return None
        self.last_error = None
        return response

    def _report_server(self, exception: Exception):
        self._report(f'The server of whisper.cpp does not work ({self.server.program}): {exception}')

    def set_lang(self, lang: str):
        """Set STT Language. The program does not know names with capital letters, such as the
        default English, so it always gets the code."""
        self.lang = whisper_language_code(lang)

    def get_transcription(self, wav_file_path: str):
        """Get text using STT
        """
        try:
            audio = Path(wav_file_path).read_bytes()
        except OSError as exception:
            self._report(f'Could not read the audio file: {exception}')
            return None
        return self._ask_server(audio)

    def _report(self, error: str):
        """Print an error once, not for each piece of audio."""
        if error != self.last_error:
            print(f'[ERROR] {error}')
        self.last_error = error

    def process_response(self, response) -> str:
        # response is of type PrerecordedTranscriptionResponse
        # convert result to the appropriate dict format
        text = ''
        for segment in response["transcription"]:
            if segment["text"].strip() == '[BLANK_AUDIO]':
                continue
            text += segment["text"]
        # print(f'Transcript: {text}')
        return text

    def get_sentences(self, wav_file_path: str):
        """Get transcription from the provided audio file as individual sentences
        """
        response = self.get_transcription(wav_file_path=wav_file_path)
        if response is None:
            return None
        return [segment["text"] for segment in response["transcription"]
                if segment["text"].strip() != '[BLANK_AUDIO]']

    def normalize_response(
        self,
        response,
        audio_start_seconds: float = 0.0,
        audio_end_seconds: float = 0.0,
    ) -> TranscriptionHypothesis:
        """Normalize whisper.cpp JSON responses."""
        text = self.process_response(response) if response else ""
        segments = []
        if response:
            for index, segment in enumerate(response.get("transcription", [])):
                segment_text = str(segment.get("text", "")).strip()
                if segment_text == "[BLANK_AUDIO]":
                    continue
                offsets = segment.get("offsets", {})
                segments.append(
                    TranscriptSegment(
                        id=index,
                        start_seconds=audio_start_seconds + float(offsets.get("from", 0)) / 1000,
                        end_seconds=audio_start_seconds + float(offsets.get("to", 0)) / 1000,
                        text=segment_text,
                    )
                )
        return TranscriptionHypothesis(
            provider="whisper.cpp",
            text=text.strip(),
            segments=segments or single_segment(text, audio_start_seconds, audio_end_seconds),
            audio_start_seconds=audio_start_seconds,
            audio_end_seconds=audio_end_seconds,
        )
