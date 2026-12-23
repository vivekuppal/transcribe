"""The Whisper models with the programs of whisper.cpp in the bin folder."""

import contextlib
import json
import os
import subprocess
from pathlib import Path

from transcribe.audio import audio_format
from transcribe.stt.base import MODELS_DIR, STTModelInterface, single_segment, whisper_language_code
from transcribe.stt.gpu import cuda_library_folders
from transcribe.stt.transcription_result import TranscriptSegment, TranscriptionHypothesis
from transcribe.stt.whisper_server import WhisperServer
from transcribe.common import utilities

REPOSITORY = str(Path(__file__).resolve().parents[3])


class WhisperCPPSTTModel(STTModelInterface):
    """Speech to Text using the local whisper cpp exes.
    It primarily deals with interacting with the whisper CPP API model.
    This model works best when used with GPU
    """
    DLL_NOT_FOUND = 0xC0000135      # exit code of a program on Windows
    # From the zip file of a current whisper.cpp release. The older main.exe is part of the repository.
    SERVER_PROGRAM = os.path.join("bin", "Release", "whisper-server.exe")
    server = None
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
        self._find_server()
        print(f"[INFO] Using Whisper CPP for transcription{', with its server' if self.server else ''}.")

    def _find_server(self):
        """Use the server program if the user has added it. It is started now, so that the first text comes sooner."""
        program = os.path.join(utilities.get_package_folder() or REPOSITORY, self.SERVER_PROGRAM)
        if not os.path.isfile(program):
            return
        self.server = WhisperServer(program, self.model_filename, self._log_file())
        try:
            self.server.start()
        except OSError as exception:
            self._report_server(exception)

    @staticmethod
    def _log_file() -> str:
        return f"{utilities.get_data_path(app_name='Transcribe')}/logs/whisper.cpp.txt"

    def transcribe_pcm(self, pcm: bytes):
        """Get transcription of 16 kHz mono 16-bit PCM. Only main.exe needs a file."""
        if self.server is None:
            return super().transcribe_pcm(pcm)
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
        if self.server is not None:
            with open(wav_file_path, "rb") as audio_file:
                return self._ask_server(audio_file.read())
        program = os.path.join(utilities.get_package_folder() or REPOSITORY, "bin", "main.exe")
        log_file = self._log_file()
        # The program needs CUDA libraries.
        environment = {**os.environ, 'PATH': os.pathsep.join([os.environ.get('PATH', ''), *cuda_library_folders()])}
        json_file_path = wav_file_path + ".json"        # written by the program
        try:
            with open(log_file, mode='a', encoding='utf-8') as log:
                exit_code = subprocess.call([program, wav_file_path, '-oj', '-m', self.model_filename,
                                             '-l', self.lang],
                                            stdout=log, stderr=subprocess.STDOUT, env=environment)
            if exit_code == self.DLL_NOT_FOUND:
                self._report('whisper.cpp cannot start, because a required DLL is missing. It normally needs '
                             'the CUDA 12 libraries. See "Best Performance with GPU" in README.md.')
                return None
            if not os.path.exists(json_file_path):
                self._report(f'whisper.cpp did not produce a result (exit code {exit_code}). See {log_file}')
                return None
            with open(json_file_path, mode="r", encoding='utf-8') as text_file:
                response = json.loads(text_file.read())
        except (OSError, ValueError) as exception:
            self._report(f'Could not run whisper.cpp ({program}): {exception}')
            return None
        with contextlib.suppress(OSError):
            os.unlink(json_file_path)
        self.last_error = None
        return response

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
