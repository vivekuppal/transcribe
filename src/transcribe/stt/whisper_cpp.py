"""The Whisper models with the program of whisper.cpp in the bin folder."""

import contextlib
import json
import os
import subprocess

from sdk.stt.base import MODELS_DIR, STTModelInterface, single_segment, whisper_language_code
from sdk.stt.gpu import cuda_library_folders
from sdk.transcription_result import TranscriptSegment, TranscriptionHypothesis
from tsutils import utilities


class WhisperCPPSTTModel(STTModelInterface):
    """Speech to Text using the local whisper cpp exes.
    It primarily deals with interacting with the whisper CPP API model.
    This model works best when used with GPU
    """
    DLL_NOT_FOUND = 0xC0000135      # exit code of a program on Windows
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

        print('[INFO] Using Whisper CPP for transcription.')
        self.model = 'base'

    def set_lang(self, lang: str):
        """Set STT Language. The program does not know names with capital letters, such as the
        default English, so it always gets the code."""
        self.lang = whisper_language_code(lang)

    def get_transcription(self, wav_file_path: str):
        """Get text using STT
        """
        program = "../../bin/main.exe" if os.path.isfile("../../bin/main.exe") else "./bin/main.exe"
        if utilities.get_package_folder() is not None:
            program = os.path.join(utilities.get_package_folder(), "bin", "main.exe")
        log_file = f"{utilities.get_data_path(app_name='Transcribe')}/logs/whisper.cpp.txt"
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
