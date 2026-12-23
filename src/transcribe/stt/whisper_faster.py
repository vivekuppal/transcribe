"""The Whisper models with the package faster-whisper. This is the default engine."""

import ctypes
import glob
import importlib.util
import os
import re

from transcribe.stt import nvidia_gpu
from transcribe.stt.base import MODELS_DIR, whisper_language_code
from transcribe.stt.gpu import cuda_library_folders
from transcribe.stt.whisper_local import WhisperSTTModel
from transcribe.common import utilities

# These packages take seconds to import, so only the engines that need them import them.
# pylint: disable=import-outside-toplevel


class FasterWhisperSTTModel(WhisperSTTModel):
    """Speech to Text using the Whisper models with faster-whisper, which runs them faster.
    It reads audio files without ffmpeg.
    """
    provider = "faster-whisper"
    GPU_LIBRARIES = ('cublas64_12.dll', 'cudnn64_9.dll')
    GPU_ERRORS = re.compile('cuda|cublas|cudnn', re.IGNORECASE)     # in the messages of the library

    def __init__(self, stt_model_config: dict):     # pylint: disable=super-init-not-called
        if importlib.util.find_spec('faster_whisper') is None:
            raise RuntimeError("faster-whisper is not installed. Run "
                               "'pip install -r requirements.txt' in the folder of Transcribe.")
        self.model = stt_model_config['local_transcripton_model_file']
        self.set_lang(stt_model_config['audio_lang'])
        # Its files differ from the ones of openai-whisper.
        self.model_filename = os.path.join(MODELS_DIR, f'faster-whisper-{self.model}')
        self.download_model()
        self.audio_model = self._load_on_gpu() or self._load('cpu', 'int8')

    def _is_downloaded(self) -> bool:
        """A missing preprocessor_config.json is fine. The base model has none, and faster-whisper has defaults for it."""
        return all(glob.glob(os.path.join(glob.escape(self.model_filename), name))
                   for name in ('model.bin', 'config.json', 'tokenizer.json', 'vocabulary.*'))

    def download_model(self):
        """Download the model from Hugging Face if needed. An interrupted download continues."""
        if self._is_downloaded():
            return
        from faster_whisper import download_model
        from requests import RequestException
        print(f'[INFO] Downloading the {self.model} model of faster-whisper to {self.model_filename}')
        try:
            download_model(self.model, output_dir=self.model_filename)
            if not self._is_downloaded():   # Without a connection, there is no error if some files exist.
                raise ConnectionError("The download was interrupted before, and it cannot continue now.")
        except (RequestException, ConnectionError, TimeoutError) as exception:
            print(f"[ERROR] Cannot download the model: {exception}\nThis needs an internet connection once. If you "
                  "used Transcribe before, its previous engine works without a download: python main.py -stt whisper")
            raise SystemExit(1) from exception
        except OSError as exception:    # for example a full disk, or a folder that cannot be changed
            print(f"[ERROR] Cannot save the model in {self.model_filename}: {exception}\n"
                  "This is a problem with this folder or its drive. Start again when it is solved.")
            raise SystemExit(1) from exception

    def _load(self, device: str, compute_type: str):
        from faster_whisper import WhisperModel
        model = WhisperModel(self.model_filename, device=device, compute_type=compute_type)
        self.device = device
        print(f'[INFO] Speech To Text - faster-whisper using GPU: {device == "cuda"}')
        return model

    def _load_on_gpu(self):
        """Returns None if there is no NVIDIA GPU, or if it cannot be used."""
        if not nvidia_gpu.is_present():
            return None
        if utilities.get_package_folder() is not None and not os.path.isdir(cuda_library_folders()[0]):
            print('[WARNING] This package cannot use the NVIDIA GPU, so transcription is slower. '
                  'Use the gpu+cpu package.')
            return None
        try:
            for library in self.GPU_LIBRARIES:      # the program ends without an error if one is missing
                paths = [os.path.join(folder, library) for folder in cuda_library_folders()]
                path = next(filter(os.path.exists, paths), None)
                if path:
                    ctypes.WinDLL(path)     # faster-whisper uses it, because it is loaded already
                else:
                    ctypes.WinDLL(library, winmode=0)   # 0: search in PATH
            # The same precision as openai-whisper. On a GTX 1660, smaller types are a third slower.
            return self._load('cuda', 'float32')
        except (OSError, RuntimeError, ValueError) as exception:
            print(f'[WARNING] faster-whisper cannot use the NVIDIA GPU, so transcription is slower: {exception}')
            return None

    def _read_file(self, path: str):
        """Returns 16 kHz samples."""
        from faster_whisper import decode_audio
        return decode_audio(path)

    def _run_model(self, samples, temperature) -> dict:
        """Continues with the CPU if the GPU fails, for example because other programs use its memory."""
        try:
            return self._run_library(samples, temperature)
        except RuntimeError as exception:
            if self.device == 'cpu' or not self.GPU_ERRORS.search(str(exception)):
                raise
            print(f'[WARNING] The GPU failed, so faster-whisper continues with the CPU: {exception}')
            self.audio_model = self._load('cpu', 'int8')
            return self._run_library(samples, temperature)

    def _run_library(self, samples, temperature) -> dict:
        """Returns the result in the form of openai-whisper."""
        segments, info = self.audio_model.transcribe(
            samples, language=None if self.lang == 'auto' else self.lang, beam_size=1, temperature=temperature)
        segments = [{'id': index, 'start': segment.start, 'end': segment.end, 'text': segment.text,
                     'compression_ratio': segment.compression_ratio, 'no_speech_prob': segment.no_speech_prob,
                     'avg_logprob': segment.avg_logprob, 'temperature': segment.temperature}
                    for index, segment in enumerate(segments)]
        return {'text': ''.join(segment['text'] for segment in segments), 'segments': segments,
                'language': info.language}

    def set_lang(self, lang: str):
        """Set Language for STT. faster-whisper only knows codes."""
        self.lang = whisper_language_code(lang)
