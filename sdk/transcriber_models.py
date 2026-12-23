import sys
import os
import contextlib
import ctypes
import datetime
import glob
import importlib.util
import json
import re
import subprocess
import tempfile
import wave
from enum import Enum
from abc import abstractmethod
import openai
from deepgram import (DeepgramClient, FileSource, PrerecordedOptions)
from sdk import audio_format, nvidia_gpu
from sdk.transcription_result import TranscriptSegment, TranscriptionHypothesis
from tsutils import language, utilities
# whisper and torch take seconds to import. Only the engines that need them import them.
# faster_whisper is imported in the same way.
# pylint: disable=import-outside-toplevel
# import pprint


class STTEnum(Enum):
    """Supported Speech To Text Models
    """
    WHISPER_LOCAL = 1
    WHISPER_API = 2
    WHISPER_CPP = 3
    DEEPGRAM_API = 4
    SENSEVOICE_LOCAL = 5
    FASTER_WHISPER = 6


MODELS_DIR = f"{utilities.get_data_path(app_name='Transcribe')}/models/"


def print_gpu_status():
    """Print whether local Whisper uses the GPU, and why not if there is an NVIDIA GPU."""
    import torch
    available = torch.cuda.is_available()
    print(f'[INFO] Speech To Text - Whisper using GPU: {available}')
    if available or not nvidia_gpu.is_present():
        return
    if torch.version.cuda is None and nvidia_gpu.needs_cuda_packages():
        print('[WARNING] This engine cannot use an RTX 50 series card, so transcription is slower. '
              'The default engine can: python main.py -stt faster-whisper')
    elif torch.version.cuda is None:
        print('[WARNING] The installed PyTorch cannot use the NVIDIA GPU, so transcription is slower. '
              'Run setup.bat again to install one that can.')
    else:
        print('[WARNING] PyTorch cannot use the NVIDIA GPU, so transcription is slower. '
              'Check the NVIDIA driver and installation.')


def whisper_language_code(lang: str) -> str:
    """The code that Whisper has for a language, such as en. Accepts names and codes."""
    lang = lang.lower()
    codes = {name: code for code, name in language.LANGUAGES_DICT.items()}
    if lang not in codes and lang not in language.LANGUAGES_DICT and lang != 'auto':
        from whisper.tokenizer import TO_LANGUAGE_CODE      # has other names, such as mandarin
        codes = TO_LANGUAGE_CODE
    lang = codes.get(lang, lang)
    return 'he' if lang == 'iw' else lang       # the language menu has the old code of Hebrew


def cuda_library_folders() -> list[str]:
    """The folders that can have the libraries of CUDA. PyTorch has them if it was installed with GPU support.
    For RTX 50 series cards, setup.bat installs the packages of NVIDIA. The Windows package has its own folder."""
    package_folder = utilities.get_package_folder()
    if package_folder is not None:
        return [os.path.join(package_folder, 'gpu')]
    torch, nvidia = importlib.util.find_spec('torch'), importlib.util.find_spec('nvidia')
    folders = [] if torch is None else [os.path.join(os.path.dirname(torch.origin), 'lib')]
    for location in nvidia.submodule_search_locations if nvidia else []:
        folders += sorted(glob.glob(os.path.join(glob.escape(location), '*', 'bin')))
    return folders


def find_speech(samples) -> list[tuple[float, float]] | None:
    """When somebody speaks in 16 kHz audio, as (start, end) in seconds. None if this is not known.
    It can miss a short word that is very quiet."""
    if importlib.util.find_spec('faster_whisper') is None:
        return None
    from faster_whisper.vad import get_speech_timestamps
    return [(speech['start'] / audio_format.SAMPLE_RATE, speech['end'] / audio_format.SAMPLE_RATE)
            for speech in get_speech_timestamps(samples)]


class STTModelFactory:
    """Factory class to get the appropriate STT Model
    """
    def get_stt_model_instance(self, stt_model: STTEnum, stt_model_config: dict):
        """Get the appropriate STT model class instance
        Args:
          stt_model: Speech to Text Model
          config: dict: Used to pass all configuration parameters
          model_file: str: OpenAI Transcription model for local transcription
        """
        if not isinstance(stt_model, STTEnum):
            raise TypeError('STTModelFactory: stt_model should be an instance of STTEnum')

        if stt_model == STTEnum.WHISPER_LOCAL:
            # How do we get a different model for whisper, tiny vs base vs medium
            # Model value is derived from command line args
            return WhisperSTTModel(stt_model_config=stt_model_config)
        elif stt_model == STTEnum.WHISPER_API:
            return APIWhisperSTTModel(stt_model_config=stt_model_config)
        elif stt_model == STTEnum.WHISPER_CPP:
            return WhisperCPPSTTModel(stt_model_config=stt_model_config)
        elif stt_model == STTEnum.DEEPGRAM_API:
            return DeepgramSTTModel(stt_model_config=stt_model_config)
        elif stt_model == STTEnum.SENSEVOICE_LOCAL:
            return SenseVoiceSTTModel(stt_model_config=stt_model_config)
        elif stt_model == STTEnum.FASTER_WHISPER:
            return FasterWhisperSTTModel(stt_model_config=stt_model_config)
        raise ValueError("Unknown Speech to Text Model Type")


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


def _segment_from_mapping(segment_id: int, segment: dict, offset_seconds: float = 0.0) -> TranscriptSegment:
    return TranscriptSegment(
        id=int(segment.get("id", segment_id)),
        start_seconds=offset_seconds + float(segment.get("start", 0.0)),
        end_seconds=offset_seconds + float(segment.get("end", 0.0)),
        text=str(segment.get("text", "")).strip(),
        confidence=segment.get("confidence"),
    )


def _single_segment(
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


class SenseVoiceSTTModel(STTModelInterface):
    """Optional Windows-only SenseVoiceSmall transcription backend."""

    SUPPORTED_LANGUAGES = {"zh", "en", "yue", "ja", "ko", "auto"}
    LANGUAGE_NAMES = {
        "chinese": "zh",
        "english": "en",
        "cantonese": "yue",
        "japanese": "ja",
        "korean": "ko",
        "auto": "auto",
    }

    def __init__(self, stt_model_config: dict):
        if sys.platform != "win32":
            raise RuntimeError("The experimental SenseVoice backend currently supports Windows only.")

        try:
            from funasr import AutoModel  # pylint: disable=import-outside-toplevel
            from funasr.utils.postprocess_utils import (  # pylint: disable=import-outside-toplevel
                rich_transcription_postprocess,
            )
        except ImportError as exception:
            raise RuntimeError(
                "SenseVoice dependencies are not installed. Run "
                "'pip install -r requirements-sensevoice.txt' from app\\transcribe."
            ) from exception

        self.lang = self._normalize_language(stt_model_config.get("audio_lang", "auto"))
        self.use_itn = bool(stt_model_config.get("use_itn", True))
        self.postprocess = rich_transcription_postprocess
        model_name = stt_model_config.get("model", "FunAudioLLM/SenseVoiceSmall")
        device = stt_model_config.get("device", "auto")
        if device == "auto":
            import torch
            device = "cuda:0" if torch.cuda.is_available() else "cpu"

        print("[INFO] Using SenseVoiceSmall for transcription.")
        self.audio_model = AutoModel(
            model=model_name,
            vad_model="fsmn-vad",
            hub="hf",
            disable_pbar=True,
            vad_kwargs={"max_single_segment_time": 30000},
            device=device,
        )

    @classmethod
    def _normalize_language(cls, lang: str) -> str:
        normalized = str(lang).strip().lower()
        normalized = cls.LANGUAGE_NAMES.get(normalized, normalized)
        return normalized if normalized in cls.SUPPORTED_LANGUAGES else "auto"

    def set_lang(self, lang: str):
        """Set the recognition language, falling back to automatic detection."""
        self.lang = self._normalize_language(lang)

    @staticmethod
    def _audio_duration(wav_file_path: str) -> float:
        with wave.open(wav_file_path, "rb") as wav_file:
            return wav_file.getnframes() / float(wav_file.getframerate())

    @staticmethod
    def _sentence_segments(text: str, duration_seconds: float) -> list[dict]:
        sentences = [part.strip() for part in re.split(r"(?<=[.!?\u3002\uff01\uff1f])\s*", text) if part.strip()]
        if not sentences:
            return []

        total_chars = sum(len(sentence) for sentence in sentences)
        start = 0.0
        segments = []
        for segment_id, sentence in enumerate(sentences):
            fraction = len(sentence) / total_chars if total_chars else 1 / len(sentences)
            end = duration_seconds if segment_id == len(sentences) - 1 else start + duration_seconds * fraction
            segments.append({"id": segment_id, "start": start, "end": end, "text": sentence})
            start = end
        return segments

    def get_transcription(self, wav_file_path: str) -> dict:
        """Transcribe a WAV file and normalize the result for the application."""
        raw_response = self.audio_model.generate(
            input=wav_file_path,
            cache={},
            language=self.lang,
            use_itn=self.use_itn,
            batch_size_s=60,
            merge_vad=True,
            merge_length_s=15,
        )
        text = " ".join(
            self.postprocess(item.get("text", "")).strip()
            for item in raw_response
            if item.get("text")
        ).strip()
        return {
            "text": text,
            "segments": self._sentence_segments(text, self._audio_duration(wav_file_path)),
            "raw_response": raw_response,
        }

    def process_response(self, response) -> str:
        """Extract normalized transcription text."""
        return response.get("text", "").strip() if response else ""

    def normalize_response(
        self,
        response,
        audio_start_seconds: float = 0.0,
        audio_end_seconds: float = 0.0,
    ) -> TranscriptionHypothesis:
        """Normalize SenseVoice's application response shape."""
        text = self.process_response(response)
        segments = [
            _segment_from_mapping(index, segment, offset_seconds=audio_start_seconds)
            for index, segment in enumerate(response.get("segments", []))
        ] if response else []
        return TranscriptionHypothesis(
            provider="sensevoice",
            text=text,
            segments=segments or _single_segment(text, audio_start_seconds, audio_end_seconds),
            audio_start_seconds=audio_start_seconds,
            audio_end_seconds=audio_end_seconds,
            exact_times=False,      # see _sentence_segments
        )

    def get_sentences(self, wav_file_path: str) -> list[str]:
        """Return timestamped sentences for batch file transcription."""
        response = self.get_transcription(wav_file_path)
        return [
            f"{datetime.timedelta(seconds=int(segment['start']))} - "
            f"{datetime.timedelta(seconds=int(segment['end']))}: {segment['text']}"
            for segment in response["segments"]
        ]

class WhisperSTTModel(STTModelInterface):
    """Speech to Text using the Whisper Local model
    """
    provider = "whisper"
    # If text repeats, or if it is unlikely, Whisper tries again with the next temperature.
    TEMPERATURES = (0, 0.6, 0.9)
    MAX_COMPRESSION_RATIO = 2.4     # The limit of Whisper. Text that repeats is above it.
    MAX_NO_SPEECH_PROBABILITY = 0.8     # Words that find_speech missed had up to 0.71.

    def __init__(self, stt_model_config: dict):
        try:
            import whisper
        except ImportError as exception:
            raise RuntimeError("The engine whisper is not installed. The Windows package does not have it. "
                               "Use -stt faster-whisper, which has the same models.") from exception
        self.model = stt_model_config['local_transcripton_model_file']
        self.lang = stt_model_config['audio_lang']
        model_filename = MODELS_DIR + self.model + ".pt"
        self.model_name = self.model + ".pt"
        self.model_filename = os.path.join(MODELS_DIR, model_filename)
        self.download_model()
        self.audio_model = whisper.load_model(self.model_filename)
        print_gpu_status()
        if importlib.util.find_spec('faster_whisper') is None:
            print("[WARNING] Noise can appear as text, because faster-whisper is not installed. It finds out whether "
                  "somebody speaks. Run 'pip install -r requirements.txt' from app\\transcribe.")
        openai.api_key = stt_model_config["api_key"]

    def download_model(self):
        """Download the appropriate OpenAI model if needed"""

        if os.path.exists(self.model_filename):
            return
        print(f'Could not find the transcription model file: {self.model_filename}')
        utilities.ensure_directory_exists(MODELS_DIR)
        if self.model == 'tiny':
            file_url = 'https://openaipublic.azureedge.net/main/whisper/models/65147644a518d12f04e32d6f3b26facc3f8dd46e5390956a9424a650c0ce22b9/' + self.model_name
            utilities.download_using_bits(file_url=file_url, file_path=self.model_filename)
        elif self.model == 'base':
            file_url = 'https://openaipublic.azureedge.net/main/whisper/models/ed3a0b6b1c0edf879ad9b11b1af5a0e6ab5db9205f891f668f8b0e6c6326e34e/' + self.model_name
            utilities.download_using_bits(file_url=file_url, file_path=self.model_filename)
        elif self.model == 'small':
            file_url = 'https://openaipublic.azureedge.net/main/whisper/models/9ecf779972d90ba49c06d968637d720dd632c55bbf19d441fb42bf17a411e794/' + self.model_name
            utilities.download_using_bits(file_url=file_url, file_path=self.model_filename)
        elif self.model == 'medium':
            file_url = 'https://openaipublic.azureedge.net/main/whisper/models/345ae4da62f9b3d59415adc60127b97c714f32e89e936602e85993674d08dcb1/' + self.model_name
            utilities.download_using_bits(file_url=file_url, file_path=self.model_filename)
        elif self.model == 'large':
            file_url = 'https://openaipublic.azureedge.net/main/whisper/models/e5b1a55b89c1367dacf97e3e19bfd829a01529dbfdeefa8caeb59b3f1b81dadb/' + self.model_name
            utilities.download_using_bits(file_url=file_url, file_path=self.model_filename)
        elif self.model == 'large-v1':
            file_url = 'https://openaipublic.azureedge.net/main/whisper/models/e4b87e7e0bf463eb8e6956e646f1e277e901512310def2c24bf0e11bd3c28e9a/' + self.model_name
            utilities.download_using_bits(file_url=file_url, file_path=self.model_filename)
        elif self.model == 'large-v2':
            file_url = 'https://openaipublic.azureedge.net/main/whisper/models/81f7c96c852ee8fc832187b0132e569d6c3065a3252ed18e56effd0b6a73e524/' + self.model_name
            utilities.download_using_bits(file_url=file_url, file_path=self.model_filename)
        elif self.model == 'large-v3':
            file_url = 'https://openaipublic.azureedge.net/main/whisper/models/e5b1a55b89c1367dacf97e3e19bfd829a01529dbfdeefa8caeb59b3f1b81dadb/' + self.model_name
            utilities.download_using_bits(file_url=file_url, file_path=self.model_filename)
        else:
            print('Could not find the correct model file')
            sys.exit()

    def get_sentences(self, wav_file_path) -> list[str] | None:
        """Get transcription from the provided audio file as individual sentences, or None if it failed
        """
        result = self._transcribe(wav_file_path)
        if not result:
            return None
        sentences = []
        for segment in result['segments']:
            start = str(datetime.timedelta(seconds=int(segment['start'])))
            end = str(datetime.timedelta(seconds=int(segment['end'])))
            sentences.append(f"{start} - {end}: {segment['text']}")
        return sentences

    def get_transcription(self, wav_file_path) -> dict:
        """Get transcription from the provided audio file
        """
        return self._transcribe(wav_file_path)

    def transcribe_pcm(self, pcm: bytes) -> dict:
        """Get transcription of 16 kHz mono 16-bit PCM, without a file or ffmpeg."""
        return self._transcribe(audio_format.to_float32(pcm))

    def _transcribe(self, audio) -> dict:
        """Transcribe a file path or an array of 16 kHz samples."""
        try:
            result = self._run(audio)
        except Exception as exception:
            print(f'{type(self).__name__} - Encountered error')
            print(exception)
            return ''
        # print('-----------------------------------------------------------------------------')
        # pprint.pprint(result)
        # print('-----------------------------------------------------------------------------')
        # return result['text'].strip()
        return result

    def _run(self, audio) -> dict:
        """Run the model on a file path or an array of 16 kHz samples.
        Whisper invents text for noise, often one sentence many times. Text is only dropped if nobody
        speaks at that time, and if the numbers of Whisper say so too. Each of them can be wrong."""
        if isinstance(audio, str):
            audio = self._read_file(audio)
        speech = find_speech(audio)
        # Without speech, more tries would only take time.
        result = self._run_model(audio, 0 if speech == [] else self.TEMPERATURES)
        if speech is None:
            return result
        segments = [segment for segment in result['segments']
                    if any(start < segment['end'] and segment['start'] < end for start, end in speech)
                    or not self._looks_invented(segment)]
        if len(segments) == len(result['segments']):
            return result
        return {**result, 'text': ''.join(segment['text'] for segment in segments), 'segments': segments}

    def _looks_invented(self, segment: dict) -> bool:
        return segment['compression_ratio'] > self.MAX_COMPRESSION_RATIO \
            or segment['no_speech_prob'] > self.MAX_NO_SPEECH_PROBABILITY

    def _read_file(self, path: str):
        """Returns 16 kHz samples."""
        import whisper
        return whisper.load_audio(path)

    def _run_model(self, samples, temperature) -> dict:
        # For translation provide a decode_option for task=translate
        # options = {}
        # options['task'] = 'translate'
        return self.audio_model.transcribe(samples,
                                           fp16=False,
                                           language=self.lang,
                                           temperature=temperature)

    def set_lang(self, lang: str):
        """Set Language for STT. The model is the same for all languages.
        """
        self.lang = lang

    def process_response(self, response) -> str:
        """
        Returns transcription from the response of transcription.
        """
        # response['text'] = transcription text
        # response['language'] = language of transcription
        # response['segments'] = list of segments.
        # response['segments']['text'] = text of the segment.
        # response['segments']['start'] = start time of segment.
        # response['segments']['end'] = end time of segment.
        # Each segment is a dict
        #
        # for segment in response['segments']:
        #     start = str(datetime.timedelta(seconds=int(segment['start'])))
        #     end = str(datetime.timedelta(seconds=int(segment['end'])))
        #     print(f"{start} - {end}: {segment['text']}")
        # pprint.pprint(response)
        return response['text'].strip()

    def normalize_response(
        self,
        response,
        audio_start_seconds: float = 0.0,
        audio_end_seconds: float = 0.0,
    ) -> TranscriptionHypothesis:
        """Normalize local Whisper responses."""
        text = self.process_response(response) if response else ""
        segments = [
            _segment_from_mapping(index, segment, offset_seconds=audio_start_seconds)
            for index, segment in enumerate(response.get("segments", []))
        ] if response else []
        return TranscriptionHypothesis(
            provider=self.provider,
            text=text,
            segments=segments or _single_segment(text, audio_start_seconds, audio_end_seconds),
            audio_start_seconds=audio_start_seconds,
            audio_end_seconds=audio_end_seconds,
        )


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
                               "'pip install -r requirements.txt' from app\\transcribe.")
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
                     'compression_ratio': segment.compression_ratio, 'no_speech_prob': segment.no_speech_prob}
                    for index, segment in enumerate(segments)]
        return {'text': ''.join(segment['text'] for segment in segments), 'segments': segments,
                'language': info.language}

    def set_lang(self, lang: str):
        """Set Language for STT. faster-whisper only knows codes."""
        self.lang = whisper_language_code(lang)


class APIWhisperSTTModel(STTModelInterface):
    """Speech to Text using the Whisper API
    """
    supports_concurrent_requests = True

    def __init__(self, stt_model_config: dict):
        # Check for api_key
        if stt_model_config["api_key"] is None:
            raise Exception("Attempt to create Open AI Whisper STT Model without an api key.")  # pylint: disable=W0719
        print('[INFO] Using Open AI Whisper API for transcription.')
        self.stt_client = openai.OpenAI(api_key=stt_model_config['api_key'], base_url=None)
        self.timeout = stt_model_config['timeout']
        # lang parameter is not required for API invocation. This exists solely
        # to support --api option from command line.
        # A better solution is to create a base class for APIWhisperSTTModel,
        # WhisperSTTModel and create set_lang method there and remove it from
        # this class
        self.lang = stt_model_config['audio_lang']

    def set_lang(self, lang: str):
        """Set STT Language"""
        self.lang = lang

    def get_transcription(self, wav_file_path) -> dict:
        """Get transcription from the provided audio file
        """
        with open(wav_file_path, "rb") as audio_file:
            return self._transcribe(audio_file)

    def transcribe_pcm(self, pcm: bytes) -> dict:
        """Get transcription of 16 kHz mono 16-bit PCM"""
        return self._transcribe(("audio.wav", audio_format.to_wav(pcm)))

    def _transcribe(self, file) -> dict:
        """Upload an open file, or a (name, contents) pair."""
        try:
            # verbose_json is the only format of this model that has the times of segments.
            return self.stt_client.audio.transcriptions.create(model='whisper-1', file=file,
                                                               response_format='verbose_json')
        except Exception as exception:
            print('Exception in transcribing audio using whisper API.')
            print(exception)
            return ''

    def process_response(self, response) -> str:
        """
        Returns transcription from the response of transcription.
        """
        # response['text'] = transcription text
        # response['language'] = language of transcription
        # response['segments'] = list of segments.
        # response['segments']['text'] = text of the segment.
        # response['segments']['start'] = start time of segment.
        # response['segments']['end'] = end time of segment.
        # Each segment is a dict
        #
        # for segment in response['segments']:
        #     start = str(datetime.timedelta(seconds=int(segment['start'])))
        #     end = str(datetime.timedelta(seconds=int(segment['end'])))
        #     print(f"{start} - {end}: {segment['text']}")
        # pprint.pprint(response)
        return response.text.strip()

    def get_sentences(self, wav_file_path) -> dict:
        """Get transcription from the provided audio file as individual sentences
        """
        try:
            with open(wav_file_path, "rb") as audio_file:
                result = self.stt_client.audio.transcriptions.create(model='whisper-1', file=audio_file,
                                                                     language=self.lang)
        except Exception as exception:
            print('Exception in transcribing audio using whisper API.')
            print(exception)
            return ''

        return [result.text]

    def normalize_response(
        self,
        response,
        audio_start_seconds: float = 0.0,
        audio_end_seconds: float = 0.0,
    ) -> TranscriptionHypothesis:
        """Normalize Whisper API responses, which may only include text."""
        text = self.process_response(response) if response else ""
        segments = [
            TranscriptSegment(
                id=index,
                start_seconds=audio_start_seconds + float(segment.start),
                end_seconds=audio_start_seconds + float(segment.end),
                text=segment.text.strip(),
            )
            for index, segment in enumerate(getattr(response, "segments", None) or [])
        ]
        return TranscriptionHypothesis(
            provider="whisper-api",
            text=text,
            segments=segments or _single_segment(text, audio_start_seconds, audio_end_seconds),
            audio_start_seconds=audio_start_seconds,
            audio_end_seconds=audio_end_seconds,
        )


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
            segments=segments or _single_segment(text, audio_start_seconds, audio_end_seconds),
            audio_start_seconds=audio_start_seconds,
            audio_end_seconds=audio_end_seconds,
        )


class DeepgramSTTModel(STTModelInterface):
    """Speech to Text using the Deepgram API.
    It primarily deals with interacting with the Deepgram API.
    """
    supports_concurrent_requests = True

    def __init__(self, stt_model_config: dict):
        # Check for api_key
        if stt_model_config["api_key"] is None:
            raise Exception("Attempt to create Deepgram STT Model without an api key.")  # pylint: disable=W0719

        # This parameter exists primarily to adhere to the interface.
        # Deepgram does auto language detection.
        # self.lang = 'en-US'
        self.lang = stt_model_config['audio_lang']
        self.model = stt_model_config.get("model", "nova-3")

        print(f'[INFO] Using Deepgram API for transcription. Model: {self.model}')
        self.audio_model = DeepgramClient(stt_model_config["api_key"])

    def set_lang(self, lang: str):
        """Set STT Language"""
        self.lang = lang

    def get_transcription(self, wav_file_path: str):
        """Get text using STT
        """
        with open(wav_file_path, "rb") as audio_file:
            return self._transcribe(audio_file.read())

    def transcribe_pcm(self, pcm: bytes):
        """Get transcription of 16 kHz mono 16-bit PCM"""
        return self._transcribe(audio_format.to_wav(pcm))

    def _transcribe(self, buffer_data: bytes):
        """Send the contents of an audio file to Deepgram."""
        try:
            payload: FileSource = {
                "buffer": buffer_data
                }

            options = PrerecordedOptions(
                model=self.model,
                smart_format=True,
                utterances=True,
                punctuate=True,
                paragraphs=True,
                detect_language=True)

            return self.audio_model.listen.prerecorded.v("1").transcribe_file(payload, options)
        except Exception as exception:
            print(exception)

        return None

    def get_sentences(self, wav_file_path: str):
        """Get transcription from the provided audio file as individual sentences
        """
        try:
            with open(wav_file_path, "rb") as audio_file:
                buffer_data = audio_file.read()

            payload: FileSource = {
                "buffer": buffer_data
                }
            if self.lang.startswith('en'):
                options = PrerecordedOptions(
                    model=self.model,
                    smart_format=True,
                    utterances=True,
                    punctuate=True,
                    paragraphs=True,
                    detect_language=True,
                    language=self.lang)
            else:
                options = PrerecordedOptions(
                    model=self.model,
                    smart_format=True,
                    utterances=True,
                    punctuate=True,
                    paragraphs=True,
                    detect_language=True,
                    language=self.lang)

            response = self.audio_model.listen.prerecorded.v("1").transcribe_file(payload, options)
            # This is not necessary and just a debugging aid
            log_file = f"{utilities.get_data_path(app_name='Transcribe')}/logs/deep.json"
            with open(log_file, mode='a', encoding='utf-8') as deep_log:
                deep_log.write(response.to_json(indent=4))
            results = []
            for utterance in response.results.utterances:
                start = str(datetime.timedelta(seconds=int(utterance['start'])))
                end = str(datetime.timedelta(seconds=int(utterance['end'])))
                results.append(f"{start} - {end} : {utterance['transcript']}")

            return results
        except Exception as exception:
            print(exception)

        return None

    def process_response(self, response) -> str:
        # response is of type PrerecordedTranscriptionResponse
        # convert result to the appropriate dict format
        text = response.results.channels[0].alternatives[0].transcript
        # print(f'Transcript: {text}')
        return text

    def normalize_response(
        self,
        response,
        audio_start_seconds: float = 0.0,
        audio_end_seconds: float = 0.0,
    ) -> TranscriptionHypothesis:
        """Normalize Deepgram prerecorded responses."""
        text = self.process_response(response) if response else ""
        segments = []
        try:
            utterances = response.results.utterances
        except AttributeError:
            utterances = []

        # An utterance only ends at a pause, so it can be long. Sentences are shorter.
        try:
            paragraphs = response.results.channels[0].alternatives[0].paragraphs.paragraphs
            sentences = [{"start": sentence.start, "end": sentence.end, "transcript": sentence.text}
                         for paragraph in paragraphs for sentence in paragraph.sentences]
        except (AttributeError, IndexError, TypeError):
            sentences = []

        for index, utterance in enumerate(sentences or utterances or []):
            start = utterance.get("start") if isinstance(utterance, dict) else getattr(utterance, "start", 0.0)
            end = utterance.get("end") if isinstance(utterance, dict) else getattr(utterance, "end", 0.0)
            transcript = (
                utterance.get("transcript")
                if isinstance(utterance, dict)
                else getattr(utterance, "transcript", "")
            )
            segments.append(
                TranscriptSegment(
                    id=index,
                    start_seconds=audio_start_seconds + float(start),
                    end_seconds=audio_start_seconds + float(end),
                    text=str(transcript).strip(),
                )
            )

        return TranscriptionHypothesis(
            provider="deepgram",
            text=text.strip(),
            segments=segments or _single_segment(text, audio_start_seconds, audio_end_seconds),
            audio_start_seconds=audio_start_seconds,
            audio_end_seconds=audio_end_seconds,
        )
