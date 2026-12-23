"""Creates the speech to text engine that the user chose."""

from enum import Enum

from transcribe.stt.deepgram_api import DeepgramSTTModel
from transcribe.stt.sensevoice import SenseVoiceSTTModel
from transcribe.stt.whisper_api import APIWhisperSTTModel
from transcribe.stt.whisper_cpp import WhisperCPPSTTModel
from transcribe.stt.whisper_faster import FasterWhisperSTTModel
from transcribe.stt.whisper_local import WhisperSTTModel


class STTEnum(Enum):
    """Supported Speech To Text Models
    """
    WHISPER_LOCAL = 1
    WHISPER_API = 2
    WHISPER_CPP = 3
    DEEPGRAM_API = 4
    SENSEVOICE_LOCAL = 5
    FASTER_WHISPER = 6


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
