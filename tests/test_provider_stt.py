"""Unit tests for STT provider composition."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import yaml

from transcribe.config import settings
from transcribe.conversation import transcriber_factory as stt


class TestSTTProviders(unittest.TestCase):
    @patch("transcribe.conversation.transcriber_factory.STTModelFactory")
    def test_default_engine_and_the_api_option(self, mock_factory_class):
        with open(settings.PARAMETERS_FILE, encoding="utf-8") as file:
            config = yaml.safe_load(file)
        create = mock_factory_class.return_value.get_stt_model_instance
        for name, api, expected in ((config["General"]["stt"], False, stt.STTEnum.FASTER_WHISPER),
                                    (config["General"]["stt"], True, stt.STTEnum.WHISPER_API),
                                    ("whisper", False, stt.STTEnum.WHISPER_LOCAL),
                                    ("whisper", True, stt.STTEnum.WHISPER_API)):
            with self.subTest(name=name, api=api):
                stt.create_stt_model(name=name, config=config, api=api)
                self.assertEqual(create.call_args.kwargs["stt_model"], expected)

    @patch("transcribe.conversation.transcriber_factory.OpenAIRealtimeTranscriber")
    def test_create_openai_realtime_transcriber_bypasses_file_model_factory(self, mock_transcriber):
        runtime = SimpleNamespace(
            user_audio_recorder=SimpleNamespace(source="mic"),
            speaker_audio_recorder=SimpleNamespace(source="speaker"),
            convo="conversation",
            set_transcriber=MagicMock(),
        )
        transcriber_instance = MagicMock()
        mock_transcriber.return_value = transcriber_instance
        config = {"General": {}, "OpenAI": {}, "OpenAIRealtime": {}}

        created = stt.create_transcriber(
            name="openai-realtime",
            config=config,
            api=False,
            runtime=runtime,
        )

        self.assertIs(created, transcriber_instance)
        mock_transcriber.assert_called_once_with(
            "mic",
            "speaker",
            convo="conversation",
            config=config,
        )
        runtime.set_transcriber.assert_called_once_with(transcriber_instance)

    @patch("transcribe.conversation.transcriber_factory.STTModelFactory")
    def test_create_deepgram_model_uses_configured_nova3_model(self, mock_factory_class):
        factory = mock_factory_class.return_value
        factory.get_stt_model_instance.return_value = "deepgram-model"
        config = {
            "OpenAI": {"audio_lang": "English"},
            "Deepgram": {
                "api_key": "key",
                "model": "nova-3",
            },
        }

        model = stt.create_stt_model(name="deepgram", config=config, api=True)

        self.assertEqual(model, "deepgram-model")
        factory.get_stt_model_instance.assert_called_once_with(
            stt_model=stt.STTEnum.DEEPGRAM_API,
            stt_model_config={
                "api_key": "key",
                "model": "nova-3",
                "audio_lang": "en",
            },
        )

    @patch("transcribe.conversation.transcriber_factory.STTModelFactory")
    def test_create_deepgram_model_defaults_to_nova3(self, mock_factory_class):
        factory = mock_factory_class.return_value
        factory.get_stt_model_instance.return_value = "deepgram-model"
        config = {
            "OpenAI": {"audio_lang": "English"},
            "Deepgram": {"api_key": "key"},
        }

        stt.create_stt_model(name="deepgram", config=config, api=True)

        factory.get_stt_model_instance.assert_called_once_with(
            stt_model=stt.STTEnum.DEEPGRAM_API,
            stt_model_config={
                "api_key": "key",
                "model": "nova-3",
                "audio_lang": "en",
            },
        )

    @patch("transcribe.conversation.transcriber_factory.STTModelFactory")
    def test_create_sensevoice_model_uses_optional_configuration(self, mock_factory_class):
        factory = mock_factory_class.return_value
        factory.get_stt_model_instance.return_value = "sensevoice-model"
        config = {
            "OpenAI": {"audio_lang": "English"},
            "SenseVoice": {
                "model": "FunAudioLLM/SenseVoiceSmall",
                "device": "cpu",
                "use_itn": False,
            },
        }

        model = stt.create_stt_model(name="sensevoice", config=config, api=False)

        self.assertEqual(model, "sensevoice-model")
        factory.get_stt_model_instance.assert_called_once_with(
            stt_model=stt.STTEnum.SENSEVOICE_LOCAL,
            stt_model_config={
                "model": "FunAudioLLM/SenseVoiceSmall",
                "device": "cpu",
                "use_itn": False,
                "audio_lang": "en",
            },
        )

    @patch("transcribe.conversation.transcriber_factory.WhisperCPPTranscriber")
    @patch("transcribe.conversation.transcriber_factory.create_stt_model")
    def test_create_whispercpp_transcriber(self, mock_create_stt_model, mock_transcriber):
        runtime = SimpleNamespace(
            user_audio_recorder=SimpleNamespace(source="mic"),
            speaker_audio_recorder=SimpleNamespace(source="speaker"),
            convo="conversation",
            set_transcriber=MagicMock(),
        )
        transcriber_instance = MagicMock()
        mock_transcriber.return_value = transcriber_instance
        mock_create_stt_model.return_value = "model"

        created = stt.create_transcriber(
            name="whisper.cpp",
            config={"General": {}, "WhisperCpp": {}, "OpenAI": {}},
            api=False,
            runtime=runtime,
        )

        self.assertIs(created, transcriber_instance)
        mock_transcriber.assert_called_once()
        runtime.set_transcriber.assert_called_once_with(transcriber_instance)


if __name__ == "__main__":
    unittest.main()
