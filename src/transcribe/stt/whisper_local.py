"""The Whisper models of OpenAI with the package openai-whisper."""

import datetime
import importlib.util
import os
import sys

import openai

from transcribe.audio import audio_format
from transcribe.stt.base import MODELS_DIR, STTModelInterface, segment_from_mapping, single_segment
from transcribe.stt.gpu import print_gpu_status
from transcribe.stt.speech import find_speech
from transcribe.stt.transcription_result import TranscriptionHypothesis
from transcribe.common import utilities

# These packages take seconds to import, so only the engines that need them import them.
# pylint: disable=import-outside-toplevel


class WhisperSTTModel(STTModelInterface):
    """Speech to Text using the Whisper Local model
    """
    provider = "whisper"
    # If text repeats, or if it is unlikely, Whisper tries again with the next temperature.
    TEMPERATURES = (0, 0.6, 0.9)
    MIN_LOG_PROBABILITY = -1    # The limit of Whisper. Text is unlikely below it.
    MAX_COMPRESSION_RATIO = 2.4     # The limit of Whisper. Text that repeats is above it.
    MAX_SECONDS_AT_ONCE = 30    # Whisper splits longer audio, and decides about each part.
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
                  "somebody speaks. Run 'pip install -r requirements.txt' in the folder of Transcribe.")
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
        if speech == []:    # More tries would only take time.
            result = self._run_model(audio, 0)
        elif len(audio) > self.MAX_SECONDS_AT_ONCE * audio_format.SAMPLE_RATE:
            result = self._run_model(audio, self.TEMPERATURES)
        else:
            result = self._run_again_if_text_repeats(audio)
        if speech is None:
            return result
        segments = [segment for segment in result['segments']
                    if any(start < segment['end'] and segment['start'] < end for start, end in speech)
                    or not self._looks_invented(segment)]
        if len(segments) == len(result['segments']):
            return result
        return {**result, 'text': ''.join(segment['text'] for segment in segments), 'segments': segments}

    def _run_again_if_text_repeats(self, audio) -> dict:
        """The words of a later try are more random. So they are only used instead of text that repeats, and only
        if Whisper finds them likely. For text that is only unlikely, the first try is the best one."""
        result = self._run_model(audio, 0)
        if all(segment['compression_ratio'] <= self.MAX_COMPRESSION_RATIO for segment in result['segments']):
            return result
        result = self._run_model(audio, self.TEMPERATURES)
        segments = [segment for segment in result['segments']
                    if segment['temperature'] == 0 or segment['avg_logprob'] >= self.MIN_LOG_PROBABILITY]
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
            segment_from_mapping(index, segment, offset_seconds=audio_start_seconds)
            for index, segment in enumerate(response.get("segments", []))
        ] if response else []
        return TranscriptionHypothesis(
            provider=self.provider,
            text=text,
            segments=segments or single_segment(text, audio_start_seconds, audio_end_seconds),
            audio_start_seconds=audio_start_seconds,
            audio_end_seconds=audio_end_seconds,
        )
