"""The Whisper API of OpenAI."""

import openai

from transcribe.audio import audio_format
from transcribe.stt.base import STTModelInterface, single_segment
from transcribe.stt.transcription_result import TranscriptSegment, TranscriptionHypothesis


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
            segments=segments or single_segment(text, audio_start_seconds, audio_end_seconds),
            audio_start_seconds=audio_start_seconds,
            audio_end_seconds=audio_end_seconds,
        )
