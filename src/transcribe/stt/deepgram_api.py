"""The API of Deepgram."""

import datetime

from deepgram import DeepgramClient, FileSource, PrerecordedOptions

from transcribe.audio import audio_format
from transcribe.stt.base import STTModelInterface, single_segment
from transcribe.stt.transcription_result import TranscriptSegment, TranscriptionHypothesis
from transcribe.common import utilities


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
            segments=segments or single_segment(text, audio_start_seconds, audio_end_seconds),
            audio_start_seconds=audio_start_seconds,
            audio_end_seconds=audio_end_seconds,
        )
