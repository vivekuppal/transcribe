"""Encapsulates all Speech to Text functionality
"""
import os
import queue
import time
import threading
import datetime
import tempfile
# from db import AppDB as appdb
from . import constants, conversation
from .live_transcription import (
    DEFAULT_AUDIO_CONTEXT_SECONDS,
    DEFAULT_WINDOW_SECONDS,
    LiveTranscriptManager,
)
from .transcriber import TranscriberInterface
from sdk import audio_format
from tsutils import app_logging as al
from tsutils import duration


# There can be prompts for speech to text aspects as well, that have not been considered as yet.
# See the prompting section here https://platform.openai.com/docs/guides/speech-to-text/prompting

# pylint: disable=logging-fstring-interpolation
PHRASE_TIMEOUT = 3.05
BYTES_PER_SECOND = audio_format.SAMPLE_RATE * audio_format.SAMPLE_WIDTH * audio_format.CHANNELS
logger = al.get_module_logger(al.TRANSCRIBER_LOGGER)


class AudioTranscriber(TranscriberInterface):   # pylint: disable=C0115, R0902

    def __init__(self, mic_source, speaker_source, model,
                 convo: conversation.Conversation,
                 config: dict):
        logger.info(self.__class__.__name__)
        # Recorders deliver 16 kHz mono audio whatever the format of the device is.
        del mic_source, speaker_source
        # Transcript_data should be replaced with the conversation object.
        # We do not need to store transcription in 2 different places.
        # self.transcript_data = {"You": [], "Speaker": []}
        self.transcript_changed_event = threading.Event()
        self.stt_model = model
        # Same mutex is used for all audio sources. In case locking becomes an issue, can consider
        # using separate mutex for each audio source
        self.mutex = threading.Lock()
        self.config = config
        general_config = self.config.get("General", {})
        self.live_transcript_manager = LiveTranscriptManager(config=config)
        self.live_transcription_window_seconds = float(
            general_config.get("live_transcription_window_seconds", DEFAULT_WINDOW_SECONDS)
        )
        self.live_transcription_audio_context_seconds = float(
            general_config.get("live_transcription_audio_context_seconds", DEFAULT_AUDIO_CONTEXT_SECONDS)
        )
        self.clear_transcript_periodically: bool = \
            self.config['General']['clear_transcript_periodically']
        self.clear_transcript_interval_seconds: int = \
            self.config['General']['clear_transcript_interval_seconds']
        # Determines if transcription is enabled for the application. By default it is enabled.
        self.transcribe = True
        self.audio_sources_properties = {
            name: {
                "last_sample": bytes(),  # 16 kHz mono 16-bit PCM
                "buffer_start_seconds": 0.0,
                # Timestamp (UTC) for when the last transcribed audio record was put in queue
                "last_spoken": None,
                # bool
                "new_phrase": True,
                # mutex
                "mutex": self.mutex
            }
            for name in (constants.PERSONA_YOU, constants.PERSONA_SPEAKER)
        }
        self.conversation = convo

    def set_source_properties(self, mic_source=None, speaker_source=None):
        """Recorders deliver one audio format, so device properties are not needed here."""
        del mic_source, speaker_source

    def set_source_enabled(self, source_name: str, enabled: bool):
        """File/window providers do not own source capture resources."""
        del source_name, enabled

    def set_transcription_enabled(self, enabled: bool):
        """Pause or resume transcription without changing capture resources."""
        self.transcribe = bool(enabled)

    def set_language(self, lang: str):
        """Update the language on the configured file/window STT model."""
        self.stt_model.set_lang(lang)

    def stop(self):
        """File/window transcribers own no persistent provider resources."""

    def transcribe_audio_queue(self, audio_queue: queue.Queue):
        """Transcribe data from audio sources. In this case we have 2 sources, microphone, speaker.
        Args:
          audio_queue: queue object with reference to audio files
        """
        logger.info(self.__class__.__name__)
        while True:
            who_spoke, data, time_spoken = audio_queue.get()
            logger.info(f'Transcribe Audio Queue. Current time: {datetime.datetime.utcnow()} '
                        f'- Time Spoken: {time_spoken} by : {who_spoke}, queue_backlog - '
                        f'{audio_queue.qsize()}')
            self._update_last_sample_and_phrase_status(who_spoke, data, time_spoken)
            source_info = self.audio_sources_properties[who_spoke]

            text = ''
            update_previous = None
            try:
                file_descritor, path = tempfile.mkstemp(suffix=".wav")
                os.close(file_descritor)
                if self.transcribe:
                    audio_format.write_wav(path, source_info["last_sample"])
                    with duration.Duration('Transcription (Speech to Text)', screen=False):
                        logger.info(f'{datetime.datetime.now()} - Begin transcription')
                        response = self.stt_model.get_transcription(path)
                        raw_text = self.stt_model.process_response(response)
                        if raw_text != '':
                            audio_start_seconds, audio_end_seconds = \
                                self._get_audio_window_seconds(source_info)
                            hypothesis = self.stt_model.normalize_response(
                                response,
                                audio_start_seconds=audio_start_seconds,
                                audio_end_seconds=audio_end_seconds,
                            )
                            live_update = self.live_transcript_manager.process_hypothesis(
                                speaker=who_spoke,
                                hypothesis=hypothesis,
                                new_phrase=source_info["new_phrase"],
                            )
                            text = live_update.text if live_update.changed else ''
                            update_previous = live_update.update_previous

                        logger.info(f'{datetime.datetime.utcnow()} = Transcribed text: {text}')
                        logger.info(f'{datetime.datetime.utcnow()} - End transcription')

            except Exception as exception:
                print(exception)
            finally:
                # print(f'transcribe_audio_queue: file: {path} filesize: {os.path.getsize(path)}')
                os.unlink(path)

            if text != '' and text.lower() != 'you':
                self.update_transcript(
                    who_spoke,
                    text,
                    time_spoken,
                    update_previous=update_previous,
                )
                self.transcript_changed_event.set()

    def _update_last_sample_and_phrase_status(self, who_spoke, data, time_spoken):
        logger.info(AudioTranscriber._update_last_sample_and_phrase_status.__name__)
        if not self.transcribe:
            return
        source_info = self.audio_sources_properties[who_spoke]

        with source_info["mutex"]:
            # time_spoken - when current audio record was put into the queue (utc)
            if source_info["last_spoken"] and time_spoken - source_info["last_spoken"] \
                    > datetime.timedelta(seconds=PHRASE_TIMEOUT):
                source_info["last_sample"] = bytes()
                source_info["buffer_start_seconds"] = 0.0
                source_info["new_phrase"] = True
            else:
                source_info["new_phrase"] = False

            source_info["last_sample"] += data
            self._trim_audio_buffer_locked(source_info)
            source_info["last_spoken"] = time_spoken

    def _trim_audio_buffer_locked(self, source_info: dict):
        """Trim retained audio to the configured rolling live transcription window."""
        max_bytes = int(self.live_transcription_window_seconds * BYTES_PER_SECOND)
        max_bytes -= max_bytes % audio_format.SAMPLE_WIDTH
        if max_bytes <= 0 or len(source_info["last_sample"]) <= max_bytes:
            return

        trim_bytes = len(source_info["last_sample"]) - max_bytes
        source_info["last_sample"] = source_info["last_sample"][trim_bytes:]
        source_info["buffer_start_seconds"] += trim_bytes / BYTES_PER_SECOND

    def _get_audio_window_seconds(self, source_info: dict) -> tuple[float, float]:
        """Return the retained audio window boundaries in source-relative seconds."""
        with source_info["mutex"]:
            start_seconds = float(source_info.get("buffer_start_seconds", 0.0))
            duration_seconds = len(source_info["last_sample"]) / BYTES_PER_SECOND
            return start_seconds, start_seconds + duration_seconds

    def update_transcript(self, who_spoke, text, time_spoken, update_previous=None):
        """Update transcript with new data
        Args:
        who_spoke: Person this audio is attributed to
        text: Actual spoken words
        time_spoken: Time at which audio was taken, relative to start time
        """
        source_info = self.audio_sources_properties[who_spoke]
        if update_previous is None:
            update_previous = not source_info["new_phrase"]

        # if source_info["new_phrase"] or len(transcript) == 0:
        if not update_previous:
            self.conversation.update_conversation(persona=who_spoke,
                                                  time_spoken=time_spoken,
                                                  text=text)
        else:
            self.conversation.update_conversation(persona=who_spoke,
                                                  time_spoken=time_spoken,
                                                  text=text,
                                                  update_previous=True)

    def get_transcript(self, length: int = 0):
        """Get the audio transcript
        Args:
        length: Get the last length elements from the audio transcript.
                Default value = 0, gives the complete transcript
        """
        sources = [
            constants.PERSONA_YOU,
            constants.PERSONA_SPEAKER
            ]
        convo_object_return_value = self.conversation.get_conversation(
            sources=sources, length=length)
        return convo_object_return_value

    def clear_transcript_data_loop(self, audio_queue: queue.Queue):
        """Clear transcript data at a specified interval if needed.
        Args:
          audio_queue: queue object with reference to audio files
        """
        while True:
            if self.clear_transcript_periodically:
                self.clear_transcriber_context(audio_queue=audio_queue)
            time.sleep(self.clear_transcript_interval_seconds)

    def clear_transcriber_context(self, audio_queue: queue.Queue):
        """Reset the transcriber
        Args:
          textbox: textbox to be updated
          text: updated text
    """
        with self.mutex:
            # This method can be invoked from 2 different contexts.
            # Mutex ensures integrity of data for race conditions.
            logger.info(AudioTranscriber.clear_transcriber_context.__name__)
            self.clear_transcript_data()
            with audio_queue.mutex:
                audio_queue.queue.clear()

    def clear_transcript_data(self):
        """Clears all internal data associated with the transcript
        """
        self.audio_sources_properties["You"]["last_sample"] = bytes()
        self.audio_sources_properties["Speaker"]["last_sample"] = bytes()
        self.audio_sources_properties["You"]["buffer_start_seconds"] = 0.0
        self.audio_sources_properties["Speaker"]["buffer_start_seconds"] = 0.0

        self.audio_sources_properties["You"]["new_phrase"] = True
        self.audio_sources_properties["Speaker"]["new_phrase"] = True
        self.live_transcript_manager.clear()

        self.conversation.clear_conversation_data()


class WhisperTranscriber(AudioTranscriber):
    """Does local application specific processing related to WhisperTranscriber.
    Also processes the local application state as it relates to Whisper.
    Does not interact with the Whisper API or Local Whisper SDK.
    """


class WhisperCPPTranscriber(AudioTranscriber):
    """Does local application specific processing related to WhisperCPPTranscriber.
    Also processes the local application state as it relates to WhisperCPP.
    """


class DeepgramTranscriber(AudioTranscriber):
    """Does local application specific processing related to Deepgram.
    Also processes the local application state as it relates to Deepgram.
    Does not interact with the Deepgram API.
    """
