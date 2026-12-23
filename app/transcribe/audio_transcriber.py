"""Encapsulates all Speech to Text functionality
"""
import contextlib
import queue
import time
import threading
import datetime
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


class _AudioSource:
    """Audio waiting to be transcribed, and the current phrase, of the microphone or the speaker.

    A worker thread owns the source. The lock is for clearing, which happens on other threads.
    """

    def __init__(self):
        self.queue = queue.Queue()      # (audio, time spoken), as captured
        self.lock = threading.Lock()
        self.cleared_at = None          # audio captured before this time (UTC) is ignored
        self._reset()

    def _reset(self):
        self.audio = bytes()            # rolling window of the current phrase
        self.start_seconds = 0.0        # position of the window in the phrase
        self.pending_bytes = 0          # audio at the end of the window that was never transcribed
        self.phrase_time = None         # when the current phrase was first spoken
        self.last_spoken = None
        self.new_phrase = True          # the current phrase has no transcript row yet

    def clear(self, cleared_at: datetime.datetime):
        """Forget all audio captured until now. The caller holds the lock."""
        self.cleared_at = cleared_at
        self._reset()

    def starts_new_phrase(self, time_spoken: datetime.datetime) -> bool:
        """Whether audio follows a pause that is long enough to start a new phrase."""
        last_spoken = self.last_spoken      # a clear on another thread can reset it at any time
        return last_spoken is None or time_spoken - last_spoken > datetime.timedelta(seconds=PHRASE_TIMEOUT)

    def add(self, audio: bytes, time_spoken: datetime.datetime, window_bytes: int):
        """Append captured audio and trim it to the rolling window."""
        with self.lock:
            if self.cleared_at is not None and time_spoken <= self.cleared_at:
                return
            if self.starts_new_phrase(time_spoken):
                self._reset()
                self.phrase_time = time_spoken
            self.last_spoken = time_spoken
            self.audio += audio
            self.pending_bytes += len(audio)

            trim_bytes = len(self.audio) - window_bytes
            if window_bytes > 0 and trim_bytes > 0:
                self.audio = self.audio[trim_bytes:]
                self.start_seconds += trim_bytes / BYTES_PER_SECOND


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
        # Local engines handle one request at a time. Others can serve both sources at once.
        self._model_lock = contextlib.nullcontext() if model.supports_concurrent_requests else threading.Lock()
        self.config = config
        general_config = self.config.get("General", {})
        self.live_transcript_manager = LiveTranscriptManager(config=config)
        window_seconds = float(
            general_config.get("live_transcription_window_seconds", DEFAULT_WINDOW_SECONDS)
        )
        self._window_bytes = int(window_seconds * audio_format.SAMPLE_RATE) * audio_format.SAMPLE_WIDTH
        self.live_transcription_audio_context_seconds = float(
            general_config.get("live_transcription_audio_context_seconds", DEFAULT_AUDIO_CONTEXT_SECONDS)
        )
        self.clear_transcript_periodically: bool = \
            self.config['General']['clear_transcript_periodically']
        self.clear_transcript_interval_seconds: int = \
            self.config['General']['clear_transcript_interval_seconds']
        # Determines if transcription is enabled for the application. By default it is enabled.
        self.transcribe = True
        self._sources = {name: _AudioSource() for name in (constants.PERSONA_YOU, constants.PERSONA_SPEAKER)}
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
        """Hand captured audio to one worker per source, so that a slow transcription of
        the speaker does not hold back the microphone, or the other way round.
        Args:
          audio_queue: queue object with captured audio of all sources
        """
        logger.info(self.__class__.__name__)
        for name in self._sources:
            threading.Thread(target=self._transcribe_source, args=(name,),
                             name=f"Transcribe {name}", daemon=True).start()
        while True:
            who_spoke, data, time_spoken = audio_queue.get()
            self._sources[who_spoke].queue.put((data, time_spoken))

    def _transcribe_source(self, who_spoke: str):
        """Transcribe one source. Audio that arrived during a request goes into the next one
        together, so the delay does not grow when transcription is slower than speech."""
        source = self._sources[who_spoke]
        while True:
            waiting = [source.queue.get()]
            with contextlib.suppress(queue.Empty):
                while True:
                    waiting.append(source.queue.get_nowait())
            logger.info(f'{who_spoke}: {len(waiting)} audio records waiting')

            for data, time_spoken in waiting:
                if not self.transcribe:
                    continue
                if source.starts_new_phrase(time_spoken) or self._is_request_full(source, data):
                    self._transcribe_pending(who_spoke)
                source.add(data, time_spoken, self._window_bytes)
            self._transcribe_pending(who_spoke)

    def _is_request_full(self, source: _AudioSource, data: bytes) -> bool:
        """Whether more audio would leave too little of the window for text that was already seen.
        New text is joined to the existing text where the two overlap."""
        return 0 < self._window_bytes < 2 * (source.pending_bytes + len(data))

    def _transcribe_pending(self, who_spoke: str):
        """Transcribe the current phrase if it has audio that was never transcribed."""
        source = self._sources[who_spoke]
        with source.lock:
            if not self.transcribe or source.pending_bytes == 0:
                return
            source.pending_bytes = 0
            audio = source.audio
            start_seconds = source.start_seconds
            cleared_at = source.cleared_at

        try:
            with self._model_lock, duration.Duration('Transcription (Speech to Text)', screen=False):
                response = self.stt_model.transcribe_pcm(audio)
            if not response or not self.stt_model.process_response(response):
                return
            hypothesis = self.stt_model.normalize_response(
                response,
                audio_start_seconds=start_seconds,
                audio_end_seconds=start_seconds + len(audio) / BYTES_PER_SECOND,
            )
            # The lock is held until the text is written, so a clear cannot happen in between.
            with source.lock:
                if source.cleared_at != cleared_at:
                    return
                live_update = self.live_transcript_manager.process_hypothesis(
                    speaker=who_spoke,
                    hypothesis=hypothesis,
                    new_phrase=source.new_phrase,
                )
                logger.info(f'{who_spoke}: transcribed text: {live_update.text}')
                if not live_update.changed or live_update.text.lower() == 'you':
                    return
                self.update_transcript(who_spoke, live_update.text, source.phrase_time,
                                       update_previous=live_update.update_previous)
                source.new_phrase = False
            self.transcript_changed_event.set()
        except Exception as exception:  # pylint: disable=broad-except
            # The worker has to survive, or this source would stay silent.
            print(exception)

    def update_transcript(self, who_spoke, text, time_spoken, update_previous: bool):
        """Update transcript with new data
        Args:
        who_spoke: Person this audio is attributed to
        text: Actual spoken words
        time_spoken: Time at which audio was taken, relative to start time
        update_previous: Replace the latest row of this person instead of adding one
        """
        self.conversation.update_conversation(persona=who_spoke,
                                              time_spoken=time_spoken,
                                              text=text,
                                              update_previous=update_previous)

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
          audio_queue: queue object with captured audio. It needs no change, because
                       audio captured before the reset is ignored.
        """
        del audio_queue
        logger.info(AudioTranscriber.clear_transcriber_context.__name__)
        self.clear_transcript_data()

    def clear_transcript_data(self):
        """Clears all internal data associated with the transcript
        """
        with contextlib.ExitStack() as locks:
            for source in self._sources.values():
                locks.enter_context(source.lock)
            cleared_at = datetime.datetime.utcnow()
            for source in self._sources.values():
                source.clear(cleared_at)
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
