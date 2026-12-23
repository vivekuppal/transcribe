"""Core application state shared across the desktop runtime."""

from __future__ import annotations

import os
import queue
import datetime
from typing import TYPE_CHECKING

from transcribe.common import constants
from transcribe.conversation.conversation import Conversation

from transcribe.common import task_queue, utilities

from transcribe.audio import audio_recorder as ar

if TYPE_CHECKING:
    from transcribe.audio.audio_player import AudioPlayer
    from transcribe.conversation.transcriber import TranscriberInterface


class AppRuntime:
    """Explicit runtime state for a single application instance."""

    audio_queue: queue.Queue = None
    user_audio_recorder: ar.BaseRecorder = None
    speaker_audio_recorder: ar.BaseRecorder = None
    audio_player_var: "AudioPlayer" = None
    transcriber: "TranscriberInterface" = None
    responder = None
    update_response_now: bool = False
    read_response: bool = False
    previous_response: str = None
    start: datetime.datetime = None
    task_worker = None
    main_window = None
    data_dir = None
    db_file_path: str = None
    current_working_dir: str = None
    db_context: dict = None
    convo: Conversation = None
    _initialized: bool = False

    def __init__(self):
        if self._initialized:
            return

        if self.audio_queue is None:
            self.audio_queue = queue.Queue()

        self.convo = Conversation(self)
        self.start = datetime.datetime.now()
        self.task_worker = task_queue.TaskQueue()
        self.data_dir = utilities.get_data_path(app_name="Transcribe")

        zip_file_name = utilities.incrementing_filename(
            filename=f"{self.data_dir}/logs/transcript",
            extension="zip",
        )
        zip_params = {
            "task_type": task_queue.TaskQueueEnum.ZIP_TASK,
            "folder_path": f"{self.data_dir}/logs",
            "zip_file_name": zip_file_name,
            "skip_zip_files": True,
        }
        self.task_worker.add(**zip_params)
        self.current_working_dir = os.path.dirname(os.path.realpath(__file__))

        utilities.ensure_directory_exists(f"{self.data_dir}/logs")
        db_log_file = utilities.incrementing_filename(
            filename=f"{self.data_dir}/logs/db",
            extension="log",
        )
        self.db_file_path = f"{self.data_dir}/logs/app.db"
        self.db_context = {
            "db_file_path": self.db_file_path,
            "current_working_dir": self.current_working_dir,
            "db_log_file": db_log_file,
        }
        self._initialized = True

    def set_transcriber(self, transcriber):
        """Set the transcriber used across the application."""
        self.transcriber = transcriber

    def initiate_audio_devices(self, config: dict):
        """Initialize the active microphone and speaker devices."""
        logs = f"{utilities.get_data_path(app_name='Transcribe')}/logs"
        general = config["General"]

        def chosen_index(device: str):
            index = int(general[f"{device}_device_index"])
            return None if index == -1 or general[f"disable_{device}"] else index

        self.user_audio_recorder = ar.open_recorder(
            ar.MicRecorder, "microphone", source_name=constants.PERSONA_YOU,
            audio_file_name=f"{logs}/mic.wav", device_index=chosen_index("mic"))
        self.speaker_audio_recorder = ar.open_recorder(
            ar.SpeakerRecorder, "speaker", source_name=constants.PERSONA_SPEAKER,
            audio_file_name=f"{logs}/speaker.wav", device_index=chosen_index("speaker"))

    def set_read_response(self, value: bool):
        """Signal that the current response should be read aloud."""
        self.read_response = value
        if self.audio_player_var is not None:
            self.audio_player_var.read_response = value


def create_app_runtime() -> AppRuntime:
    """Create a new application runtime instance."""
    return AppRuntime()


class TranscriptionGlobals(AppRuntime):
    """Compatibility singleton wrapper for legacy imports."""

    _default_instance = None

    def __new__(cls, *args, **kwargs):
        if cls._default_instance is None:
            cls._default_instance = super().__new__(cls)
        return cls._default_instance


T_GLOBALS = TranscriptionGlobals()
