"""Desktop controller for the Windows application UI."""

from __future__ import annotations

from typing import TYPE_CHECKING

import customtkinter as ctk

from transcribe.common import constants
from transcribe.state import AppRuntime
from transcribe.ui.presenter import DesktopPresenter
from transcribe.ui.services import (
    ActionLogService,
    BrowserService,
    ConversationInsightsService,
    SettingsService,
    TranscriptIOService,
)
from transcribe.ui.workflows import DesktopWorkflowService

from transcribe.common import app_logging as al

if TYPE_CHECKING:
    from transcribe.ui.appui import AppUI


logger = al.get_module_logger(al.UI_LOGGER)


class DesktopController:
    """Coordinates desktop actions between background services and the UI."""

    def __init__(
        self,
        config: dict,
        runtime: AppRuntime,
        action_log_service: ActionLogService = None,
        settings_service: SettingsService = None,
        transcript_io_service: TranscriptIOService = None,
        browser_service: BrowserService = None,
        insights_service: ConversationInsightsService = None,
        workflow_service: DesktopWorkflowService = None,
        presenter: DesktopPresenter = None,
    ):
        self.config = config
        self.global_vars = runtime
        self.ui: AppUI | None = None
        self.presenter = presenter or DesktopPresenter()
        self.action_log_service = action_log_service or ActionLogService()
        self.settings_service = settings_service or SettingsService()
        self.transcript_io_service = transcript_io_service or TranscriptIOService()
        self.browser_service = browser_service or BrowserService()
        self.insights_service = insights_service or ConversationInsightsService()
        self.workflow_service = workflow_service or DesktopWorkflowService(
            runtime=self.global_vars,
            insights_service=self.insights_service,
        )

    def bind_ui(self, ui: "AppUI"):
        """Attach the active UI instance to the controller."""
        self.ui = ui
        self.presenter.bind_ui(ui)

    def set_audio_device_menus(self):
        """Apply configured audio-device startup state to the UI."""
        if not self.global_vars.speaker_audio_recorder.available:
            self.global_vars.transcriber.set_source_enabled(constants.PERSONA_SPEAKER, False)
            self.presenter.set_speaker_missing()
        elif self.config["General"]["disable_speaker"]:
            print("[INFO] Disabling Speaker")
            self.enable_disable_speaker()

        if not self.global_vars.user_audio_recorder.available:
            self.global_vars.transcriber.set_source_enabled(constants.PERSONA_YOU, False)
            self.presenter.set_microphone_missing()
        elif self.config["General"]["disable_mic"]:
            print("[INFO] Disabling Microphone")
            self.enable_disable_microphone()

    def copy_to_clipboard(self):
        """Copy the current transcript to the clipboard."""
        logger.info(f"{self.__class__.__name__}.copy_to_clipboard")
        self.capture_action("Copy transcript to clipboard")
        try:
            self.transcript_io_service.copy_transcript(self.global_vars.transcriber.get_transcript())
        except Exception as exception:
            logger.error(f"Error copying to clipboard: {exception}")

    def save_file(self):
        """Save transcript text to a file."""
        logger.info(f"{self.__class__.__name__}.save_file")
        filename = ctk.filedialog.asksaveasfilename(
            defaultextension=".txt",
            title="Save Transcription",
            filetypes=[("Text Files", "*.txt")],
        )
        self.capture_action(f"Save transcript to file:{filename}")
        if not filename:
            return
        try:
            self.transcript_io_service.save_transcript(
                transcript=self.global_vars.transcriber.get_transcript(),
                filename=filename,
            )
        except Exception as exception:
            logger.error(f"Error saving file {filename}: {exception}")

    def freeze_unfreeze(self):
        """Toggle continuous LLM responses."""
        logger.info(f"{self.__class__.__name__}.freeze_unfreeze")
        try:
            self.global_vars.responder.enabled = not self.global_vars.responder.enabled
            self.capture_action(
                f'{"Enabled " if self.global_vars.responder.enabled else "Disabled "} continuous LLM responses'
            )
            self.presenter.set_continuous_response_enabled(self.global_vars.responder.enabled)
        except Exception as exception:
            logger.error(f"Error toggling responder state: {exception}")

    def enable_disable_speaker(self):
        """Toggle speaker capture state."""
        try:
            self.global_vars.speaker_audio_recorder.enabled = not self.global_vars.speaker_audio_recorder.enabled
            self.global_vars.transcriber.set_source_enabled(
                constants.PERSONA_SPEAKER,
                self.global_vars.speaker_audio_recorder.enabled,
            )
            self.presenter.set_speaker_enabled(self.global_vars.speaker_audio_recorder.enabled)
            self.capture_action(
                f'{"Enabled " if self.global_vars.speaker_audio_recorder.enabled else "Disabled "} speaker input'
            )
        except Exception as exception:
            logger.error(f"Error toggling speaker state: {exception}")

    def enable_disable_microphone(self):
        """Toggle microphone capture state."""
        try:
            self.global_vars.user_audio_recorder.enabled = not self.global_vars.user_audio_recorder.enabled
            self.global_vars.transcriber.set_source_enabled(
                constants.PERSONA_YOU,
                self.global_vars.user_audio_recorder.enabled,
            )
            self.presenter.set_microphone_enabled(self.global_vars.user_audio_recorder.enabled)
            self.capture_action(
                f'{"Enabled " if self.global_vars.user_audio_recorder.enabled else "Disabled "} microphone input'
            )
        except Exception as exception:
            logger.error(f"Error toggling microphone state: {exception}")

    def show_hide_transcript(self):
        """Show or hide the transcript. Transcription continues when it is hidden."""
        try:
            visible = not self.presenter.is_transcript_visible()
            self.presenter.set_transcript_visible(visible)
            self.capture_action(f'{"Show" if visible else "Hide"} transcript')
        except Exception as exception:
            logger.error(f"Error showing or hiding the transcript: {exception}")

    def update_interval_slider_value(self, slider_value):
        """Persist the LLM response interval and update its label."""
        try:
            interval = self.settings_service.save_llm_response_interval(slider_value)
            self.presenter.set_response_interval(interval)
            self.capture_action(f"Update LLM response interval to {interval}")
        except Exception as exception:
            logger.error(f"Error updating slider value: {exception}")

    def get_response_now(self):
        """Generate an LLM response from the current transcript."""
        self.capture_action("Get LLM response now")
        self.workflow_service.start_response_workflow(
            response_generator=self.global_vars.responder.generate_response_from_transcript_no_check,
            on_response=self._enqueue_response_text,
            thread_name="GetResponseNow",
        )

    def get_response_selected_now_threaded(self, text: str):
        """Generate an LLM response for the selected transcript text."""
        self.workflow_service.run_response_workflow(
            response_generator=lambda: self.global_vars.responder.generate_response_for_selected_text(text),
            on_response=self._enqueue_response_text,
        )

    def get_response_now_threaded(self):
        """Generate an LLM response for the full transcript."""
        self.workflow_service.run_response_workflow(
            response_generator=self.global_vars.responder.generate_response_from_transcript_no_check,
            on_response=self._enqueue_response_text,
        )

    def update_response_ui_threaded(self, response_generator):
        """Run response generation off the UI thread and marshal updates back."""
        self.workflow_service.run_response_workflow(
            response_generator=response_generator,
            on_response=self._enqueue_response_text,
        )

    def get_response_selected_now(self):
        """Generate an LLM response for the selected transcript text."""
        self.capture_action("Get LLM response selected now")
        selected_text = self.presenter.get_selected_transcript_text()
        self.workflow_service.start_response_workflow(
            response_generator=lambda: self.global_vars.responder.generate_response_for_selected_text(selected_text),
            on_response=self._enqueue_response_text,
            thread_name="GetResponseSelectedNow",
        )

    def summarize_threaded(self):
        """Generate a summary off the UI thread."""
        self.workflow_service.run_summary_workflow(
            summarize_fn=self.global_vars.responder.summarize,
            on_loading=self._enqueue_loading_popup,
            on_close=self._enqueue_close_popup,
            on_message=self._enqueue_message_popup,
        )

    def word_cloud_threaded(self):
        """Generate a word cloud off the UI thread."""
        self.workflow_service.run_word_cloud_workflow(
            words_provider=self._get_word_cloud_words,
            on_close=self._enqueue_close_popup,
            on_word_cloud=self._enqueue_word_cloud_popup,
        )

    def summarize(self):
        """Start the summary worker thread."""
        self.capture_action("Get summary from LLM")
        self.workflow_service.start_summary_workflow(
            summarize_fn=self.global_vars.responder.summarize,
            on_loading=self._enqueue_loading_popup,
            on_close=self._enqueue_close_popup,
            on_message=self._enqueue_message_popup,
            thread_name="Summarize",
        )

    def word_cloud(self):
        """Start the word cloud worker thread."""
        self.capture_action("Generate word cloud")
        self.workflow_service.start_word_cloud_workflow(
            words_provider=self._get_word_cloud_words,
            on_close=self._enqueue_close_popup,
            on_word_cloud=self._enqueue_word_cloud_popup,
            thread_name="WordCloud",
        )

    def update_response_ui_and_read_now(self):
        """Generate a response and signal the audio player to read it aloud."""
        self.capture_action("Get LLM response now and read aloud")
        self.global_vars.set_read_response(True)
        self.get_response_now()

    def set_transcript_state(self):
        """Toggle transcription capture state."""
        logger.info(f"{self.__class__.__name__}.set_transcript_state")
        try:
            enabled = not self.global_vars.transcriber.transcribe
            self.global_vars.transcriber.set_transcription_enabled(enabled)
            self.capture_action(
                f'{"Enabled " if self.global_vars.transcriber.transcribe else "Disabled "} transcription.'
            )
            self.presenter.set_transcription_enabled(self.global_vars.transcriber.transcribe)
        except Exception as exception:
            logger.error(f"Error setting transcript state: {exception}")

    def open_link(self, url: str):
        """Open a URL in the default browser."""
        self.capture_action(f"Navigate to {url}.")
        try:
            self.browser_service.open_link(url)
        except Exception as exception:
            logger.error(f"Error opening URL {url}: {exception}")

    def open_github(self):
        """Open the GitHub repository page."""
        self.capture_action("open_github.")
        self.open_link("https://github.com/vivekuppal/transcribe?referer=desktop")

    def open_support(self):
        """Open the issue tracker."""
        self.capture_action("open_support.")
        self.open_link("https://github.com/vivekuppal/transcribe/issues/new?referer=desktop")

    def capture_action(self, action_text: str):
        """Append a UI action to the session log."""
        try:
            self.action_log_service.capture(action_text)
        except Exception as exception:
            logger.error(f"Error capturing action {action_text}: {exception}")

    def set_audio_language(self, lang: str):
        """Persist the STT audio language and update the live model."""
        try:
            self.settings_service.save_audio_language(
                lang=lang,
                transcriber=self.global_vars.transcriber,
            )
        except Exception as exception:
            logger.error(f"Error setting audio language: {exception}")

    def set_response_language(self, lang: str):
        """Persist the response language and update the system prompt."""
        try:
            self.settings_service.save_response_language(lang=lang, convo=self.global_vars.convo)
        except Exception as exception:
            logger.error(f"Error setting response language: {exception}")

    def _enqueue_response_text(self, response_string: str):
        """Queue response text rendering on the UI thread."""
        self.presenter.queue_response_text(response_string)

    def _enqueue_loading_popup(self, title: str, message: str):
        """Queue a loading popup on the UI thread."""
        self.presenter.queue_loading_popup(title, message)

    def _enqueue_close_popup(self):
        """Queue popup closure on the UI thread."""
        self.presenter.queue_close_popup()

    def _enqueue_message_popup(self, title: str, message: str):
        """Queue a text popup on the UI thread."""
        self.presenter.queue_message_popup(title, message)

    def _enqueue_word_cloud_popup(self, title: str, word_cloud):
        """Queue a word cloud popup on the UI thread."""
        self.presenter.queue_word_cloud_popup(title, word_cloud)

    def _get_word_cloud_words(self):
        """Return the transcript text used for word cloud generation."""
        return self.global_vars.convo.get_conversation(
            sources=[
                constants.PERSONA_YOU,
                constants.PERSONA_SPEAKER,
                constants.PERSONA_ASSISTANT,
            ],
            length=0,
        )
