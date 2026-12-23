"""Desktop application runtime composition."""

from transcribe.ui.bindings import DesktopCommandBinder
from transcribe.ui.controller import DesktopController
from transcribe.ui.display import DesktopDisplayManager
from transcribe.ui.presenter import DesktopPresenter
from transcribe.ui.runtime import (
    initialize_desktop_runtime,
    initiate_app_threads,
    initiate_db,
    shutdown,
    start_audio_capture,
)
from transcribe.ui.services import (
    ActionLogService,
    BrowserService,
    ConversationInsightsService,
    SettingsService,
    TranscriptIOService,
)
from transcribe.ui.view import DesktopViewBuilder
from transcribe.ui.workflows import DesktopWorkflowService

__all__ = [
    "ActionLogService",
    "BrowserService",
    "ConversationInsightsService",
    "DesktopCommandBinder",
    "DesktopController",
    "DesktopDisplayManager",
    "DesktopPresenter",
    "DesktopViewBuilder",
    "DesktopWorkflowService",
    "SettingsService",
    "TranscriptIOService",
    "initialize_desktop_runtime",
    "initiate_app_threads",
    "initiate_db",
    "shutdown",
    "start_audio_capture",
]
