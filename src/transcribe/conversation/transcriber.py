"""Runtime contract shared by file/window and persistent streaming transcribers."""

from __future__ import annotations

from abc import ABC, abstractmethod


class TranscriberInterface(ABC):
    """Common lifecycle and control surface used by the desktop application."""

    transcribe: bool
    # Time (time.monotonic) of the first change of the transcript that no response has covered yet.
    unread_since: float | None = None

    @abstractmethod
    def set_source_properties(self, mic_source=None, speaker_source=None):
        """Update capture formats after device selection."""

    @abstractmethod
    def set_source_enabled(self, source_name: str, enabled: bool):
        """Apply source enablement to provider resources when required."""

    @abstractmethod
    def set_transcription_enabled(self, enabled: bool):
        """Pause or resume transcription resources."""

    @abstractmethod
    def set_language(self, lang: str):
        """Update the expected source-audio language."""

    def has_finished_text(self, speaking: set[str]) -> bool:
        """Whether there is new text of somebody who finished speaking.
        Args:
          speaking: Sources that have speech now
        """
        del speaking
        return self.unread_since is not None

    def mark_text_as_read(self):
        """Only text that changes from now on is new."""
        self.unread_since = None

    @abstractmethod
    def stop(self):
        """Release provider resources."""
