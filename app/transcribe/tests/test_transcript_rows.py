"""Tests for showing transcript rows in the window."""

import tkinter as tk
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.transcribe.appui import AppUI
from app.transcribe.desktop.display import DesktopDisplayManager
from app.transcribe.uicomp.selectable_text import SelectableText


class TestTranscriptRows(unittest.TestCase):
    def setUp(self):
        root = tk.Tk()
        self.addCleanup(root.destroy)
        root.withdraw()
        self.text = SelectableText(root)
        self.queued = []
        self.convo = SimpleNamespace(clear_count=0)
        self.manager = DesktopDisplayManager()
        self.manager.bind_ui(SimpleNamespace(transcript_text=self.text,
                                             global_vars=SimpleNamespace(convo=self.convo),
                                             enqueue_ui_action=lambda *action: self.queued.append(action)))

    def run_queued(self):
        for callback, *args in self.queued:
            callback(*args)
        self.queued.clear()

    def add(self, speaker, words):
        self.manager.queue_add_transcript_line(speaker, f"{speaker}: [{words}]\n")

    def update(self, speaker, words):
        self.manager.queue_update_last_row(speaker, f"{speaker}: [{words}]\n")

    def shown(self):
        self.run_queued()
        return self.text.text_widget.get("1.0", "end-1c")

    def test_update_does_not_move_the_row(self):
        self.add("You", "Hello")
        self.add("Speaker", "Good")
        self.update("You", "Hello there")
        self.update("Speaker", "Good morning")

        self.assertEqual(self.shown(), "You: [Hello there]\n\nSpeaker: [Good morning]\n\n")

    def test_update_changes_only_the_latest_row(self):
        self.add("Speaker", "One")
        self.add("Speaker", "Two")
        self.update("Speaker", "Two\nSpeaker: three")
        self.update("Speaker", "Two and three")

        self.assertEqual(self.shown(), "Speaker: [One]\n\nSpeaker: [Two and three]\n\n")

    def open_window(self, *rows):
        """Open the window when there are already rows, as Conversation returns them."""
        convo = SimpleNamespace(set_handlers=lambda *_, **__: [
            (speaker, f"{speaker}: [{words}]\n") for speaker, words in rows])
        self.manager.ui.response_textbox = None
        self.manager.ui.update_interval_slider = self.manager.ui.update_interval_slider_label = None
        with patch.object(self.manager, "update_response_ui"):
            self.manager.update_initial_transcripts(SimpleNamespace(convo=convo, responder=None))

    def test_update_of_a_row_from_before_the_window_opened_keeps_the_spacing(self):
        self.open_window(("You", "Prompt"), ("Speaker", "Hel"), ("You", "Yes"))
        self.assertEqual(self.shown(), "You: [Prompt]\n\nSpeaker: [Hel]\n\nYou: [Yes]\n\n")

        self.update("Speaker", "Hello")
        self.update("Speaker", "Hello all")
        self.assertEqual(self.shown(), "You: [Prompt]\n\nSpeaker: [Hello all]\n\nYou: [Yes]\n\n")

    def test_row_with_several_lines_from_before_the_window_opened_is_replaced_completely(self):
        self.open_window(("Speaker", "One\n\nSpeaker: two\nthree"), ("You", "Yes"))
        self.update("Speaker", "One two three four")

        self.assertEqual(self.shown(), "Speaker: [One two three four]\n\nYou: [Yes]\n\n")

    def test_only_the_latest_row_from_before_the_window_opened_changes(self):
        self.open_window(("Speaker", "One"), ("Speaker", "Two"), ("You", "Yes"), ("Speaker", "Three"))
        self.update("Speaker", "Three and four")

        self.assertEqual(self.shown(), "Speaker: [One]\n\nSpeaker: [Two]\n\nYou: [Yes]\n\n"
                                       "Speaker: [Three and four]\n\n")

    def test_edited_row_is_replaced_by_the_next_update(self):
        self.add("You", "Hello")
        self.add("Speaker", "Goot")
        self.run_queued()
        self.text.replace_line("3.0", "Speaker: Good")
        self.assertEqual(self.shown(), "You: [Hello]\n\nSpeaker: Good\n\n")

        self.update("Speaker", "Good morning")
        self.assertEqual(self.shown(), "You: [Hello]\n\nSpeaker: [Good morning]\n\n")

    def test_selected_text_in_another_row_stays_selected(self):
        self.add("You", "Hello")
        self.add("Speaker", "Good")
        self.run_queued()
        self.text.text_widget.tag_add("sel", "1.6", "1.11")
        self.update("Speaker", "Good morning")
        self.run_queued()

        self.assertEqual(self.text.text_widget.get("sel.first", "sel.last"), "Hello")

    def test_only_rows_from_after_a_clear_are_shown(self):
        def clear_transcriber_context(_):       # a worker writes text just before and after the clear
            self.update("Speaker", "old text")
            self.convo.clear_count += 1
            self.add("Speaker", "new")

        self.add("You", "old")
        self.run_queued()
        self.add("Speaker", "old")
        self.manager.queue_upsert_partial_row("Speaker:1", "Speaker: [old]\n")
        self.manager.queue_finalize_partial_row("Speaker:1", "Speaker: [old]\n")
        AppUI.clear_transcript(SimpleNamespace(
            display_manager=self.manager,
            global_vars=SimpleNamespace(audio_queue=None, transcriber=SimpleNamespace(
                clear_transcriber_context=clear_transcriber_context))))
        self.add("You", "new")
        self.update("You", "new text")

        self.assertEqual(self.shown(), "Speaker: [new]\n\nYou: [new text]\n\n")


if __name__ == "__main__":
    unittest.main()
