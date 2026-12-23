"""Tests for View > Hide Transcript, with real widgets."""

import tkinter as tk
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import customtkinter as ctk

from app.transcribe.desktop.bindings import DesktopCommandBinder
from app.transcribe.desktop.controller import DesktopController
from app.transcribe.desktop.view import DesktopViewBuilder


class TestHideTranscript(unittest.TestCase):
    def setUp(self):
        try:
            self.ui = ctk.CTk()
        except tk.TclError as error:
            self.skipTest(f"No display: {error}")
        self.addCleanup(self.ui.destroy)
        self.ui.geometry("900x400")
        self.ui.ui_font_size = 20
        self.ui.global_vars = SimpleNamespace(convo=MagicMock())
        self.ui.main_frame = ctk.CTkFrame(self.ui)
        self.ui.main_frame.pack(fill="both", expand=True)
        self.controller = DesktopController(config={}, runtime=MagicMock(), action_log_service=MagicMock(),
                                            workflow_service=MagicMock())
        self.controller.bind_ui(self.ui)
        for name in ("save_file", "set_transcript_state", "clear_transcript", "copy_to_clipboard",
                     "enable_disable_speaker", "enable_disable_microphone", "open_github", "open_support", "show_about"):
            setattr(self.ui, name, MagicMock())
        self.ui.show_hide_transcript = self.controller.show_hide_transcript
        builder = DesktopViewBuilder()
        builder.create_menus(self.ui)
        builder.create_transcript_panel(self.ui)
        builder.create_response_panel(self.ui)
        DesktopCommandBinder().bind_menus(self.ui)
        self.ui.update()

    def state(self):
        """The label of the menu, whether the transcript is visible, and the width and position of the response."""
        self.ui.update()
        return (self.ui.viewmenu.entrycget(0, "label"), bool(self.ui.transcript_text.winfo_viewable()),
                self.ui.right_frame.winfo_width(), self.ui.right_frame.winfo_x())

    def test_response_uses_the_space_of_the_hidden_transcript(self):
        before = self.state()
        self.assertEqual(before[:2], ("Hide Transcript", True))

        self.ui.viewmenu.invoke(0)
        label, is_visible, width, _ = self.state()
        self.assertEqual((label, is_visible), ("Show Transcript", False))
        self.assertGreater(width, before[2] * 1.5)

        self.ui.viewmenu.invoke(0)
        self.assertEqual(self.state(), before)

    def test_f9_hides_and_shows_the_transcript(self):
        self.ui.event_generate("<F9>")
        self.assertFalse(self.state()[1])
        self.ui.event_generate("<F9>")
        self.assertTrue(self.state()[1])

    def test_rows_that_arrive_while_it_is_hidden_are_there_later(self):
        self.controller.show_hide_transcript()
        self.ui.transcript_text.add_keyed_row("You", "You: [Hello]\n")
        self.controller.show_hide_transcript()
        self.assertIn("Hello", self.ui.transcript_text.text_widget.get("1.0", "end"))


if __name__ == "__main__":
    unittest.main()
