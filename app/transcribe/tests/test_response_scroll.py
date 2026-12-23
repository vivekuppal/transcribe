"""Tests for scrolling in the response, with a real textbox."""

import tkinter as tk
import unittest

import customtkinter as ctk

from app.transcribe.desktop.display import DesktopDisplayManager

FIRST = "".join(f"Line {number} of the first response\n" for number in range(100))
SECOND = "".join(f"Line {number} of the second response\n" for number in range(100))


class TestResponseScroll(unittest.TestCase):
    def setUp(self):
        try:
            self.window = ctk.CTk()
        except tk.TclError as error:
            self.skipTest(f"No display: {error}")
        self.addCleanup(self.window.destroy)
        self.window.geometry("500x300")
        self.textbox = ctk.CTkTextbox(self.window, wrap="word")
        self.textbox.pack(fill="both", expand=True)
        self.textbox.insert("0.0", "Welcome to Transcribe")
        self.manager = DesktopDisplayManager(ui_font_size=20)

    def show(self, response, number=1):
        self.manager._show_response(self.textbox, response, number)     # pylint: disable=protected-access
        self.window.update()

    def show_in_parts(self, response, start=200, number=1):
        for end in range(start, len(response) + 200, 200):
            self.show(response[:end], number)
        self.assertEqual(self.textbox.get("0.0", "end-1c"), response)

    def first_line(self):
        """The number of the first line that is visible."""
        self.window.update()
        return int(self.textbox.index("@0,0").split(".")[0])

    def test_long_response_is_shown_from_its_start(self):
        self.show_in_parts(FIRST)
        self.assertEqual(self.first_line(), 1)

    def test_view_and_selection_stay_while_the_response_grows(self):
        self.show(FIRST[:2000])
        self.textbox.yview_moveto(0.3)
        line = self.first_line()
        self.assertGreater(line, 5)
        self.textbox.tag_add("sel", "10.0", "10.8")
        self.show_in_parts(FIRST, 2000)
        self.assertEqual(self.first_line(), line)
        self.assertEqual(self.textbox.get("sel.first", "sel.last"), "Line 9 o")

    def test_next_response_is_shown_from_its_start(self):
        self.show_in_parts(FIRST)
        self.textbox.yview_moveto(1)
        self.assertGreater(self.first_line(), 50)
        self.show_in_parts(SECOND, number=2)
        self.assertEqual(self.first_line(), 1)

    def test_next_response_that_begins_with_the_whole_previous_one_is_shown_from_its_start(self):
        for response in (FIRST + SECOND, FIRST):
            with self.subTest(is_longer=response != FIRST):
                self.show(FIRST, number=1)
                self.textbox.yview_moveto(1)
                self.assertGreater(self.first_line(), 50)
                self.show(response, number=2)
                self.assertEqual(self.first_line(), 1)
                self.assertEqual(self.textbox.get("0.0", "end-1c"), response)


if __name__ == "__main__":
    unittest.main()
