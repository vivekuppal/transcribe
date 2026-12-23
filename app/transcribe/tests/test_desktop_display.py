"""Unit tests for desktop display helpers."""

import unittest
from types import SimpleNamespace

from app.transcribe.desktop.display import DesktopDisplayManager


class FakeTranscriptText:
    """Transcript widget double for display manager tests."""

    def __init__(self):
        self.calls = []
        self.text_widget = None

    def add_text_to_bottom(self, text):
        self.calls.append(("add_text_to_bottom", text))

    def scroll_to_bottom(self):
        self.calls.append(("scroll_to_bottom",))


class FakeTextbox:
    """Textbox double that records text operations."""

    def __init__(self):
        self.configure_calls = []
        self.insert_calls = []
        self.delete_calls = []
        self.see_calls = []
        self.after_calls = []
        self.text = ""

    def get(self, start, end):
        return self.text

    def configure(self, **kwargs):
        self.configure_calls.append(kwargs)

    def tag_ranges(self, tag_name):
        return ()

    def delete(self, start, end):
        self.delete_calls.append((start, end))
        self.text = ""

    def insert(self, start, text):
        self.insert_calls.append((start, text))
        self.text += text

    def see(self, where):
        self.see_calls.append(where)

    def after(self, delay, callback, *args):
        self.after_calls.append((delay, callback, args))


class TestDesktopDisplayManager(unittest.TestCase):
    def setUp(self):
        self.manager = DesktopDisplayManager(ui_font_size=20)
        self.transcript_text = FakeTranscriptText()
        self.response_textbox = FakeTextbox()
        self.interval_label = FakeTextbox()
        self.interval_slider = SimpleNamespace(get=lambda: 5)
        self.ui = SimpleNamespace(
            transcript_text=self.transcript_text,
            response_textbox=self.response_textbox,
            update_interval_slider_label=self.interval_label,
            update_interval_slider=self.interval_slider,
            enqueue_ui_action=lambda callback, *args: self.enqueued.append((callback, args)),
            global_vars=SimpleNamespace(responder=SimpleNamespace(response_number=1)),
        )
        self.enqueued = []
        self.manager.bind_ui(self.ui)

    def test_write_response_text_updates_textbox_state(self):
        self.manager.write_response_text("response text")

        self.assertEqual(
            self.response_textbox.configure_calls,
            [{"state": "normal"}, {"state": "disabled"}],
        )
        self.assertEqual(self.response_textbox.insert_calls[-1], ("0.0", "response text"))
        self.assertEqual(self.response_textbox.see_calls, ["0.0"])

    def test_update_response_ui_writes_response_and_reschedules(self):
        responder = SimpleNamespace(response="assistant response", response_number=1, update_response_interval=lambda value: value)
        runtime = SimpleNamespace(responder=SimpleNamespace(enabled=True), update_response_now=False, previous_response=None)

        self.manager.update_response_ui(
            responder,
            self.response_textbox,
            self.interval_label,
            self.interval_slider,
            runtime,
        )

        self.assertEqual(self.response_textbox.insert_calls[-1], ("0.0", "assistant response"))
        self.assertEqual(self.response_textbox.after_calls[0][0], 300)

    def test_response_is_only_drawn_when_it_changed(self):
        responder = SimpleNamespace(response="first", response_number=1, update_response_interval=lambda value: value)
        runtime = SimpleNamespace(responder=SimpleNamespace(enabled=True), update_response_now=False, previous_response=None)

        def poll():
            self.manager.update_response_ui(responder, self.response_textbox, self.interval_label,
                                            self.interval_slider, runtime)

        poll()
        poll()
        self.manager.write_response_text("first")
        self.assertEqual(len(self.response_textbox.insert_calls), 1)
        self.assertEqual(len(self.response_textbox.see_calls), 1)       # the user can scroll

        runtime.previous_response = "of an earlier row"
        poll()
        runtime.previous_response = None
        poll()
        self.assertEqual([text for _, text in self.response_textbox.insert_calls], ["first", "of an earlier row", "first"])


if __name__ == "__main__":
    unittest.main()
