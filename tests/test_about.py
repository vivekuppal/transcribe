"""Tests for the version and for Help > About."""

import subprocess
import tempfile
import time
import tkinter as tk
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import customtkinter as ctk

from app.transcribe.desktop import services
from app.transcribe.desktop.bindings import DesktopCommandBinder
from app.transcribe.desktop.display import LAPPU_AI_URL, DesktopDisplayManager
from app.transcribe.version import VERSION


class TestVersion(unittest.TestCase):
    def test_package_shows_the_commit_it_was_built_from(self):
        with tempfile.TemporaryDirectory() as folder, \
                patch.object(services.utilities, "get_package_folder", return_value=folder), \
                patch.object(services.subprocess, "run") as run:
            Path(folder, "version.txt").write_text("abc1234\n", encoding="utf-8")
            self.assertEqual(services.describe_version(), f"Version {VERSION} (abc1234)")
            Path(folder, "version.txt").unlink()
            self.assertEqual(services.describe_version(), f"Version {VERSION}")
            run.assert_not_called()

    def test_source_code_shows_its_commit(self):
        with patch.object(services.subprocess, "run", return_value=SimpleNamespace(stdout="abc1234\n")):
            self.assertEqual(services.describe_version(), f"Version {VERSION} (abc1234)")

    def test_version_is_shown_without_git(self):
        for error in (FileNotFoundError(), subprocess.CalledProcessError(128, "git"),
                      subprocess.TimeoutExpired("git", 5)):
            with self.subTest(error=error), patch.object(services.subprocess, "run", side_effect=error):
                self.assertEqual(services.describe_version(), f"Version {VERSION}")


class TestAbout(unittest.TestCase):
    def test_about_is_in_the_help_menu(self):
        ui = MagicMock()
        DesktopCommandBinder().bind_menus(ui)
        commands = {call.kwargs["label"]: call.kwargs["command"] for call in ui.helpmenu.add_command.call_args_list}
        self.assertIs(commands["About Transcribe"], ui.show_about)

    def test_about_has_the_version_the_thanks_and_a_link_to_lappu_ai(self):
        try:
            root = ctk.CTk()
        except tk.TclError as error:
            self.skipTest(f"No display: {error}")
        self.addCleanup(root.destroy)
        root.withdraw()
        root.open_link = MagicMock()
        manager = DesktopDisplayManager()
        manager.bind_ui(root)

        manager.show_about_popup("Version 1.2.3 (abc1234)")

        labels = {widget.cget("text"): widget for widget in manager.popup_window.winfo_children()
                  if isinstance(widget, ctk.CTkLabel)}
        text = "\n".join(labels)
        self.assertIn("Version 1.2.3 (abc1234)", text)
        self.assertIn("Thank you to Lappu AI", text)
        end = time.monotonic() + 5      # The window is shown a moment later, and gets no clicks before that.
        while not labels["Lappuai.com"].winfo_viewable() and time.monotonic() < end:
            root.update()
        labels["Lappuai.com"]._label.event_generate("<Button-1>")
        root.open_link.assert_called_once_with(LAPPU_AI_URL)
        manager.close_popup()
        self.assertIsNone(manager.popup_window)


if __name__ == "__main__":
    unittest.main()
