"""Tests for the place of the settings of the user."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from transcribe.config import settings as config

REAL_FILE = config.OVERRIDE_FILE
SETTINGS = b"# my key\r\nOpenAI: {api_key: secret}\r\n"


class TestUserSettings(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.old, self.new = Path(folder.name, "repository.yaml"), Path(folder.name, "override.yaml")
        self.old.write_bytes(b"")
        for name, path in (("OLD_OVERRIDE_FILE", self.old), ("OVERRIDE_FILE", self.new)):
            patcher = patch.object(config, name, path)
            patcher.start()
            self.addCleanup(patcher.stop)

    def find_file(self):
        """Start the program. Returns the file that it uses, and what it prints."""
        with contextlib.redirect_stdout(io.StringIO()) as output:
            config.move_settings()
        return config.find_override_file(), output.getvalue()

    def test_loading_the_settings_does_not_change_files(self):
        self.assertEqual(config.find_override_file(), self.new)
        self.old.write_bytes(SETTINGS)
        self.assertEqual(config.find_override_file(), self.old)
        self.assertEqual((self.new.exists(), self.old.read_bytes()), (False, SETTINGS))

    def test_changed_settings_are_saved_in_the_new_file(self):
        self.old.write_bytes(SETTINGS)
        settings = object.__new__(config.configuration.Config)      # not the one of the other tests
        settings.__init__(str(config.PARAMETERS_FILE), str(self.old))
        with patch.object(config.configuration, "Config", return_value=settings):
            self.find_file()
            config.load_config().add_override_value({"OpenAI": {"audio_lang": "French"}})
        saved = config.configuration.yaml.safe_load(self.new.read_bytes())
        self.assertEqual((saved, self.old.read_bytes()),
                         ({"OpenAI": {"api_key": "secret", "audio_lang": "French"}}, b""))

    def test_settings_move_out_of_the_repository_once(self):
        self.old.write_bytes(SETTINGS)
        file, output = self.find_file()
        self.assertEqual((file, self.new.read_bytes(), self.old.read_bytes()), (self.new, SETTINGS, b""))
        self.assertIn(str(self.new), output)
        self.assertNotIn("secret", output)
        self.assertEqual(self.find_file(), (self.new, ""))
        self.assertEqual(self.new.read_bytes(), SETTINGS)

    def test_new_users_get_a_file_without_settings(self):
        self.assertEqual(self.find_file(), (self.new, ""))
        self.assertIsNone(config.configuration.yaml.safe_load(self.new.read_bytes()))
        self.old.write_bytes(SETTINGS)      # it is not in the way of settings that come later
        self.find_file()
        self.assertEqual(self.new.read_bytes(), SETTINGS)

    def test_two_different_files_stay_as_they_are(self):
        self.old.write_bytes(SETTINGS)
        self.new.write_bytes(b"General: {stt: deepgram}")
        file, output = self.find_file()
        self.assertEqual((file, self.new.read_bytes(), self.old.read_bytes()),
                         (self.new, b"General: {stt: deepgram}", SETTINGS))
        self.assertIn("not used", output)

    def test_old_file_is_used_if_the_settings_cannot_be_moved(self):
        self.old.write_bytes(SETTINGS)
        with patch.object(config.os, "replace", side_effect=PermissionError("read-only")):
            file, output = self.find_file()
        self.assertEqual((file, self.old.read_bytes()), (self.old, SETTINGS))
        self.assertIn("Could not move", output)
        self.assertEqual(list(self.new.parent.iterdir()), [self.old])

    def test_old_file_is_used_if_the_new_one_cannot_be_read(self):
        self.old.write_bytes(SETTINGS)
        self.new.mkdir()        # reading it raises an OSError, as for a file without permission
        file, output = self.find_file()
        self.assertEqual((file, self.old.read_bytes()), (self.old, SETTINGS))
        self.assertIn("Could not move", output)

    def test_old_file_is_used_if_the_data_folder_cannot_be_created(self):
        self.old.write_bytes(SETTINGS)
        with patch.object(config, "OVERRIDE_FILE", self.new.parent / "missing" / "override.yaml"), \
                patch.object(config.Path, "mkdir", side_effect=PermissionError("no access")):
            file, output = self.find_file()
        self.assertEqual((file, self.old.read_bytes()), (self.old, SETTINGS))
        self.assertIn("Could not move", output)

    def test_import_does_not_create_the_data_folder(self):
        with patch.object(config.utilities.os, "makedirs") as create:
            path = Path(config.utilities.get_data_folder("Transcribe"), "override.yaml")
        create.assert_not_called()
        self.assertEqual(path, REAL_FILE)

    def test_removed_settings_do_not_come_back(self):
        self.old.write_bytes(SETTINGS)
        self.new.write_bytes(b"General: {stt: deepgram}")
        self.find_file()
        self.new.write_bytes(b"")       # back to the defaults, see docs/AppConfig.md
        file, output = self.find_file()
        self.assertEqual((file, self.new.read_bytes(), self.old.read_bytes()), (self.new, b"", SETTINGS))
        self.assertIn("not used", output)

    def test_package_uses_the_file_next_to_the_program(self):
        with patch.object(config.utilities, "get_package_folder", return_value="C:\\transcribe"), \
                patch.object(config, "_write") as write:
            self.assertEqual(self.find_file(), (Path("C:\\transcribe", "override.yaml"), ""))
        write.assert_not_called()


if __name__ == "__main__":
    unittest.main()
