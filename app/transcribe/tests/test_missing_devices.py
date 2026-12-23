"""Tests for running without a microphone or speaker."""

import contextlib
import io
import queue
import time
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from app.transcribe.core.state import AppRuntime
from app.transcribe.desktop import runtime as desktop_runtime
from app.transcribe.desktop.controller import DesktopController
from app.transcribe.desktop.presenter import DesktopPresenter
from sdk import audio_recorder as ar

SPEAKERS = {"index": 3, "name": "Speakers", "isLoopbackDevice": False}
LOOPBACK = {"index": 7, "name": "Speakers [Loopback]", "isLoopbackDevice": True, "defaultSampleRate": 48000.0,
            "maxInputChannels": 2}


class FakeSource:
    """A device that can be opened, or not."""
    works = True

    def __init__(self, **properties):
        self.properties = properties
        self.stream = None

    def __enter__(self):
        self.stream = "open" if self.works else None
        return self

    def __exit__(self, *_):
        self.stream = None


class TestOpenRecorder(unittest.TestCase):
    def setUp(self):
        self.audio = MagicMock()
        self.audio.__enter__.return_value = self.audio
        self.audio.get_host_api_info_by_type.return_value = {"defaultOutputDevice": 3}
        self.audio.get_default_input_device_info.return_value = {"name": "Webcam"}
        self.audio.get_device_info_by_index.side_effect = self.device
        self.audio.get_loopback_device_info_generator.return_value = [LOOPBACK]
        self.devices = {3: SPEAKERS, 5: {"index": 5, "name": "Headset", "defaultSampleRate": 44100.0}}
        config = SimpleNamespace(Config=lambda: SimpleNamespace(data={}))
        recognizer = MagicMock()
        for patcher in (patch.object(ar.pyaudio, "PyAudio", return_value=self.audio),
                        patch.object(ar.sr, "Microphone", FakeSource),
                        patch.object(ar.BaseRecorder, "recognizer_class", return_value=recognizer),
                        patch.object(ar.MicRecorder, "recognizer_class", return_value=recognizer),
                        patch.object(ar, "configuration", config), patch.object(FakeSource, "works", True)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def device(self, index):
        if index not in self.devices:
            raise OSError("Invalid device")
        return self.devices[index]

    def open(self, recorder_class, device_index=None):
        """Returns the recorder and what was printed."""
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            recorder = ar.open_recorder(recorder_class, "device", source_name="Name", audio_file_name=None,
                                        device_index=device_index)
        return recorder, output.getvalue()

    def test_default_devices(self):
        microphone, output = self.open(ar.MicRecorder)
        self.assertEqual((microphone.available, microphone.source.properties), (True, {"sample_rate": 16000}))
        self.assertIn("Default Mic, Webcam", output)
        self.assertNotIn("WARNING", output)

        speaker, output = self.open(ar.SpeakerRecorder)
        self.assertEqual(speaker.source.properties["device_index"], 7)
        self.assertNotIn("WARNING", output)

    def test_chosen_microphone_is_used_without_opening_the_default_one(self):
        microphone, output = self.open(ar.MicRecorder, device_index=5)
        self.assertEqual(microphone.source.properties, {"device_index": 5, "sample_rate": 44100})
        self.assertNotIn("Default Mic", output)

    def test_default_microphone_replaces_a_chosen_one_that_is_gone(self):
        microphone, output = self.open(ar.MicRecorder, device_index=9)
        self.assertEqual(microphone.source.properties, {"sample_rate": 16000})
        self.assertIn("Cannot use the device with index 9: OSError: Invalid device", output)

    def test_no_microphone(self):
        with patch.object(FakeSource, "works", False):
            microphone, output = self.open(ar.MicRecorder)
        self.assertFalse(microphone.available)
        self.assertEqual(microphone.source_name, "Name")
        self.assertIn("Continuing without a device", output)

    def test_no_speaker(self):
        self.audio.get_loopback_device_info_generator.return_value = []
        self.assertFalse(self.open(ar.SpeakerRecorder)[0].available)
        self.devices.clear()
        self.assertFalse(self.open(ar.SpeakerRecorder)[0].available)


    def test_other_problems_are_not_reported_as_a_missing_device(self):
        for error in (PermissionError("mic.wav is in use"), KeyError("General")):
            with self.subTest(error=error), self.assertRaises(type(error)), \
                    patch.object(ar.BaseRecorder, "_remove_existing_audio_files", side_effect=error):
                self.open(ar.MicRecorder)


class TestMissingRecorder(unittest.TestCase):
    def setUp(self):
        self.runtime = SimpleNamespace(user_audio_recorder=ar.MissingRecorder("You"),
                                       speaker_audio_recorder=ar.MissingRecorder("Speaker"),
                                       audio_queue=queue.Queue(), transcriber=MagicMock())

    def test_program_starts_and_stops_without_devices(self):
        started_at = time.monotonic()
        desktop_runtime.start_audio_capture(self.runtime)
        self.assertLess(time.monotonic() - started_at, 0.5)
        self.assertFalse(self.runtime.user_audio_recorder.is_speaking)

        with patch.object(desktop_runtime, "AppDB") as database:
            desktop_runtime.shutdown(self.runtime)
        database.return_value.shutdown_app.assert_called_once()

    def test_menu_shows_missing_devices_and_no_session_is_opened_for_them(self):
        menu = MagicMock()
        presenter = DesktopPresenter()
        presenter.bind_ui(SimpleNamespace(editmenu=menu))
        controller = SimpleNamespace(global_vars=self.runtime, presenter=presenter,
                                     config={"General": {"disable_mic": True, "disable_speaker": False}})
        DesktopController.set_audio_device_menus(controller)

        self.assertEqual([call.kwargs for call in menu.entryconfigure.call_args_list],
                         [{"label": "No Speaker", "state": "disabled"}, {"label": "No Microphone", "state": "disabled"}])
        self.assertEqual([call.args for call in self.runtime.transcriber.set_source_enabled.call_args_list],
                         [("Speaker", False), ("You", False)])


class TestChosenDevices(unittest.TestCase):
    def test_only_enabled_devices_are_chosen(self):
        config = {"General": {"disable_mic": False, "mic_device_index": 5,
                              "disable_speaker": True, "speaker_device_index": 6}}
        with patch.object(ar, "open_recorder") as open_recorder:
            AppRuntime.initiate_audio_devices(SimpleNamespace(), config)
            config["General"]["mic_device_index"] = -1
            AppRuntime.initiate_audio_devices(SimpleNamespace(), config)
        self.assertEqual([call.kwargs["device_index"] for call in open_recorder.call_args_list], [5, None, None, None])


if __name__ == "__main__":
    unittest.main()
