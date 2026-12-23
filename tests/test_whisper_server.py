"""Tests for the server program of whisper.cpp."""

import contextlib
import http.server
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from transcribe.stt import whisper_cpp, whisper_server

ROOT = Path(__file__).resolve().parents[1]
REPLY = {"segments": [{"text": " Hello.", "start": 0.0, "end": 0.9}, {"text": " [BLANK_AUDIO]", "start": 0.9, "end": 2}]}


class FakeProgram:
    """Is started like whisper-server.exe, and answers like it."""
    delay = 0       # seconds

    def __init__(self, status=200, reply=None, exit_code=None):
        self.status, self.reply, self.exit_code = status, reply or REPLY, exit_code
        self.commands, self.requests, self.servers = [], [], []

    def __call__(self, command, **_):
        self.commands.append(command)
        program, path = self, command[command.index("--request-path") + 1]

        class Handler(http.server.BaseHTTPRequestHandler):
            def answer(self, status, reply):
                contents = json.dumps(reply).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(contents)))
                self.end_headers()
                self.wfile.write(contents)

            def do_GET(self):       # pylint: disable=invalid-name
                self.answer(200 if self.path == f"{path}/health" else 404, {})

            def do_POST(self):      # pylint: disable=invalid-name
                program.requests.append((self.path, self.rfile.read(int(self.headers["Content-Length"]))))
                time.sleep(program.delay)
                with contextlib.suppress(ConnectionError):      # the engine does not wait any more
                    self.answer(program.status, program.reply)

            def log_message(self, *_):  # pylint: disable=arguments-differ
                pass

        if self.exit_code is None:
            server = http.server.ThreadingHTTPServer(("127.0.0.1", int(command[command.index("--port") + 1])), Handler)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            self.servers.append(server)
        process = MagicMock()
        process.poll.return_value = self.exit_code
        self.process = process
        return process

    def close(self):
        for server in self.servers:
            server.shutdown()
            server.server_close()


class TestWhisperServer(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        os.makedirs(os.path.join(folder.name, "logs"))
        self.repository = os.path.join(folder.name, "repository")
        self.program = os.path.join(self.repository, "bin", "Release", "whisper-server.exe")
        Path(self.program).parent.mkdir(parents=True)
        Path(self.program).touch()
        Path(folder.name, "ggml-base.bin").touch()
        for patcher in (patch.object(whisper_cpp.utilities, "get_data_path", return_value=folder.name),
                        patch.object(whisper_cpp, "MODELS_DIR", folder.name + os.sep),
                        patch.object(whisper_cpp, "REPOSITORY", self.repository),
                        patch.object(whisper_server, "end_with_this_program"),
                        patch.dict(os.environ, {"HTTP_PROXY": "http://127.0.0.1:9"})):
            patcher.start()
            self.addCleanup(patcher.stop)

    def start(self, **answers):
        """Create the engine with a server program that answers like this. Returns what was printed."""
        self.fake = FakeProgram(**answers)
        self.addCleanup(self.fake.close)
        patcher = patch.object(whisper_server.subprocess, "Popen", side_effect=self.fake)
        patcher.start()
        self.addCleanup(patcher.stop)
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.model = whisper_cpp.WhisperCPPSTTModel(
                {"audio_lang": "French", "local_transcripton_model_file": "ggml-base"})
        return output.getvalue()

    def transcribe(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            response = self.model.transcribe_pcm(bytes(32000))
        return response, output.getvalue()

    def test_model_is_loaded_once(self):
        self.assertIn("with its server", self.start())
        for _ in range(3):
            response, output = self.transcribe()
        result = self.model.normalize_response(response, audio_start_seconds=8.0)
        self.assertEqual([(s.text, s.start_seconds, s.end_seconds) for s in result.segments], [("Hello.", 8.0, 8.9)])
        self.assertEqual((output, len(self.fake.commands), len(self.fake.requests)), ("", 1, 3))

    def test_request(self):
        self.start()
        self.transcribe()
        path, contents = self.fake.requests[0]
        self.assertRegex(path, "^/[^/]{20,}/inference$")
        for name, value in (("language", "fr"), ("token_timestamps", "false"), ("no_language_probabilities", "true")):
            self.assertIn(f'name="{name}"\r\n\r\n{value}\r\n'.encode(), contents)
        self.assertIn(b"RIFF", contents)
        self.assertIn("127.0.0.1", self.fake.commands[0])

    def test_file(self):
        self.start()
        self.assertEqual(self.model.get_sentences(str(ROOT / "tests" / "english.wav")), [" Hello."])

    def test_only_live_audio_has_a_time_limit(self):
        self.start()
        self.fake.delay = 0.6
        with patch.object(whisper_server.WhisperServer, "LIVE_SECONDS", 0.2):
            response, output = self.transcribe()
            self.assertEqual((response, output.count("[ERROR]")), (None, 1))
            self.assertEqual(self.model.get_sentences(str(ROOT / "tests" / "english.wav")), [" Hello."])

    def test_server_starts_again_if_it_ended(self):
        self.start()
        self.fake.process.poll.return_value = 1
        self.assertEqual(self.transcribe()[0]["transcription"][0]["text"], " Hello.")
        self.assertEqual(len(self.fake.commands), 2)

    def test_problems_are_reported_once(self):
        for answers, message in (({"status": 500}, "500"), ({"reply": {"error": "x"}}, "segments"),
                                 ({"exit_code": 3}, "exit code 3")):
            with self.subTest(message):
                output = self.start(**answers)
                response, later = self.transcribe()
                self.assertIsNone(response)
                self.assertIn(message, output + later)
                self.assertEqual((output + later).count("[ERROR]"), 1)
                self.assertEqual(self.transcribe(), (None, ""))

    def test_a_server_that_does_not_get_ready_is_ended(self):
        with patch.object(whisper_server.WhisperServer, "START_SECONDS", 0):
            self.assertIn("not ready", self.start())
        self.fake.process.kill.assert_called_once()

    def test_main_exe_is_used_without_the_server(self):
        os.unlink(self.program)
        self.assertNotIn("server", self.start())
        with patch.object(whisper_cpp.subprocess, "call", return_value=1) as call:
            self.transcribe()
        self.assertEqual(call.call_args.args[0][0], os.path.join(self.repository, "bin", "main.exe"))


class TestEndWithThisProgram(unittest.TestCase):
    CODE = """
import os, subprocess, sys
from transcribe.stt.whisper_server import end_with_this_program
process = subprocess.Popen([sys.executable, "-c", "import time; print('ready', flush=True); time.sleep(60)"],
                           stdin=subprocess.DEVNULL)
job = end_with_this_program(process)
print(process.pid, flush=True)
sys.stdin.readline()
os.kill(os.getpid(), 15)        # like the task manager
"""

    def test_process_ends_when_this_program_is_killed(self):
        with subprocess.Popen([sys.executable, "-c", self.CODE], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                              env={**os.environ, "PYTHONPATH": str(ROOT / "src")}) as program:
            lines = {program.stdout.readline().strip(), program.stdout.readline().strip()}
            self.assertIn("ready", lines)
            start = time.monotonic()
            program.stdin.write("\n")
            program.stdin.flush()
            program.stdout.read()       # ends when no process has the output open any more
        self.assertLess(time.monotonic() - start, 30)


if __name__ == "__main__":
    unittest.main()
