"""The server program of whisper.cpp. It keeps the model in memory."""

import ctypes
import os
import secrets
import socket
import subprocess
import threading
import time
from ctypes import wintypes

import requests


class WhisperServer:
    """Runs the program on this computer, and starts it again if it ended."""
    START_SECONDS = 120
    # For live audio. The first request can take much longer than others, because the driver of the GPU prepares
    # the program. There is no limit for files, because they can be long.
    LIVE_SECONDS = 120
    # More than the usual 4 are faster without a GPU, up to about two thirds of what the processor can run at once.
    THREADS = max(4, (os.cpu_count() or 0) * 2 // 3)
    DLL_NOT_FOUND = 0xC0000135      # exit code of a program on Windows

    def __init__(self, program: str, model_filename: str, log_file: str):
        self.program = program
        self.model_filename = model_filename
        self.log_file = log_file
        self._lock = threading.Lock()
        self._process = None
        self._job = None
        self._url = None
        self._session = requests.Session()
        self._session.trust_env = False     # a proxy cannot reach this computer

    def start(self):
        """Start the program if it does not run. Raises an OSError if it does not work."""
        with self._lock:
            if self._process is not None and self._process.poll() is None:
                return
            with socket.socket() as free:
                free.bind(("127.0.0.1", 0))
                port = free.getsockname()[1]
            # Web pages can send requests to this computer too, but they do not know this path.
            path = "/" + secrets.token_urlsafe(16)
            self._url = f"http://127.0.0.1:{port}{path}"
            with open(self.log_file, mode="a", encoding="utf-8") as log:
                self._process = subprocess.Popen(  # pylint: disable=consider-using-with
                    [self.program, "-m", self.model_filename, "--host", "127.0.0.1", "--port", str(port),
                     "--request-path", path, "-t", str(self.THREADS)],
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW)
            self._job = end_with_this_program(self._process)
            self._wait_until_ready()

    def _wait_until_ready(self):
        end = time.monotonic() + self.START_SECONDS
        while time.monotonic() < end:
            exit_code = self._process.poll()
            if exit_code == self.DLL_NOT_FOUND:
                raise OSError("A DLL is missing. Install the Microsoft Visual C++ Redistributable from "
                              "https://aka.ms/vs/17/release/vc_redist.x64.exe")
            if exit_code is not None:
                raise OSError(f"It ended with exit code {exit_code}. See {self.log_file}")
            try:
                if self._session.get(f"{self._url}/health", timeout=5).ok:
                    return
            except requests.RequestException:
                pass
            time.sleep(0.05)
        self.stop()
        raise OSError(f"It was not ready after {self.START_SECONDS} seconds. See {self.log_file}")

    def stop(self):
        """End the program."""
        self._process.kill()
        self._process.wait()

    def transcribe(self, audio: bytes, language: str, timeout: float | None = None) -> dict:
        """Transcribe the contents of an audio file. Returns the parts of the text with their times.
        Raises an OSError if this fails. The errors of requests are such errors too."""
        self.start()
        reply = self._session.post(f"{self._url}/inference", files={"file": ("audio.wav", audio)}, data={
            "language": language,
            "response_format": "verbose_json",
            "token_timestamps": "false",            # otherwise it splits sentences after 60 characters
            "no_language_probabilities": "true",    # they take as long as the text
        }, timeout=timeout)
        reply.raise_for_status()
        return {"transcription": [
            {"text": segment["text"], "offsets": {"from": round(segment["start"] * 1000),
                                                  "to": round(segment["end"] * 1000)}}
            for segment in reply.json()["segments"]]}


class _BasicLimits(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]


class _ExtendedLimits(ctypes.Structure):
    _fields_ = [("BasicLimitInformation", _BasicLimits), ("IoInfo", ctypes.c_uint64 * 6),
                ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]


def end_with_this_program(process: subprocess.Popen):
    """Windows ends the process when this program ends, even if this program crashes.
    Returns a handle that has to stay open until then."""
    kill_on_close, extended_limits = 0x2000, 9      # JOB_OBJECT_LIMIT_..., JobObjectExtendedLimitInformation
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
    kernel.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD]
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    limits = _ExtendedLimits()
    limits.BasicLimitInformation.LimitFlags = kill_on_close
    job = kernel.CreateJobObjectW(None, None)
    if not (job and kernel.SetInformationJobObject(job, extended_limits, ctypes.byref(limits), ctypes.sizeof(limits))
            and kernel.AssignProcessToJobObject(job, int(process._handle))):    # pylint: disable=protected-access
        error = ctypes.WinError(ctypes.get_last_error())
        process.kill()      # it would stay in memory
        raise error
    return job
