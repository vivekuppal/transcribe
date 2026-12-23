import sys
import collections
import os
import queue
import threading
import time
import wave
from datetime import datetime
from abc import abstractmethod
from types import SimpleNamespace

import numpy as np
import pyaudiowpatch as pyaudio
import transcribe.audio.speech_recognition as sr
from transcribe.audio import audio_format
from transcribe.common import app_logging as al
from transcribe.config import configuration  # noqa: E402 pylint: disable=C0413

sys.path.append('../..')

ENERGY_THRESHOLD = 1000
DYNAMIC_ENERGY_THRESHOLD = False

logger = al.get_module_logger(al.AUDIO_RECORDER_LOGGER)

# Mapping of driver types
# https://people.csail.mit.edu/hubert/pyaudio/docs/#id6
DRIVER_TYPE = {
    -1: 'Not actually an audio device',
    0: 'Still in development',
    1: 'DirectSound (Windows only)',
    2: 'Multimedia Extension (Windows only)',
    3: 'Steinberg Audio Stream Input/Output',
    4: 'SoundManager (OSX only)',
    5: 'CoreAudio (OSX only)',
    7: 'Open Sound System (Linux only)',
    8: 'Advanced Linux Sound Architecture (Linux only)',
    9: 'Open Audio Library',
    10: 'BeOS Sound System',
    11: 'Windows Driver Model (Windows only)',
    12: 'JACK Audio Connection Kit',
    13: 'Windows Vista Audio stack architecture'
}


def print_detailed_audio_info(print_func=print):
    """
    Print information about Host APIs and devices using the provided print function.

    :param print_func: Print function or wrapper
    :type print_func: function
    :rtype: None
    """
    print_func("\n|", "~ Audio Drivers on this machine ~".center(20), "|\n")
    header = f" ^ #{'INDEX'.center(7)}#{'DRIVER TYPE'.center(13)}#{'DEVICE COUNT'.center(15)}#{'NAME'.center(5)}"
    print_func(header)
    print_func("-"*len(header))
    py_audio = pyaudio.PyAudio()

    for host_api in py_audio.get_host_api_info_generator():
        print_func(
            (
                f" » "
                f"{('['+str(host_api['index'])+']').center(8)}|"
                f"{str(host_api['type']).center(13)}|"
                f"{str(host_api['deviceCount']).center(15)}|"
                f"  {host_api['name']}"
            )
        )

    print_func("\n\n\n|", "~ Audio Devices on this machine ~".center(20), "|\n")
    header = f" ^ #{'INDEX'.center(7)}# HOST API INDEX #{'LOOPBACK'.center(10)}#{'NAME'.center(5)}"
    print_func(header)
    print_func("-"*len(header))

    for device in py_audio.get_device_info_generator():
        print_func(
            (
                f" » "
                f"{('['+str(device['index'])+']').center(8)}"
                f"{str(device['hostApi']).center(16)}"
                f"  {str(device['isLoopbackDevice']).center(10)}"
                f"  {device['name']}"
            )
        )

    # Below statements are useful to view all available fields in the
    # driver and device list
    # Do not remove these statements from here
    # print('Windows Audio Drivers')
    # for host_api_info_gen in py_audio.get_host_api_info_generator():
    #    print(host_api_info_gen)

    # print('Windows Audio Devices')
    # for device_info_gen in py_audio.get_device_info_generator():
    #    print(device_info_gen)


class MicrophoneRecognizer(sr.Recognizer):
    """Finds speech by its level above the background noise. It follows the noise all the time, so it
    does not matter whether somebody speaks at the start.

    A lower level is always taken as the new noise. A higher level is noise only if it is steady, because
    speech gets louder and quieter all the time, even without pauses."""
    VOICE_HZ = (200, 4000)      # Rumble and hum are below that.
    LEVEL_ABOVE_NOISE = 1.8
    MIN_THRESHOLD = 50
    NOISE_SECONDS = 5
    QUIET_AND_LOUD = (20, 80)   # percentiles of the levels in this time
    # The loud blocks of steady noise are up to 1.3 times the quiet ones, and the ones of speech at least 1.44 times.
    MAX_STEADY_RATIO = 1.4

    def __init__(self):
        super().__init__()
        self._levels = collections.deque()
        self._noise = ENERGY_THRESHOLD / self.LEVEL_ABOVE_NOISE

    def measure_energy(self, buffer, source):
        """Returns the level of the voice in a block, and updates the threshold."""
        samples = np.frombuffer(buffer, dtype=np.int16)
        if samples.size == 0:
            return 0
        window = np.hanning(samples.size)
        frequencies = np.fft.rfftfreq(samples.size, 1 / source.SAMPLE_RATE)
        is_voice = (frequencies >= self.VOICE_HZ[0]) & (frequencies < self.VOICE_HZ[1])
        power = np.abs(np.fft.rfft(samples * window)[is_voice]) ** 2
        level = float(np.sqrt(2 * power.sum() / samples.size / max(np.square(window).sum(), 1)))

        self._levels.append(level)
        while len(self._levels) > self.NOISE_SECONDS * source.SAMPLE_RATE / samples.size:
            self._levels.popleft()
        quiet, loud = np.percentile(self._levels, self.QUIET_AND_LOUD)
        is_steady = (len(self._levels) * samples.size >= 0.9 * source.SAMPLE_RATE
                     and loud < quiet * self.MAX_STEADY_RATIO)
        if quiet < self._noise or is_steady:
            self._noise = float(quiet)
        self.energy_threshold = max(self._noise * self.LEVEL_ABOVE_NOISE, self.MIN_THRESHOLD)
        return level

    def adjust_for_ambient_noise(self, source, duration=1):
        """Measure the noise before the first speech."""
        for _ in range(int(duration * source.SAMPLE_RATE / source.CHUNK)):
            self.measure_energy(source.stream.read(source.CHUNK), source)


class BaseRecorder:
    """Base class for Speaker, Microphone classes
    """
    available = True
    recognizer_class = sr.Recognizer

    def __init__(self, source, source_name, audio_file_name: str = None):
        logger.info(BaseRecorder.__name__)
        self.recorder = self.recognizer_class()
        self.recorder.energy_threshold = ENERGY_THRESHOLD
        self.recorder.dynamic_energy_threshold = DYNAMIC_ENERGY_THRESHOLD
        # Determines if this device is being used for transcription
        self.enabled: bool = True

        if source is None:
            raise ValueError("audio source can't be None")

        self.source = source
        self.source_name: str = source_name
        self.config = configuration.Config().data
        self.stop_record_func = None
        self.audio_file_name = audio_file_name
        self._remove_existing_audio_files()

    def _remove_existing_audio_files(self):
        """Remove existing audio files if they exist"""
        if self.audio_file_name and os.path.exists(self.audio_file_name):
            os.remove(self.audio_file_name)
        if self.audio_file_name and os.path.exists(self.audio_file_name + '.bak'):
            os.remove(self.audio_file_name + '.bak')

    @abstractmethod
    def get_name(self):
        """Get the name of this device
        """

    @property
    def is_speaking(self) -> bool:
        """Whether there is speech now. All audio of speech that ended is in the queue."""
        return self.enabled and self.recorder.is_speaking

    def enable(self):
        """Enable transcription from this device
        """
        self.enabled = True

    def disable(self):
        """Disable transcription from this device
        """
        self.enabled = False

    def adjust_for_noise(self, device_name):
        """Adjust based on noise from surroundings.
        """
        logger.info(BaseRecorder.adjust_for_noise.__name__)
        print(f"[INFO] Adjusting for ambient noise from {device_name}.")
        with self.source:
            if self.source.stream is None:      # the reason is already printed
                raise OSError(f"{device_name} could not be opened")
            self.recorder.adjust_for_ambient_noise(self.source)
        print(f"[INFO] Completed ambient noise adjustment for {device_name}.")

    def record_audio(self, audio_queue: queue.Queue):
        """Start recording audion from the stream and add data to queue
        """
        if self.config["General"].get("stt", "").lower() == "openai-realtime":
            return self._record_audio_continuously(audio_queue)

        channels = self.source.channels

        def record_callback(_, audio: sr.AudioData) -> None:
            if self.enabled:
                captured = audio.get_raw_data()
                # Convert once here, so everything downstream works on 16 kHz mono.
                data = audio_format.to_16k_mono(captured, audio.sample_rate, channels)
                self._enqueue_audio(audio_queue, data, recording=captured)

        stop_func = self.recorder.listen_in_background(source=self.source,
                                                       source_name=self.source_name,
                                                       callback=record_callback,
                                                       phrase_time_limit=self.config['General']['transcript_audio_duration_seconds'])
        return stop_func

    def wait_until_open(self, timeout: float = 2):
        """Wait until the device is open, after record_audio. Gives up if that takes too long."""
        deadline = time.monotonic() + timeout
        while self.source.stream is None and time.monotonic() < deadline:
            time.sleep(0.01)

    def _record_audio_continuously(self, audio_queue: queue.Queue):
        """Capture raw PCM blocks continuously for persistent streaming providers."""
        stop_event = threading.Event()
        chunk_duration_ms = int(
            self.config.get("OpenAIRealtime", {}).get("capture_chunk_duration_ms", 100)
        )
        chunk_frames = max(1, int(self.source.SAMPLE_RATE * chunk_duration_ms / 1000))

        def capture_loop():
            try:
                with self.source as active_source:
                    while not stop_event.is_set():
                        data = active_source.stream.read(chunk_frames)
                        if not data:
                            break
                        if self.enabled:
                            self._enqueue_audio(audio_queue, data)
            except Exception as exception:
                if not stop_event.is_set():
                    logger.error("Continuous capture failed for %s: %s", self.source_name, exception)

        capture_thread = threading.Thread(
            target=capture_loop,
            name=f"{self.source_name} Streaming Thread",
            daemon=True,
        )
        capture_thread.start()

        def stop_capture(wait_for_stop=True):
            stop_event.set()
            if wait_for_stop and capture_thread.is_alive():
                capture_thread.join(timeout=2)

        return stop_capture

    def _enqueue_audio(self, audio_queue: queue.Queue, data: bytes, recording: bytes = None):
        """Queue audio for transcription and append it to the recording file.

        recording: audio in the device format, when it differs from the queued data.
        """
        audio_item = (self.source_name, data, datetime.utcnow())
        try:
            audio_queue.put_nowait(audio_item)
        except queue.Full:
            try:
                audio_queue.get_nowait()
                audio_queue.put_nowait(audio_item)
            except (queue.Empty, queue.Full):
                logger.warning("Audio ingress buffer remained full for %s; newest block was dropped", self.source_name)
        if self.audio_file_name:
            with open(file=self.audio_file_name+'.bak', mode='ab') as file_handle:
                file_handle.write(data if recording is None else recording)

    def write_wav_data_to_file(self) -> str:
        """Write the raw input data into a wave file
        """
        if self.audio_file_name is None:
            return

        if not os.path.exists(self.audio_file_name+'.bak'):
            return

        frame_rate = self.source.SAMPLE_RATE
        sample_width = self.source.SAMPLE_WIDTH
        channels = self.source.channels

        with open(file=self.audio_file_name+'.bak', mode='rb') as input_file_handle:
            data = input_file_handle.read()

        with wave.open(self.audio_file_name, 'wb') as wf:
            # print(f'{datetime.datetime.now()} - Writing speaker data into file: {file_path}')
            wf.setnchannels(channels)    # pylint: disable=E1101
            wf.setsampwidth(sample_width)    # pylint: disable=E1101
            wf.setframerate(frame_rate)    # pylint: disable=E1101
            wf.writeframes(data)    # pylint: disable=E1101
            # print(f'datasize: {len(data)}')
        # print(f'filesize: {os.path.getsize(self.audio_file_name)}')


class MicRecorder(BaseRecorder):
    """Encapsultes the Microphone device audio input
    """
    recognizer_class = MicrophoneRecognizer

    def __init__(self, source_name='You', audio_file_name: str = None, device_index: int = None):
        """device_index: Use this device instead of the default one"""
        self.device_index = device_index
        self.device_info = None
        if device_index is None:
            with pyaudio.PyAudio() as py_audio:
                device_name = py_audio.get_default_input_device_info()["name"]
            source, name = sr.Microphone(sample_rate=16000), f"Default Mic, {device_name}"
        else:
            with pyaudio.PyAudio() as py_audio:
                self.device_info = py_audio.get_device_info_by_index(device_index)
            source, name = sr.Microphone(device_index=device_index,
                                         sample_rate=int(self.device_info["defaultSampleRate"])), "chosen Mic"
            print(f'[INFO] Listening to sound from Microphone: {self.get_name()} ')
        super().__init__(source=source, source_name=source_name, audio_file_name=audio_file_name)
        self.adjust_for_noise(name)

#    def __init__(self):
#        logger.info(MicRecorder.__name__)
#        with pyaudio.PyAudio() as py_audio:
#             WASAPI is windows specific
#            wasapi_info = py_audio.get_host_api_info_by_type(pyaudio.paWASAPI)
#            self.device_index = wasapi_info["defaultInputDevice"]
#            default_mic = py_audio.get_device_info_by_index(self.device_index)

#        self.device_info = default_mic
#        print(f'default_mic: {default_mic}')

#        source = sr.Microphone(device_index=default_mic["index"],
#                               sample_rate=int(default_mic["defaultSampleRate"]),
#                               channels=1
#                               )
#        self.source = source
#        super().__init__(source=source, source_name="You")
#        print(f'[INFO] Listening to sound from Microphone: {self.get_name()} ')
        # This line is commented because in case of non default microphone it can occasionally take
        # several minutes to execute, thus delaying the start of the application.
#        self.adjust_for_noise("Default Mic", "Please make some noise from the Default Mic...")

    def get_name(self):
        return f'#{self.device_index} - {self.device_info["name"]}'


class SpeakerRecorder(BaseRecorder):
    """Encapsultes the Speaer device audio input
    """
    def __init__(self, source_name='Speaker', audio_file_name: str = None, device_index: int = None):
        """device_index: Use this device instead of the default one"""
        logger.info(SpeakerRecorder.__name__)
        with pyaudio.PyAudio() as p:
            if device_index is None:
                device_index = p.get_host_api_info_by_type(pyaudio.paWASAPI)["defaultOutputDevice"]
            self.device_index = device_index
            speakers = p.get_device_info_by_index(device_index)

            if not speakers["isLoopbackDevice"]:
                for loopback in p.get_loopback_device_info_generator():
                    if speakers["name"] in loopback["name"]:
                        speakers = loopback
                        break
                else:
                    raise OSError(f'No loopback device found for {speakers["name"]}')

        self.device_info = speakers

        source = sr.Microphone(speaker=True,
                               device_index=speakers["index"],
                               sample_rate=int(speakers["defaultSampleRate"]),
                               chunk_size=pyaudio.get_sample_size(pyaudio.paInt16),
                               channels=speakers["maxInputChannels"])
        super().__init__(source=source, source_name=source_name, audio_file_name=audio_file_name)
        print(f'[INFO] Listening to sound from Speaker: {self.get_name()} ')
        # On some devices, speaker adjustment is very slow unless some noise is
        # made from the speakers, though capturing of speaker output is very
        # good in almost all instances I have seen thus far.
        # self.adjust_for_noise("Default Speaker",
        #                       "Please play sound from Default Speaker...")

    def get_name(self):
        return f'#{self.device_index} - {self.device_info["name"]}'


class MissingRecorder(BaseRecorder):
    """Takes the place of a microphone or speaker that cannot be used. It never has audio."""
    available = False

    def __init__(self, source_name: str):   # pylint: disable=super-init-not-called
        self.source_name = source_name
        self.source = SimpleNamespace(SAMPLE_RATE=16000, SAMPLE_WIDTH=2, channels=1, stream=None)
        self.enabled = False
        self.stop_record_func = None
        self.audio_file_name = None

    def get_name(self):
        return f'No device for {self.source_name}'

    def record_audio(self, audio_queue: queue.Queue):
        return lambda wait_for_stop=True: None

    def wait_until_open(self, timeout: float = 2):
        """There is nothing to wait for."""


def open_recorder(recorder_class, device: str, source_name: str, audio_file_name: str,
                  device_index: int = None) -> BaseRecorder:
    """Open a microphone or speaker. If the chosen device cannot be used, the default one is opened.
    If that is not possible either, the program continues without it.
    Args:
      device: What to call the device in messages
      device_index: Device to use instead of the default one
    """
    for index in ([] if device_index is None else [device_index]) + [None]:
        try:
            return recorder_class(source_name=source_name, audio_file_name=audio_file_name, device_index=index)
        except PermissionError:     # about the file of the recording, not the device
            raise
        except (OSError, AssertionError) as exception:      # from PyAudio, and from the checks in Microphone
            name = f'default {device}' if index is None else f'{device} with index {index}'
            print(f'[WARNING] Cannot use the {name}: {type(exception).__name__}: {exception}')
    print(f'[WARNING] Continuing without a {device}. Connect one and start again to use it.')
    return MissingRecorder(source_name)


if __name__ == "__main__":
    print_detailed_audio_info()
    # Below statements are useful to view all available fields in the
    # default Input Device.
    # Do not delete these lines
    with pyaudio.PyAudio() as p:
        wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
        print(wasapi_info)

    with pyaudio.PyAudio() as p:
        wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
        default_mic = p.get_device_info_by_index(wasapi_info["defaultInputDevice"])
        print(default_mic)
