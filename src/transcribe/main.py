"""The program: reads the command line, and starts the window or a single task."""

import atexit

from transcribe.common import app_logging as al

from transcribe.ui.appui import AppUI
from transcribe.cli.arguments import create_args, update_args_config
from transcribe.cli.batch import handle_batch_tasks
from transcribe.config.settings import load_config, move_settings
from transcribe.state import create_app_runtime
from transcribe.ui import DesktopController
from transcribe.ui.runtime import initialize_desktop_runtime, initiate_app_threads, shutdown, start_audio_capture


def main():
    """Primary method to run transcribe
    """
    args = create_args()

    move_settings()
    settings = load_config()
    config = settings.data
    print(f"[INFO] Your settings are in {settings.config_override_file}")
    runtime = create_app_runtime()

    update_args_config(args, config)
    if handle_batch_tasks(args, config):
        return

    initialize_desktop_runtime(runtime, config)

    # Convert raw audio files to real wav file format when program exits
    atexit.register(shutdown, runtime)

    start_audio_capture(runtime)

    # Initiate logging
    log_listener = al.initiate_log(config=config)

    controller = DesktopController(config=config, runtime=runtime)
    aui = AppUI(config=config, runtime=runtime, controller=controller)
    initiate_app_threads(runtime=runtime, config=config)

    print("READY")

    # Set the response lang in STT Model.
    runtime.transcriber.set_language(config['OpenAI']['audio_lang'])
    aui.update_initial_transcripts()
    aui.start()
    log_listener.stop()


if __name__ == "__main__":
    main()
