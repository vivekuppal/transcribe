"""Starts the packaged program, transcribe.exe. See build.py."""
import ctypes
import sys
import traceback


def wait_if_the_window_closes():
    """After a double-click, the window closes with the program, so nobody could read an error."""
    kernel32 = ctypes.WinDLL("kernel32")
    if kernel32.GetConsoleProcessList((ctypes.c_uint * 2)(), 2) == 1:   # no command prompt uses this window
        input("\nPress Enter to close this window.")


def run():
    """Run the program, and keep the window open after an error."""
    try:
        from app.transcribe.main import main    # pylint: disable=import-outside-toplevel
        main()
    except SystemExit as exception:
        if exception.code:
            wait_if_the_window_closes()
        raise
    except Exception:   # pylint: disable=broad-except
        traceback.print_exc()
        wait_if_the_window_closes()
        sys.exit(1)


if __name__ == "__main__":
    run()
