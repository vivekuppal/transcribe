"""Where the settings of the application are."""

import os
from pathlib import Path

from transcribe.config import configuration
from transcribe.common import utilities

# The defaults are next to transcribe.exe in the Windows package. The current folder can be any other one.
PARAMETERS_FILE = Path(utilities.get_package_folder() or Path(__file__).resolve().parent) / "parameters.yaml"
# Until version 1.0.0 the settings of the user were in this file, which is part of the repository. It stays there
# and stays empty, because "git pull" fails for everybody who has settings in it if the repository deletes it.
OLD_OVERRIDE_FILE = Path(__file__).resolve().parents[3] / "app" / "transcribe" / "override.yaml"
OVERRIDE_FILE = Path(utilities.get_data_folder(app_name="Transcribe"), "override.yaml")
NEW_FILE_TEXT = b"""# Your settings. They replace the ones in parameters.yaml of the program. For example:
#
# OpenAI:
#   api_key: 'API_KEY'
"""


def _read(path: Path) -> bytes | None:
    """The content of a file, or None if it does not exist."""
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def _write(path: Path, content: bytes):
    """Write the file completely or not at all."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    try:
        temporary.write_bytes(content)
        if temporary.read_bytes() != content:
            raise OSError(f"Could not write {path}")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _has_settings(content: bytes | None) -> bool:
    return content is not None and content.strip() not in (b"", NEW_FILE_TEXT.strip())


def _is_in_use(content: bytes | None) -> bool:
    """Whether the user has changed the new file. An empty one counts too: they removed their settings,
    so older ones must not come back."""
    return content is not None and content.strip() != NEW_FILE_TEXT.strip()


def find_override_file() -> Path:
    """The file that has the settings of the user now. This does not change any file."""
    if utilities.get_package_folder():
        return Path(utilities.get_package_folder()) / "override.yaml"
    try:
        if not _has_settings(_read(OLD_OVERRIDE_FILE)):
            return OVERRIDE_FILE
    except OSError:
        return OVERRIDE_FILE
    try:
        return OVERRIDE_FILE if _is_in_use(_read(OVERRIDE_FILE)) else OLD_OVERRIDE_FILE
    except OSError:
        return OLD_OVERRIDE_FILE


def move_settings():
    """Move the settings of the user out of the repository, and make sure that the new file exists.
    Only a start of the program does this. Tests and imports of the code do not."""
    if utilities.get_package_folder():
        return
    try:
        old, new = _read(OLD_OVERRIDE_FILE), _read(OVERRIDE_FILE)
        if _has_settings(old) and _is_in_use(new) and old != new:
            print(f"[WARNING] The settings in {OLD_OVERRIDE_FILE} are not used. Your settings are in {OVERRIDE_FILE}")
        elif _has_settings(old):
            if old != new:
                _write(OVERRIDE_FILE, old)
            OLD_OVERRIDE_FILE.write_bytes(b"")
            print(f"[INFO] Moved your settings from {OLD_OVERRIDE_FILE} to {OVERRIDE_FILE}")
        elif new is None:
            _write(OVERRIDE_FILE, NEW_FILE_TEXT)
    except OSError as error:
        print(f"[WARNING] Could not move your settings to {OVERRIDE_FILE}: {error}")


def load_config() -> configuration.Config:
    """The settings of the application. The files are read at the first call."""
    config = configuration.Config(default_config_filename=str(PARAMETERS_FILE),
                                  override_config_filename=str(find_override_file()))
    config.config_override_file = str(find_override_file())     # it is a different one after move_settings()
    return config
