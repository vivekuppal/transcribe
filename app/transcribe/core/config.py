"""Where the settings of the application are."""

from pathlib import Path

from tsutils import configuration, utilities

# Next to transcribe.exe in the Windows package. The current folder can be any other one.
APP_DIR = Path(utilities.get_package_folder() or Path(__file__).resolve().parent.parent)


def load_config() -> configuration.Config:
    """The settings of the application. The files are read at the first call."""
    return configuration.Config(default_config_filename=str(APP_DIR / "parameters.yaml"),
                                override_config_filename=str(APP_DIR / "override.yaml"))
