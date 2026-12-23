# Developer Guide #

## Folders

| Folder | Content |
|---|---|
| `src/transcribe` | The program. `main.py` in the folder of the repository starts it. |
| `src/transcribe/audio` | Recording and playing audio |
| `src/transcribe/stt` | Speech to text, with one file for each engine |
| `src/transcribe/conversation` | The transcript, and how it is made from audio |
| `src/transcribe/llm` | Responses |
| `src/transcribe/ui` | The window |
| `src/transcribe/storage` | The database |
| `src/transcribe/config` | Settings. The defaults are in `parameters.yaml`. |
| `src/transcribe/cli` | The command line |
| `src/transcribe/common` | What all parts use |
| `tests` | The tests |
| `build` | Creates the Windows packages |
| `bin` | The program of whisper.cpp |
| `app/transcribe` | Only what older versions need to update: the old start file, and an empty `override.yaml` |

## 🎬 Testing Code changes

Unit Tests

Run all unit tests in the folder of the repository, in the virtual environment
```
run_tests.bat
```

Live transcription provider smoke tests are opt-in because they require local
models, provider binaries, optional dependencies, or API keys:

```
cd transcribe
set TRANSCRIBE_REAL_STT_SMOKE=1
run_tests.bat -p test_provider_smoke_optional.py -v
```

The deterministic live transcription tests use provider fixtures and mocks and
run as part of the normal tests.

## Security Scanning

We use bandit for security scanning

```
bandit -c ./build/bandit.yaml -r .

To find only high level vulnerabilities run this command
bandit -ll -c ./build/bandit.yaml -r .
```

## Creating Windows installs

Run `setup.bat` once. For a new release, change `VERSION` in `src/transcribe/version.py`. The program shows it in Help > About Transcribe. Then run this in the repository folder:

```
build\generate_binary.bat
```

It creates two packages in the `dist` folder:

- `<date>-transcribe-<version>-cpu-only.zip` works on every PC with 64-bit Windows.
- `<date>-transcribe-<version>-gpu+cpu.zip` also has the NVIDIA libraries, so it can use an NVIDIA GPU.

The first build downloads these libraries (1.3 GB) from the packages of NVIDIA to `build\tools`. The computer does not need an NVIDIA GPU. `build\generate_binary.bat --cpu-only` creates only the first package, without this download.

The packages use faster-whisper and do not have PyTorch, so `-stt whisper` and `-stt sensevoice` do not work in them. `override.yaml` is always empty, and `parameters.yaml` is the committed version, so your own settings and API keys are never in a package. `version.txt` has the commit, with a `+` if there were uncommitted changes in the code.

The script installs PyInstaller in `build\tools`, so the environment of the program does not change. To run a package, unzip it and start `transcribe\transcribe.exe`.

## Software Installation

See [Software Installation](../README.md#software-installation) in the README for the latest packages. After a new release, update the version, the date, the Git version, the sizes and the links there.
