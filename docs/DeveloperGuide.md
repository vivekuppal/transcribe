# Developer Guide #

## 🎬 Testing Code changes

Unit Tests

Run all unit tests
```
cd transcribe
python -m unittest discover --verbose .\tests
cd transcribe\app\transcribe
run_tests.bat
```

Live transcription provider smoke tests are opt-in because they require local
models, provider binaries, optional dependencies, or API keys:

```
cd transcribe
set TRANSCRIBE_REAL_STT_SMOKE=1
venv\Scripts\python.exe -m unittest app.transcribe.tests.test_provider_smoke_optional -v
```

The deterministic live transcription tests use provider fixtures and mocks and
run as part of the normal `app.transcribe.tests` suite.

## Security Scanning

We use bandit for security scanning

```
bandit -c ./build/bandit.yaml -r .

To find only high level vulnerabilities run this command
bandit -ll -c ./build/bandit.yaml -r .
```

## Creating Windows installs

Run `setup.bat` once. For a new release, change `VERSION` in `app/transcribe/version.py`. The program shows it in Help > About Transcribe. Then run this in the repository folder:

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

Note that installation files are generated every few weeks. So these file will almost always trail the latest codebase available in the repo.
Latest Binary
- Generated: 2024-06-02
- Git version: 3b3502d

1. Download the zip file from
```
https://drive.google.com/file/d/1kcgGbTKxZqgbJOShL0bc3Do34lLouYxF/view?usp=drive_link
```
2. Unzip the files in a folder.

3. (Optional) Replace the Open API key in `parameters.yaml` or `override.yaml` file in the transcribe directory:

   Replace the Open API key in `parameters.yaml` file manually. Open in a text editor and alter the line:

      ```
        api_key: 'API_KEY'
      ```
      Replace "API_KEY" with the actual OpenAI API key. Save the file.

4. Execute the file `transcribe\transcribe.exe\transcribe.exe`
