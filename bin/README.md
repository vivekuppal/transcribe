# Whisper.cpp files

These files are from `whisper-bin-x64.zip` of whisper.cpp [release b5907](https://github.com/ggml-org/whisper.cpp/releases/tag/b5907), without changes. They run on any computer with 64-bit Windows and use the processor.

| File | Use |
|---|---|
| `whisper-server.exe` | Keeps the model in memory and transcribes the audio that Transcribe sends |
| `whisper.dll`, `ggml.dll`, `ggml-base.dll` | The libraries of whisper.cpp |
| `ggml-cpu-*.dll` | One for each kind of processor. The program chooses the fastest one that works |
| `LICENSE.txt` | The license of whisper.cpp |

To update, replace all of them with the same files of a newer release.

The version for NVIDIA GPUs is too large for the repository. Users can add it in the folder `Release` here, see [Whisper.cpp with an NVIDIA GPU](../README.md#whispercpp-with-an-nvidia-gpu). This folder is not part of the repository or the Windows packages.
