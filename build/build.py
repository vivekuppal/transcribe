"""Builds the Windows packages of Transcribe:

    dist/<date>-transcribe-cpu-only.zip
    dist/<date>-transcribe-gpu+cpu.zip      the same with the NVIDIA libraries for the GPU

Run build/generate_binary.bat, which installs PyInstaller in build/tools and starts this script.

The packages have faster-whisper, but not PyTorch, which would add more than 4 GB. So they do not have the
engines whisper and sensevoice. Settings are never taken from this computer: override.yaml is always empty,
and parameters.yaml is the committed one.
"""
import argparse
import concurrent.futures
import datetime
import importlib.util
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "build" / "tools"
WORK = ROOT / "build" / "work"
DIST = ROOT / "dist"
NAME = "transcribe"

DATA_PACKAGES = ("customtkinter", "wordcloud", "faster_whisper")
# hf_xet makes downloads faster, but pip does not always install it. It is only used if its version is known.
METADATA_PACKAGES = ("huggingface_hub", "hf_xet")
# They need PyTorch, or only other excluded packages need them.
EXCLUDED_MODULES = ("torch", "torchaudio", "whisper", "funasr", "modelscope", "transformers", "numba", "llvmlite",
                    "scipy", "sympy", "tiktoken", "pytest", "bandit")
# The libraries that faster-whisper loads for the GPU.
GPU_LIBRARIES = ("cublas64_12.dll", "cublasLt64_12.dll", "cudnn64_9.dll")
# faster-whisper crashes with old versions of them, and Python and other programs have such versions.
RUNTIME_LIBRARIES = ("msvcp140.dll", "msvcp140_1.dll", "vcruntime140.dll", "vcruntime140_1.dll")
# whisper-server.exe is a program of its own, so it does not find those of transcribe.exe.
WHISPER_CPP_LIBRARIES = ("msvcp140.dll", "vcomp140.dll", "vcruntime140.dll", "vcruntime140_1.dll")
WINDOWS = Path(os.environ.get("SystemRoot", "C:\\Windows"))
PRIVATE_FILES = ("uid.lock", "app.db", "mic.wav", "speaker.wav", "Transcribe.log")

VERSION = runpy.run_path(str(ROOT / "src" / "transcribe" / "version.py"))["VERSION"]
# The details that Windows shows in the properties of transcribe.exe.
VERSION_FILE = """VSVersionInfo(
  ffi=FixedFileInfo(filevers={numbers}, prodvers={numbers}),
  kids=[
    StringFileInfo([StringTable("040904B0", [
      StringStruct("CompanyName", "Lappu AI"),
      StringStruct("FileDescription", "Transcribe"),
      StringStruct("FileVersion", "{version}"),
      StringStruct("OriginalFilename", "transcribe.exe"),
      StringStruct("ProductName", "Transcribe"),
      StringStruct("ProductVersion", "{version}")])]),
    VarFileInfo([VarStruct("Translation", [1033, 1200])])
  ]
)
"""

README = """Transcribe {version} ({commit})

1. Start transcribe.exe. Windows may ask you to confirm the first start.
2. The first start downloads the speech to text model. This needs an internet connection once.
3. For responses, add an OpenAI API key to override.yaml:

OpenAI:
  api_key: 'API_KEY'

The gpu+cpu package uses an NVIDIA GPU if there is one. The cpu-only package works the same, but slower.
The engines whisper and sensevoice are not included. The default, faster-whisper, has the same models as whisper.

https://github.com/vivekuppal/transcribe
"""


def git(*arguments) -> bytes:
    """The output of a git command."""
    return subprocess.run(["git", *arguments], cwd=ROOT, check=True, capture_output=True).stdout


def find_commit() -> str:
    """The commit, with a + if the code has changes that are not committed."""
    changes = git("status", "--porcelain", "--untracked-files=no", "--", "*.py").strip()
    return git("rev-parse", "--short", "HEAD").decode().strip() + ("+" if changes else "")


def get_gpu_libraries() -> list[Path]:
    """The libraries from the packages of NVIDIA. They are downloaded once for each version. The ones of the
    installed PyTorch are for CUDA 12.6, which does not support RTX 50 series cards."""
    packages = runpy.run_path(str(ROOT / "src" / "transcribe" / "stt" / "nvidia_gpu.py"))["CUDA_PACKAGES"]
    folder = TOOLS / "-".join(["cuda", *(package.split("==")[1] for package in packages)])
    if not folder.is_dir():
        TOOLS.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=TOOLS) as temporary:
            print("Downloading the NVIDIA libraries (1.3 GB)", flush=True)
            subprocess.run([sys.executable, "-m", "pip", "download", "--no-deps", "--no-cache-dir", "--only-binary=:all:",
                            "--dest", temporary, *packages], check=True)
            libraries = Path(temporary, "libraries")
            libraries.mkdir()
            for path in Path(temporary).glob("*.whl"):
                with zipfile.ZipFile(path) as package:
                    for name in package.namelist():
                        if name.rsplit("/", 1)[-1] in GPU_LIBRARIES:
                            with package.open(name) as source, open(libraries / Path(name).name, "wb") as target:
                                shutil.copyfileobj(source, target)
            missing = [name for name in GPU_LIBRARIES if not (libraries / name).is_file()]
            if missing:
                raise SystemExit(f"The packages of NVIDIA do not have {', '.join(missing)}.")
            libraries.rename(folder)        # only when it is complete
    return [folder / name for name in GPU_LIBRARIES]


def write_version_file() -> Path:
    """Write the details of transcribe.exe for PyInstaller."""
    WORK.mkdir(parents=True, exist_ok=True)
    path = WORK / "version_info.txt"
    numbers = tuple(int(number) for number in VERSION.split(".")) + (0,)
    path.write_text(VERSION_FILE.format(numbers=numbers, version=VERSION), encoding="utf-8")
    return path


def build_program() -> Path:
    """Returns the folder with transcribe.exe."""
    command = [sys.executable, "-m", "PyInstaller", str(ROOT / "build" / "launcher.py"), "--name", NAME,
               "--version-file", str(write_version_file()),
               "--noconfirm", "--log-level", "WARN", "--paths", str(ROOT / "src"),
               "--distpath", str(WORK / "dist"), "--workpath", str(WORK / "temp"), "--specpath", str(WORK),
               "--collect-binaries", "ctranslate2"]
    metadata = [name for name in METADATA_PACKAGES if importlib.util.find_spec(name)]
    for option, names in (("--collect-data", DATA_PACKAGES), ("--copy-metadata", metadata),
                          ("--exclude-module", EXCLUDED_MODULES)):
        for name in names:
            command += [option, name]
    # PyInstaller searches for libraries in PATH. Without this, it takes them from other programs, such as Java.
    path = os.pathsep.join([str(WINDOWS / "System32"), str(WINDOWS)])
    subprocess.run(command, cwd=ROOT, check=True, env={**os.environ, "PATH": path, "PYTHONPATH": str(TOOLS)})
    folder = WORK / "dist" / NAME
    for name in RUNTIME_LIBRARIES:
        shutil.copy2(WINDOWS / "System32" / name, folder / "_internal" / name)
    return folder


def add_files(folder: Path, commit: str):
    """Add the files that belong next to transcribe.exe."""
    (folder / "override.yaml").write_bytes(b"")
    (folder / "parameters.yaml").write_bytes(git("show", "HEAD:src/transcribe/config/parameters.yaml"))
    (folder / "version.txt").write_text(commit, encoding="utf-8")
    (folder / "README.txt").write_text(README.format(version=VERSION, commit=commit), encoding="utf-8")
    shutil.copy2(ROOT / "LICENSE", folder / "LICENSE.txt")
    (folder / "licenses").mkdir(exist_ok=True)
    shutil.copy2(ROOT / "src" / "transcribe" / "audio" / "speech_recognition" / "LICENSE.txt",
                 folder / "licenses" / "SpeechRecognition.txt")
    # The user can have a current whisper.cpp in bin/Release, which is large.
    shutil.copytree(ROOT / "bin", folder / "bin", dirs_exist_ok=True, ignore=shutil.ignore_patterns("Release"))
    for name in WHISPER_CPP_LIBRARIES:
        shutil.copy2(WINDOWS / "System32" / name, folder / "bin" / name)


def check_contents(sizes: dict[str, int]):
    """Stop if a package with these files would have private files or settings."""
    settings = [name for name in sizes if name.endswith("override.yaml")]
    private = [name for name in sizes if name.rsplit("/", 1)[-1] in PRIVATE_FILES]
    if settings != [f"{NAME}/override.yaml"] or sizes[settings[0]] != 0 or private:
        raise SystemExit(f"The package would have private files or settings: {settings + private}")


def write_zip(target: Path, folder: Path, gpu_libraries: list[Path]):
    """Write the package. It only gets its name when it is complete and nothing private is in it."""
    target.unlink(missing_ok=True)      # An older package must not look like the result of a failed build.
    files = {path.relative_to(folder).as_posix(): path for path in sorted(folder.rglob("*")) if path.is_file()}
    files.update({f"gpu/{path.name}": path for path in gpu_libraries})
    files = {f"{NAME}/{name}": path for name, path in files.items()}
    expected = {name: path.stat().st_size for name, path in files.items()}
    check_contents(expected)

    temporary = target.with_name(target.name + ".part")
    try:
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as package:
            for name, path in files.items():
                package.write(path, name)
        with zipfile.ZipFile(temporary) as package:
            sizes = {entry.filename: entry.file_size for entry in package.infolist()}
        check_contents(sizes)
        if sizes != expected:
            raise SystemExit("The files changed while the package was written. Build it again.")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"{target}: {target.stat().st_size / 1e6:.0f} MB, unpacked {sum(sizes.values()) / 1e6:.0f} MB")


def main():
    """Build the packages."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cpu-only", action="store_true", help="do not build the gpu+cpu package")
    arguments = parser.parse_args()

    packages = {"cpu-only": []}
    if not arguments.cpu_only:
        packages["gpu+cpu"] = get_gpu_libraries()
    folder = build_program()
    add_files(folder, find_commit())
    DIST.mkdir(exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor() as executor:
        prefix = f"{datetime.date.today()}-{NAME}-{VERSION}"
        tasks = [executor.submit(write_zip, DIST / f"{prefix}-{name}.zip", folder, libraries)
                 for name, libraries in packages.items()]
        for task in tasks:
            task.result()


if __name__ == "__main__":
    main()
