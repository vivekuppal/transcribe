@echo off
REM Builds the Windows packages in the dist folder. Run setup.bat once before this.
REM Use "generate_binary.bat --cpu-only" to build only the package without the NVIDIA libraries.
setlocal
cd /d "%~dp0.."
set "PYTHON="
for %%F in (.venv venv) do (
    if not defined PYTHON if exist %%F\Scripts\python.exe (
        %%F\Scripts\python.exe -c "import faster_whisper" >nul 2>&1 && set "PYTHON=%%F\Scripts\python.exe"
    )
)
if not defined PYTHON (
    echo No virtual environment with the packages of Transcribe found. Run setup.bat first.
    exit /b 1
)
REM In its own folder, so that the environment of the program does not change.
if not exist build\tools\PyInstaller (
    "%PYTHON%" -m pip install --target build\tools pyinstaller==6.22.3
    if errorlevel 1 exit /b 1
)
"%PYTHON%" build\build.py %*
