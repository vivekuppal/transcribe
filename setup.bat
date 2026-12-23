@echo off
python --version
python -m venv venv
if errorlevel 1 (
    echo Could not create the virtual environment.
    exit /b 1
)
call venv\scripts\activate.bat
python -m pip install --upgrade pip
if errorlevel 1 (
    echo Could not upgrade pip.
    exit /b 1
)

REM Plain "pip install torch" gives a build that cannot use the GPU on Windows.
set "TORCH_BUILD="
for /f %%B in ('python sdk\nvidia_gpu.py') do set "TORCH_BUILD=%%B"
if not defined TORCH_BUILD (
    echo Could not choose a PyTorch build.
    exit /b 1
)
REM Later versions only have builds for CUDA 13. faster-whisper and whisper.cpp need the libraries of CUDA 12.
set "TORCH_VERSION=2.14.1"
REM This is the last version with a build for CUDA 12.8, which RTX 50 series cards need.
if "%TORCH_BUILD%"=="cu128" set "TORCH_VERSION=2.11.0"
echo Installing PyTorch %TORCH_VERSION%, build: %TORCH_BUILD%
python -m pip install torch==%TORCH_VERSION%+%TORCH_BUILD% --index-url https://download.pytorch.org/whl/%TORCH_BUILD%
if errorlevel 1 (
    echo Could not install PyTorch. See the error above. Python 3.11 to 3.14 is supported.
    exit /b 1
)

cd app\transcribe
python -m pip install -r requirements.txt
if errorlevel 1 (
    echo Could not install the packages in requirements.txt.
    exit /b 1
)
python -m pip install pytest
if errorlevel 1 echo WARNING: Could not install pytest. Only developers need it, to run the tests.

if not "%TORCH_BUILD%"=="cpu" (
    python -c "import torch; torch.ones(1).cuda() + 1; print('Transcribe will use the GPU:', torch.cuda.get_device_name(0))"
    if errorlevel 1 echo WARNING: PyTorch cannot use the NVIDIA GPU. Check the NVIDIA driver and installation, then run setup.bat again.
)

echo To Run transcribe, execute the following command
echo python main.py
