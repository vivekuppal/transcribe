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
set "CUDA_PACKAGES="
for /f "tokens=1,2,*" %%A in ('python sdk\nvidia_gpu.py') do (
    set "TORCH_BUILD=%%A"
    set "TORCH_VERSION=%%B"
    set "CUDA_PACKAGES=%%C"
)
if not defined TORCH_BUILD (
    echo Could not choose a PyTorch build.
    exit /b 1
)
echo Installing PyTorch %TORCH_VERSION%, build: %TORCH_BUILD%
python -m pip install torch==%TORCH_VERSION%+%TORCH_BUILD% --index-url https://download.pytorch.org/whl/%TORCH_BUILD%
if errorlevel 1 (
    echo Could not install PyTorch. See the error above. Python 3.11 to 3.14 is supported.
    exit /b 1
)
if defined CUDA_PACKAGES (
    echo Installing the CUDA libraries for the RTX 50 series card
    python -m pip install %CUDA_PACKAGES%
    if errorlevel 1 (
        echo Could not install the CUDA libraries. See the error above.
        exit /b 1
    )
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
if defined CUDA_PACKAGES (
    python -c "import ctranslate2; exit(ctranslate2.get_cuda_device_count() == 0)"
    if errorlevel 1 (
        echo WARNING: faster-whisper cannot use the NVIDIA GPU. Check the NVIDIA driver, then run setup.bat again.
    ) else (
        echo Transcribe will use the GPU. The engines whisper and sensevoice will use the CPU.
    )
)

echo To Run transcribe, execute the following command
echo python main.py
