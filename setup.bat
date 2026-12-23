@echo off
python --version
python -m venv venv
if errorlevel 1 (
    echo Could not create the virtual environment.
    exit /b 1
)
call venv\scripts\activate.bat
python -m pip install --upgrade pip

REM Plain "pip install torch" gives a build that cannot use the GPU on Windows.
REM 2.11.0 is the latest version with a matching TorchAudio, which SenseVoice needs.
set "TORCH_BUILD=cpu"
where nvidia-smi >nul 2>&1
if not errorlevel 1 (
    set "TORCH_BUILD=cu126"
    REM RTX 50 series cards need CUDA 12.8. That build does not support GTX 10 series and older cards.
    for /f "tokens=1 delims=." %%V in ('nvidia-smi --query-gpu^=compute_cap --format^=csv^,noheader') do if "%%V"=="12" set "TORCH_BUILD=cu128"
)
echo Installing PyTorch build: %TORCH_BUILD%
python -m pip install torch==2.11.0+%TORCH_BUILD% --index-url https://download.pytorch.org/whl/%TORCH_BUILD%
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

if not "%TORCH_BUILD%"=="cpu" (
    python -c "import torch; torch.ones(1).cuda() + 1; print('Transcribe will use the GPU:', torch.cuda.get_device_name(0))"
    if errorlevel 1 echo WARNING: PyTorch cannot use the NVIDIA GPU. Update the NVIDIA driver and run setup.bat again.
)

echo To Run transcribe, execute the following command
echo python main.py
