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
REM 2.11.0 is the latest version with a matching TorchAudio, which SenseVoice needs.
set "TORCH_BUILD="
for /f %%B in ('python sdk\nvidia_gpu.py') do set "TORCH_BUILD=%%B"
if not defined TORCH_BUILD (
    echo Could not choose a PyTorch build.
    exit /b 1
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
if errorlevel 1 echo WARNING: Could not install pytest. Only developers need it, to run the tests.

if not "%TORCH_BUILD%"=="cpu" (
    python -c "import torch; torch.ones(1).cuda() + 1; print('Transcribe will use the GPU:', torch.cuda.get_device_name(0))"
    if errorlevel 1 echo WARNING: PyTorch cannot use the NVIDIA GPU. Check the NVIDIA driver and installation, then run setup.bat again.
)

echo To Run transcribe, execute the following command
echo python main.py
