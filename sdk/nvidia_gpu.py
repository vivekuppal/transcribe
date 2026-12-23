"""Detects NVIDIA GPUs.

setup.bat runs this file before any package is installed, so it only uses the standard library.
"""
import subprocess

# Later versions only have builds for CUDA 13. faster-whisper and whisper.cpp need the libraries of CUDA 12.
PYTORCH_VERSION = '2.14.1'
# The libraries of CUDA 12 without PyTorch, for faster-whisper and whisper.cpp.
CUDA_PACKAGES = ('nvidia-cublas-cu12==12.9.2.10', 'nvidia-cudnn-cu12==9.28.1.4', 'nvidia-cuda-runtime-cu12==12.9.79')


def _query(field: str) -> list[str]:
    """The value of a field for each NVIDIA GPU that is present and works."""
    try:
        result = subprocess.run(['nvidia-smi', f'--query-gpu={field}', '--format=csv,noheader'],
                                capture_output=True, text=True, timeout=20, check=False,
                                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    except (OSError, subprocess.SubprocessError):
        return []
    # nvidia-smi can remain after a GPU was removed. It then returns an error.
    return result.stdout.split('\n')[:-1] if result.returncode == 0 else []


def is_present() -> bool:
    """Whether there is an NVIDIA GPU that works."""
    return bool(_query('name'))


def needs_cuda_packages() -> bool:
    """Whether there is an RTX 50 series card (compute capability 12). They need CUDA 12.8, and the last PyTorch
    with a build for it is 2.11.0, which has a known vulnerability. So they get PyTorch for the CPU, and the
    libraries of CUDA from NVIDIA."""
    # Old drivers do not know this field.
    return any(capability.strip().startswith('12.') for capability in _query('compute_cap'))


def pytorch_build() -> str:
    """The PyTorch build to install on this computer."""
    return 'cu126' if is_present() and not needs_cuda_packages() else 'cpu'


if __name__ == '__main__':
    print(pytorch_build(), PYTORCH_VERSION, *(CUDA_PACKAGES if needs_cuda_packages() else ()))
