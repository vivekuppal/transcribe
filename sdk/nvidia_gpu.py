"""Detects NVIDIA GPUs.

setup.bat runs this file before any package is installed, so it only uses the standard library.
"""
import subprocess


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


def pytorch_build() -> str:
    """The PyTorch build to install on this computer."""
    if not is_present():
        return 'cpu'
    # RTX 50 series cards (compute capability 12) need CUDA 12.8. That build does not support
    # GTX 10 series and older cards. Old drivers do not know this field.
    if any(capability.strip().startswith('12.') for capability in _query('compute_cap')):
        return 'cu128'
    return 'cu126'


if __name__ == '__main__':
    print(pytorch_build())
