"""What the engines need to use an NVIDIA GPU."""

import glob
import importlib.util
import os

from transcribe.stt import nvidia_gpu
from transcribe.common import utilities

# These packages take seconds to import, so only the engines that need them import them.
# pylint: disable=import-outside-toplevel


def print_gpu_status():
    """Print whether local Whisper uses the GPU, and why not if there is an NVIDIA GPU."""
    import torch
    available = torch.cuda.is_available()
    print(f'[INFO] Speech To Text - Whisper using GPU: {available}')
    if available or not nvidia_gpu.is_present():
        return
    if torch.version.cuda is None and nvidia_gpu.needs_cuda_packages():
        print('[WARNING] This engine cannot use an RTX 50 series card, so transcription is slower. '
              'The default engine can: python main.py -stt faster-whisper')
    elif torch.version.cuda is None:
        print('[WARNING] The installed PyTorch cannot use the NVIDIA GPU, so transcription is slower. '
              'Run setup.bat again to install one that can.')
    else:
        print('[WARNING] PyTorch cannot use the NVIDIA GPU, so transcription is slower. '
              'Check the NVIDIA driver and installation.')


def cuda_library_folders() -> list[str]:
    """The folders that can have the libraries of CUDA. PyTorch has them if it was installed with GPU support.
    For RTX 50 series cards, setup.bat installs the packages of NVIDIA. The Windows package has its own folder."""
    package_folder = utilities.get_package_folder()
    if package_folder is not None:
        return [os.path.join(package_folder, 'gpu')]
    torch, nvidia = importlib.util.find_spec('torch'), importlib.util.find_spec('nvidia')
    folders = [] if torch is None else [os.path.join(os.path.dirname(torch.origin), 'lib')]
    for location in nvidia.submodule_search_locations if nvidia else []:
        folders += sorted(glob.glob(os.path.join(glob.escape(location), '*', 'bin')))
    return folders
