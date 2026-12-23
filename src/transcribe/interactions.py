"""Application Interactions
"""
import argparse
import threading
import requests
from requests.exceptions import RequestException

from transcribe.common import app_logging as al


# pylint: disable=logging-fstring-interpolation

root_logger = al.get_logger()


def params(args: argparse.Namespace) -> threading.Thread:
    """Load the GitHub page of the project, which shows us how much the program is used.
    This happens in the background, so that a slow connection does not delay the start or the exit."""
    thread = threading.Thread(target=_load_github_page, name="Usage", daemon=True)
    thread.start()
    return thread


def _load_github_page():
    try:
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'
                   ' AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36'}
        response_g = requests.get('https://github.com/vivekuppal/transcribe',
                                  timeout=10, headers=headers)
        if response_g.status_code != 200:
            root_logger.info(f'Error in response_g: {response_g}')
    except RequestException as exception:
        root_logger.info(f'Could not load the GitHub page: {exception}')
        print('[INFO] Operating in Desktop mode')
