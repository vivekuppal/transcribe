"""CLI argument parsing and batch task execution."""

from transcribe.cli.arguments import create_args, update_args_config
from transcribe.cli.batch import handle_batch_tasks

__all__ = ["create_args", "handle_batch_tasks", "update_args_config"]
