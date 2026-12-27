"""Diagnostics for the packaged commands. Keep local details out of stderr."""

import argparse
import sqlite3
from contextlib import contextmanager
from typing import NoReturn


class CommandParser(argparse.ArgumentParser):
    def __init__(self, module: str, description: str):
        super().__init__(
            prog=f"python -m {module}", description=description, allow_abbrev=False
        )

    def error(self, message: str) -> NoReturn:
        # argparse includes raw values in errors for unknown flags and invalid choices.
        super().error("Invalid arguments. Use --help for supported options.")

    def diagnostic(self, message: str) -> NoReturn:
        """Show an application-defined message without user-supplied values."""
        super().error(message)


@contextmanager
def storage_errors():
    try:
        yield
    except BrokenPipeError:
        raise SystemExit(1) from None
    except (OSError, sqlite3.DatabaseError):
        raise SystemExit("Temporary storage unavailable or cleanup failed") from None
