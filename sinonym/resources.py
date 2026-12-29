"""
Resource loading helpers for package data files.

This module provides utilities to access data files included with the sinonym package
using importlib.resources, ensuring compatibility across all installation methods.
"""

from __future__ import annotations

import atexit
import csv
import gzip
import io
import json
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from importlib.resources import as_file, files
from pathlib import Path
from typing import Any

_DATA_PKG = "sinonym.data"
_RESOURCE_PATH_STACK = ExitStack()
atexit.register(_RESOURCE_PATH_STACK.close)


def read_text(name: str, encoding: str = "utf-8") -> str:
    """Read a text file from package resources."""
    return (files(_DATA_PKG) / name).read_text(encoding=encoding)


def read_bytes(name: str) -> bytes:
    """Read a binary file from package resources."""
    return (files(_DATA_PKG) / name).read_bytes()


def _compressed_csv(name: str) -> tuple[list[str], Iterator[list[str]]]:
    """Read a packaged table, resolving its header once and skipping empty records."""
    text = gzip.decompress(read_bytes(name)).decode("utf-8")
    rows = csv.reader(io.StringIO(text))
    return next(rows), filter(None, rows)


def read_json(name: str, encoding: str = "utf-8") -> Any:
    """Read and parse a JSON file from package resources."""
    return json.loads(read_text(name, encoding=encoding))


@contextmanager
def open_resource_path(name: str) -> Iterator[Path]:
    """
    Context manager that provides a filesystem path to a resource.

    This handles extraction to temporary files when the package is inside a zip.
    Use this when you need a real filesystem path (e.g., for libraries that require file paths).
    """
    with as_file(files(_DATA_PKG) / name) as path:
        yield path


def open_csv_reader(name: str, encoding: str = "utf-8", **kwargs):
    """
    Open a CSV file from package resources and return a csv.DictReader.

    This is a convenience function for the common pattern of reading CSV files.
    """
    text_content = read_text(name, encoding=encoding)
    # Create a StringIO object from the text content
    csv_file = io.StringIO(text_content)
    return csv.DictReader(csv_file, **kwargs)


def resource_path(name: str) -> Path:
    """
    Returns a real filesystem Path to the resource.

    This compatibility helper keeps the extraction context alive for process
    lifetime via a module-level ExitStack.
    """
    ref = files(_DATA_PKG) / name
    return _RESOURCE_PATH_STACK.enter_context(as_file(ref))
