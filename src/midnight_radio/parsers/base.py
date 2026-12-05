"""Book parser protocol and shared parsing errors."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

from midnight_radio.models import ParsedBook


class BookParseError(Exception):
    """Raised when an input book file is malformed or yields no readable content."""


@runtime_checkable
class BookParser(Protocol):
    """Protocol implemented by format-specific book parsers (EPUB, PDF, ...)."""

    def parse(self, path: Path) -> ParsedBook:
        """Parse a book file into normalized metadata and cleaned chapters."""
        ...
