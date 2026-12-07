"""
preprocessing/parsers/base_parser.py — Abstract base class for all log parsers.

Every concrete parser must implement `parse_line()` and optionally `parse_file()`.
The architecture is extensible: add a new parser by subclassing BaseParser and
registering it in the parser registry (parsers/__init__.py).
"""

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# The canonical raw-event dictionary that every parser must produce.
# Keys with no value must be set to None — never raise on missing fields.
RawEvent = dict[str, Any]


class BaseParser(ABC):
    """
    Abstract base class that every log parser must implement.

    Contract
    --------
    - `parse_line(line: str) -> RawEvent | None`
        Parse a single log line.  Returns a RawEvent dict on success,
        or None if the line should be skipped (blank, comment, etc.).
        Must NEVER raise for normal malformed lines — return None instead.

    - `parse_file(path: Path) -> list[RawEvent]`
        Default implementation: iterate lines and call parse_line().
        Override if the format requires multi-line or binary reading.

    Security note
    -------------
    Parsers must treat log content as inert data.  They must not eval(),
    exec(), or shell-out using values found inside log messages.
    """

    # Subclasses set this to identify the log source (e.g. "SSH")
    log_source: str = "UNKNOWN"

    @abstractmethod
    def parse_line(self, line: str) -> RawEvent | None:
        """
        Parse a single raw log line.

        Parameters
        ----------
        line : str
            A single line from the log file (newline already stripped by caller).

        Returns
        -------
        RawEvent | None
            A dictionary with raw field values, or None to skip this line.
        """

    def parse_file(self, path: Path) -> list[RawEvent]:
        """
        Parse an entire log file line by line.

        Parameters
        ----------
        path : Path
            Absolute or relative path to the log file.

        Returns
        -------
        list[RawEvent]
            All successfully parsed events.  Lines that fail are skipped and
            a warning is logged (never raised to the caller).
        """
        if not path.exists():
            raise FileNotFoundError(f"Log file not found: {path}")
        if not path.is_file():
            raise ValueError(f"Path is not a file: {path}")

        events: list[RawEvent] = []
        errors = 0

        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line_no, raw_line in enumerate(fh, start=1):
                line = raw_line.rstrip("\n\r")
                if not line.strip():
                    continue  # skip blank lines
                try:
                    event = self.parse_line(line)
                    if event is not None:
                        events.append(event)
                except Exception as exc:  # noqa: BLE001
                    errors += 1
                    logger.warning(
                        "[%s] Line %d parse error: %s | line=%r",
                        self.log_source, line_no, exc, line[:120],
                    )

        logger.info(
            "[%s] Parsed %d events from %s (%d lines skipped due to errors)",
            self.log_source, len(events), path.name, errors,
        )
        return events

    def _safe_int(self, value: str | None) -> int | None:
        """Convert a string to int, returning None on failure."""
        if value is None:
            return None
        try:
            return int(value)
        except (ValueError, TypeError):
            return None

    def _empty_raw_event(self) -> RawEvent:
        """Return a RawEvent skeleton with all fields set to None."""
        return {
            "timestamp_raw": None,
            "source_ip": None,
            "destination_ip": None,
            "source_port": None,
            "destination_port": None,
            "username": None,
            "event_type": None,
            "protocol": None,
            "severity": None,
            "message": None,
            "log_source": self.log_source,
        }
