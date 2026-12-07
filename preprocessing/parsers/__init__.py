"""
preprocessing/parsers/__init__.py — Parser registry and auto-detection.

Usage:
    from preprocessing.parsers import get_parser, detect_log_type, PARSER_REGISTRY

Adding a new parser:
    1. Create your_parser.py extending BaseParser
    2. Register it here in PARSER_REGISTRY
"""

from preprocessing.parsers.base_parser import BaseParser, RawEvent
from preprocessing.parsers.ssh_parser import SSHParser
from preprocessing.parsers.firewall_parser import FirewallParser
from preprocessing.parsers.web_parser import WebServerParser
from config import LogSource

# ---------------------------------------------------------------------------
# Registry — map log_source key → parser class
# ---------------------------------------------------------------------------

PARSER_REGISTRY: dict[str, type[BaseParser]] = {
    LogSource.SSH:       SSHParser,
    LogSource.FIREWALL:  FirewallParser,
    LogSource.WEBSERVER: WebServerParser,
    # TODO [Part 2]: Add WindowsEventParser, SysmonParser, etc. here
}


def get_parser(log_source: str) -> BaseParser:
    """
    Return an instantiated parser for the given log source key.

    Parameters
    ----------
    log_source : str
        One of the LogSource constants (e.g. "SSH", "FIREWALL", "WEBSERVER").

    Raises
    ------
    ValueError
        If the log_source is not registered.
    """
    key = log_source.upper()
    if key not in PARSER_REGISTRY:
        raise ValueError(
            f"No parser registered for log_source={key!r}. "
            f"Available: {list(PARSER_REGISTRY.keys())}"
        )
    return PARSER_REGISTRY[key]()


def detect_log_type(sample_lines: list[str]) -> str:
    """
    Heuristically detect the log source type from a sample of lines.

    Tries each registered parser on the first non-empty lines and returns
    the log_source key that successfully parses the most lines.

    Parameters
    ----------
    sample_lines : list[str]
        A small sample of log lines (typically first 20–50 lines).

    Returns
    -------
    str
        The detected log source key, or LogSource.UNKNOWN if none match.
    """
    from config import LogSource

    scores: dict[str, int] = {k: 0 for k in PARSER_REGISTRY}
    for key, cls in PARSER_REGISTRY.items():
        parser = cls()
        for line in sample_lines[:30]:
            try:
                if parser.parse_line(line) is not None:
                    scores[key] += 1
            except Exception:  # noqa: BLE001
                pass

    best = max(scores, key=lambda k: scores[k]) if scores else LogSource.UNKNOWN
    return best if scores.get(best, 0) > 0 else LogSource.UNKNOWN


__all__ = [
    "BaseParser",
    "RawEvent",
    "SSHParser",
    "FirewallParser",
    "WebServerParser",
    "PARSER_REGISTRY",
    "get_parser",
    "detect_log_type",
]
