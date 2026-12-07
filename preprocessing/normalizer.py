"""
preprocessing/normalizer.py — Converts raw parser output into a NormalizedEvent.

The NormalizedEvent dataclass defines the common schema for ALL log types.
Fields that parsers could not extract are stored as None — never raise.

Pipeline:
    raw log line
        → SSHParser / FirewallParser / WebServerParser  →  RawEvent dict
        → normalize(raw_event)                           →  NormalizedEvent
        → NormalizedEvent.__dict__                       →  database insert
"""

import uuid
import logging
import re
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any

from config import EventType, Severity, LogSource

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Timestamp format strings tried in order when parsing raw timestamp strings
# ---------------------------------------------------------------------------

_TS_FORMATS: list[str] = [
    # Apache/Nginx access log: "23/Sep/2024:10:15:03 +0530"
    "%d/%b/%Y:%H:%M:%S %z",
    # Syslog (with year appended by parser): "Sep 23 10:15:03 2024"
    "%b %d %H:%M:%S %Y",
    # ISO 8601: "2024-09-23T10:15:03"
    "%Y-%m-%dT%H:%M:%S",
    # ISO with space: "2024-09-23 10:15:03"
    "%Y-%m-%d %H:%M:%S",
    # ISO with timezone offset: "2024-09-23T10:15:03+05:30"
    "%Y-%m-%dT%H:%M:%S%z",
    # Apache error log: "Mon Sep 23 10:15:03.123456 2024"
    "%a %b %d %H:%M:%S.%f %Y",
    # Apache error log without microseconds: "Mon Sep 23 10:15:03 2024"
    "%a %b %d %H:%M:%S %Y",
]

# Regex for quick IPv4 validation
_RE_IPV4 = re.compile(
    r"^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$"
)

# Port range
_PORT_MIN, _PORT_MAX = 0, 65535


# ---------------------------------------------------------------------------
# NormalizedEvent dataclass — the canonical common schema
# ---------------------------------------------------------------------------

@dataclass
class NormalizedEvent:
    """
    Common normalized event schema for all log sources.

    All fields except `id`, `event_type`, and `log_source` are optional.
    Missing fields are stored as None, never as empty strings or placeholder values.

    Part 2 extension fields (relevance_score, mitre_technique) are defined
    here but remain None until ML components are implemented.
    """

    # --- Identity ---
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    log_source: str = LogSource.UNKNOWN

    # --- Core fields ---
    timestamp: datetime | None = None
    source_ip: str | None = None
    destination_ip: str | None = None
    source_port: int | None = None
    destination_port: int | None = None
    username: str | None = None
    event_type: str = EventType.UNKNOWN
    protocol: str | None = None
    severity: str = Severity.INFO
    message: str | None = None

    # --- TODO [Part 2]: ML-assigned fields ---
    # relevance_score: float | None = None  # ML event-importance score
    # mitre_technique: str | None = None    # e.g. "T1110" for brute force

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dict suitable for database insertion."""
        return asdict(self)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def normalize(raw_event: dict[str, Any]) -> NormalizedEvent:
    """
    Convert a raw parser event dict into a NormalizedEvent.

    This function is deliberately defensive: any field that cannot be
    extracted or validated safely becomes None.

    Parameters
    ----------
    raw_event : dict
        Output dict from any BaseParser.parse_line() call.

    Returns
    -------
    NormalizedEvent
        Fully-populated normalized event with None for missing fields.
    """
    event = NormalizedEvent()

    # Log source
    event.log_source = _safe_str(raw_event.get("log_source")) or LogSource.UNKNOWN

    # Timestamp
    event.timestamp = _parse_timestamp(raw_event.get("timestamp_raw"))

    # IPs — validated to prevent garbage in DB
    event.source_ip      = _validate_ip(raw_event.get("source_ip"))
    event.destination_ip = _validate_ip(raw_event.get("destination_ip"))

    # Ports — validated to 0–65535
    event.source_port      = _validate_port(raw_event.get("source_port"))
    event.destination_port = _validate_port(raw_event.get("destination_port"))

    # String fields — strip whitespace, None if empty/dash
    event.username  = _clean_str(raw_event.get("username"))
    event.protocol  = _clean_str(raw_event.get("protocol"))
    event.message   = _safe_str(raw_event.get("message"))

    # Event type — validate against known types, fall back to UNKNOWN
    event.event_type = _validate_event_type(raw_event.get("event_type"))

    # Severity — validate, fall back to INFO
    event.severity = _validate_severity(raw_event.get("severity"))

    return event


def normalize_batch(raw_events: list[dict[str, Any]]) -> list[NormalizedEvent]:
    """
    Normalize a list of raw events.

    Skips events that raise an unexpected error and logs a warning.
    """
    results: list[NormalizedEvent] = []
    for raw in raw_events:
        try:
            results.append(normalize(raw))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Normalization error: %s | raw=%r", exc, str(raw)[:80])
    return results


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

_VALID_EVENT_TYPES: frozenset[str] = frozenset({
    EventType.LOGIN_FAILED,
    EventType.LOGIN_SUCCESS,
    EventType.CONNECTION,
    EventType.PORT_ACCESS,
    EventType.HTTP_REQUEST,
    EventType.HTTP_ERROR,
    EventType.FILE_ACCESS,
    EventType.UNKNOWN,
})

_VALID_SEVERITIES: frozenset[str] = frozenset({
    Severity.INFO,
    Severity.LOW,
    Severity.MEDIUM,
    Severity.HIGH,
    Severity.CRITICAL,
})


def _parse_timestamp(raw: Any) -> datetime | None:
    """Try multiple timestamp formats; return UTC-aware datetime or None."""
    if raw is None:
        return None
    raw_str = str(raw).strip()
    if not raw_str:
        return None

    for fmt in _TS_FORMATS:
        try:
            dt = datetime.strptime(raw_str, fmt)
            # Make timezone-aware (UTC) if naive
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        except ValueError:
            continue

    logger.debug("Could not parse timestamp: %r", raw_str)
    return None


def _validate_ip(value: Any) -> str | None:
    """Return the IP string if it looks like a valid IPv4 address, else None."""
    if value is None:
        return None
    ip_str = str(value).strip()
    m = _RE_IPV4.match(ip_str)
    if not m:
        # Could be a hostname — accept short hostnames but reject obvious junk
        if len(ip_str) > 0 and len(ip_str) <= 253:
            return ip_str
        return None
    # Validate each octet 0–255
    if all(0 <= int(g) <= 255 for g in m.groups()):
        return ip_str
    return None


def _validate_port(value: Any) -> int | None:
    """Return port as int if in valid range, else None."""
    if value is None:
        return None
    try:
        p = int(value)
        return p if _PORT_MIN <= p <= _PORT_MAX else None
    except (ValueError, TypeError):
        return None


def _clean_str(value: Any) -> str | None:
    """Strip whitespace; return None for empty strings or common placeholders."""
    if value is None:
        return None
    s = str(value).strip()
    if s in ("", "-", "–", "N/A", "n/a", "null", "NULL", "none", "None"):
        return None
    return s


def _safe_str(value: Any) -> str | None:
    """Convert to string, return None if falsy."""
    if value is None:
        return None
    s = str(value).strip()
    return s if s else None


def _validate_event_type(value: Any) -> str:
    """Return the event type if recognised, else UNKNOWN."""
    s = _clean_str(value)
    if s and s.upper() in _VALID_EVENT_TYPES:
        return s.upper()
    return EventType.UNKNOWN


def _validate_severity(value: Any) -> str:
    """Return the severity if recognised, else INFO."""
    s = _clean_str(value)
    if s and s.upper() in _VALID_SEVERITIES:
        return s.upper()
    return Severity.INFO
