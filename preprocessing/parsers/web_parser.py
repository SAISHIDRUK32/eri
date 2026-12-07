"""
preprocessing/parsers/web_parser.py — Parser for web server access/error logs.

Supports:
  - Apache/Nginx Combined Log Format (CLF):
      127.0.0.1 - frank [10/Oct/2024:13:55:36 -0700] "GET /index.html HTTP/1.1" 200 2326
      127.0.0.1 - frank [10/Oct/2024:13:55:36 -0700] "GET /index.html HTTP/1.1" 200 2326 "-" "Mozilla/5.0"

  - Apache/Nginx Error Log Format:
      [Mon Sep 23 10:15:03.123456 2024] [error] [pid 1234] client 1.2.3.4:54321, ...
"""

import re
import logging
from typing import ClassVar

from preprocessing.parsers.base_parser import BaseParser, RawEvent
from config import EventType, Severity, LogSource

logger = logging.getLogger(__name__)


class WebServerParser(BaseParser):
    """
    Parser for Apache / Nginx web server log files.

    Handles combined access log format and error log format.
    HTTP status codes are used to determine event type and severity.
    """

    log_source: str = LogSource.WEBSERVER

    # ------------------------------------------------------------------ #
    # Combined Log Format (CLF + extended)                               #
    # %h %l %u %t "%r" %>s %b ["%{Referer}i" "%{User-Agent}i"]          #
    # ------------------------------------------------------------------ #
    _RE_ACCESS_LOG: ClassVar[re.Pattern] = re.compile(
        r'^(?P<src_ip>\S+)'             # client IP
        r'\s+\S+'                        # ident (usually -)
        r'\s+(?P<username>\S+)'          # auth user (usually -)
        r'\s+\[(?P<timestamp>[^\]]+)\]'  # [timestamp]
        r'\s+"(?P<request>[^"]*)"'       # "METHOD /path HTTP/x.x"
        r'\s+(?P<status>\d{3})'          # HTTP status code
        r'\s+(?P<bytes>\S+)'             # bytes
        r'(?:\s+"(?P<referer>[^"]*)")?'  # optional referer
        r'(?:\s+"(?P<useragent>[^"]*)")?' # optional user-agent
    )

    # ------------------------------------------------------------------ #
    # Apache/Nginx Error Log Format                                       #
    # [Mon Sep 23 10:15:03.123456 2024] [error] [pid 1234] ...          #
    # ------------------------------------------------------------------ #
    _RE_ERROR_LOG: ClassVar[re.Pattern] = re.compile(
        r'^\[(?P<timestamp>[^\]]+)\]'
        r'\s+\[(?P<level>\w+)\]'
        r'(?:\s+\[pid \d+\])?'
        r'(?:\s+client\s+(?P<src_ip>[\d.]+)(?::(?P<src_port>\d+))?)?'
        r'\s*(?P<message>.+)?'
    )

    # Request line: "GET /path HTTP/1.1"
    _RE_REQUEST_LINE: ClassVar[re.Pattern] = re.compile(
        r'^(?P<method>[A-Z]+)\s+(?P<path>\S+)(?:\s+HTTP/(?P<http_ver>\S+))?$'
    )

    # Apache/Nginx timestamp: "23/Sep/2024:10:15:03 +0530"
    _RE_ACCESS_TIMESTAMP: ClassVar[re.Pattern] = re.compile(
        r'(\d{2}/\w{3}/\d{4}:\d{2}:\d{2}:\d{2}(?:\s+[+-]\d{4})?)'
    )

    # ------------------------------------------------------------------ #
    # HTTP status → event type / severity mapping                         #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _classify_status(status: int) -> tuple[str, str]:
        """Return (event_type, severity) based on HTTP status code."""
        if status < 400:
            return EventType.HTTP_REQUEST, Severity.INFO
        if status == 400:
            return EventType.HTTP_ERROR, Severity.LOW
        if status == 401 or status == 403:
            return EventType.HTTP_ERROR, Severity.MEDIUM
        if status == 404:
            return EventType.HTTP_ERROR, Severity.LOW
        if 400 <= status < 500:
            return EventType.HTTP_ERROR, Severity.MEDIUM
        # 5xx
        return EventType.HTTP_ERROR, Severity.HIGH

    def parse_line(self, line: str) -> RawEvent | None:
        """
        Parse a single web server log line.

        Tries access log format first, then error log format.
        Returns None for unrecognisable lines.
        """
        line = line.strip()
        if not line:
            return None

        # Try access log
        m = self._RE_ACCESS_LOG.match(line)
        if m:
            return self._parse_access(m)

        # Try error log
        m_err = self._RE_ERROR_LOG.match(line)
        if m_err:
            return self._parse_error(m_err)

        return None

    # ------------------------------------------------------------------ #
    # Access log parsing                                                  #
    # ------------------------------------------------------------------ #

    def _parse_access(self, m: re.Match) -> RawEvent:
        g = m.groupdict()
        status = int(g.get("status", 0))
        event_type, severity = self._classify_status(status)

        # Parse request line
        request = g.get("request", "")
        method = path = http_ver = None
        m_req = self._RE_REQUEST_LINE.match(request)
        if m_req:
            method   = m_req.group("method")
            path     = m_req.group("path")
            http_ver = m_req.group("http_ver")

        # Sanitise username field ("−" → None)
        username = g.get("username")
        if username in ("-", None):
            username = None

        event = self._empty_raw_event()
        event.update({
            "timestamp_raw": g.get("timestamp"),
            "source_ip": g.get("src_ip"),
            "username": username,
            "destination_port": 80,  # default; overridden if known
            "event_type": event_type,
            "protocol": f"HTTP/{http_ver}" if http_ver else "HTTP",
            "severity": severity,
            "message": (
                f"{method} {path} → {status}"
                if method and path else request
            ),
            # Extra web-specific fields (normalizer will use these)
            "_http_method": method,
            "_http_path": path,
            "_http_status": status,
            "_http_version": http_ver,
            "_user_agent": g.get("useragent"),
            "_referer": g.get("referer"),
            "_bytes": g.get("bytes"),
        })
        return event

    # ------------------------------------------------------------------ #
    # Error log parsing                                                   #
    # ------------------------------------------------------------------ #

    def _parse_error(self, m: re.Match) -> RawEvent | None:
        g = m.groupdict()
        level = (g.get("level") or "error").lower()

        level_severity_map = {
            "emerg":  Severity.CRITICAL,
            "alert":  Severity.CRITICAL,
            "crit":   Severity.HIGH,
            "error":  Severity.HIGH,
            "warn":   Severity.MEDIUM,
            "notice": Severity.LOW,
            "info":   Severity.INFO,
            "debug":  Severity.INFO,
        }
        severity = level_severity_map.get(level, Severity.MEDIUM)

        event = self._empty_raw_event()
        event.update({
            "timestamp_raw": g.get("timestamp"),
            "source_ip": g.get("src_ip"),
            "source_port": self._safe_int(g.get("src_port")),
            "event_type": EventType.HTTP_ERROR,
            "protocol": "HTTP",
            "severity": severity,
            "message": (g.get("message") or "").strip(),
        })
        return event
