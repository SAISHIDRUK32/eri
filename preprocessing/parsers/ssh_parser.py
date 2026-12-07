"""
preprocessing/parsers/ssh_parser.py — Parser for Linux SSH / auth log files.

Handles the standard syslog format used by /var/log/auth.log on Debian/Ubuntu
and /var/log/secure on RHEL/CentOS.

Example lines handled:
    Sep 23 10:15:03 server sshd[1234]: Failed password for root from 192.168.1.1 port 54321 ssh2
    Sep 23 10:15:04 server sshd[1234]: Accepted password for alice from 10.0.0.5 port 22345 ssh2
    Sep 23 10:15:05 server sshd[1234]: Invalid user bob from 203.0.113.42 port 12345
    Sep 23 10:15:06 server sshd[1234]: Connection closed by 10.0.0.5 port 22345
    Sep 23 10:15:07 server sshd[1234]: Disconnected from invalid user eve 198.51.100.1 port 33333 [preauth]
"""

import re
import logging
from typing import ClassVar

from preprocessing.parsers.base_parser import BaseParser, RawEvent
from config import EventType, Severity, LogSource

logger = logging.getLogger(__name__)


class SSHParser(BaseParser):
    """
    Parser for Linux SSH/auth log files (syslog format).

    Parses authentication events including failed/successful logins,
    invalid user attempts, and connection events.
    """

    log_source: str = LogSource.SSH

    # ------------------------------------------------------------------ #
    # Compiled regex patterns                                             #
    # ------------------------------------------------------------------ #

    # Standard syslog header: "Sep 23 10:15:03 hostname process[pid]:"
    _RE_SYSLOG_HEADER: ClassVar[re.Pattern] = re.compile(
        r"^(?P<month>\w{3})\s+(?P<day>\d{1,2})\s+(?P<time>\d{2}:\d{2}:\d{2})"
        r"\s+(?P<host>\S+)\s+(?P<process>\S+?)(?:\[(?P<pid>\d+)\])?:\s+"
        r"(?P<body>.+)$"
    )

    # Failed password / Failed publickey
    _RE_FAILED_AUTH: ClassVar[re.Pattern] = re.compile(
        r"Failed (?P<method>\S+) for (?:invalid user )?(?P<username>\S+)"
        r" from (?P<src_ip>\S+) port (?P<src_port>\d+)"
    )

    # Accepted password / publickey
    _RE_ACCEPTED_AUTH: ClassVar[re.Pattern] = re.compile(
        r"Accepted (?P<method>\S+) for (?P<username>\S+)"
        r" from (?P<src_ip>\S+) port (?P<src_port>\d+)"
    )

    # Invalid user (no method specified)
    _RE_INVALID_USER: ClassVar[re.Pattern] = re.compile(
        r"Invalid user (?P<username>\S+)"
        r" from (?P<src_ip>\S+)(?:\s+port (?P<src_port>\d+))?"
    )

    # Connection closed / disconnected — handles both "by" and "from" variants
    _RE_CONNECTION: ClassVar[re.Pattern] = re.compile(
        r"(?:Connection closed|Disconnected)"
        r"(?:\s+(?:by|from)(?:\s+invalid\s+user\s+\S+)?)"
        r"\s+(?P<src_ip>\d+\.\d+\.\d+\.\d+)"
        r"(?:\s+port\s+(?P<src_port>\d+))?"
    )

    # Connection reset / refused
    _RE_CONNECTION_RESET: ClassVar[re.Pattern] = re.compile(
        r"Connection reset by (?P<src_ip>\d+\.\d+\.\d+\.\d+)"
        r"(?: port (?P<src_port>\d+))?"
    )

    # Current year for timestamp construction (syslog omits year)
    _CURRENT_YEAR: ClassVar[int] = 2024

    def parse_line(self, line: str) -> RawEvent | None:
        """
        Parse a single SSH/auth log line.

        Returns None for lines that are not SSH-related or are unrecognisable.
        Never raises — malformed lines return None.
        """
        line = line.strip()
        if not line:
            return None

        # Parse syslog header
        m = self._RE_SYSLOG_HEADER.match(line)
        if not m:
            return None

        header = m.groupdict()
        body: str = header["body"]

        # Skip non-sshd processes (e.g. sudo, cron appearing in auth.log)
        process = header.get("process", "")
        if "sshd" not in process.lower():
            return None

        # Build timestamp string: "Sep 23 10:15:03 2024"
        timestamp_raw = (
            f"{header['month']} {header['day']} {header['time']} {self._CURRENT_YEAR}"
        )

        event = self._empty_raw_event()
        event["timestamp_raw"] = timestamp_raw
        event["destination_ip"] = header.get("host")  # server hostname/IP

        # ---- Classify body into event types ---- #

        # 1. Failed authentication
        m_fail = self._RE_FAILED_AUTH.search(body)
        if m_fail:
            event.update({
                "event_type": EventType.LOGIN_FAILED,
                "username": m_fail.group("username"),
                "source_ip": m_fail.group("src_ip"),
                "source_port": self._safe_int(m_fail.group("src_port")),
                "protocol": "SSH",
                "severity": Severity.MEDIUM,
                "message": body,
            })
            return event

        # 2. Accepted / successful authentication
        m_ok = self._RE_ACCEPTED_AUTH.search(body)
        if m_ok:
            event.update({
                "event_type": EventType.LOGIN_SUCCESS,
                "username": m_ok.group("username"),
                "source_ip": m_ok.group("src_ip"),
                "source_port": self._safe_int(m_ok.group("src_port")),
                "protocol": "SSH",
                "severity": Severity.INFO,
                "message": body,
            })
            return event

        # 3. Invalid user (counts as failed login)
        m_inv = self._RE_INVALID_USER.search(body)
        if m_inv:
            event.update({
                "event_type": EventType.LOGIN_FAILED,
                "username": m_inv.group("username"),
                "source_ip": m_inv.group("src_ip"),
                "source_port": self._safe_int(m_inv.group("src_port")),
                "protocol": "SSH",
                "severity": Severity.MEDIUM,
                "message": body,
            })
            return event

        # 4. Connection closed / disconnected
        m_conn = self._RE_CONNECTION.search(body)
        if m_conn:
            event.update({
                "event_type": EventType.CONNECTION,
                "source_ip": m_conn.group("src_ip"),
                "source_port": self._safe_int(m_conn.group("src_port")),
                "protocol": "SSH",
                "severity": Severity.INFO,
                "message": body,
            })
            return event

        # 5. Connection reset
        m_rst = self._RE_CONNECTION_RESET.search(body)
        if m_rst:
            event.update({
                "event_type": EventType.CONNECTION,
                "source_ip": m_rst.group("src_ip"),
                "source_port": self._safe_int(m_rst.group("src_port")),
                "protocol": "SSH",
                "severity": Severity.LOW,
                "message": body,
            })
            return event

        # 6. Other sshd lines: return as UNKNOWN for completeness
        event.update({
            "event_type": EventType.UNKNOWN,
            "severity": Severity.INFO,
            "message": body,
        })
        return event
