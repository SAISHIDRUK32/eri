"""
preprocessing/parsers/firewall_parser.py — Parser for network/firewall log files.

Supports two common formats:

Format A — iptables/netfilter kernel log (Linux):
    Sep 23 10:15:03 server kernel: [12345.678] DROP IN=eth0 OUT= MAC=... SRC=1.2.3.4
    DST=5.6.7.8 LEN=60 TTL=64 ID=1234 PROTO=TCP SPT=54321 DPT=22 WINDOW=...

Format B — Generic CSV-style firewall log (many appliances export this):
    timestamp,action,src_ip,dst_ip,src_port,dst_port,protocol,bytes,packets
    2024-09-23T10:15:03,ALLOW,192.168.1.10,10.0.0.1,54321,80,TCP,1024,8
"""

import re
import logging
from typing import ClassVar

from preprocessing.parsers.base_parser import BaseParser, RawEvent
from config import EventType, Severity, LogSource

logger = logging.getLogger(__name__)


class FirewallParser(BaseParser):
    """
    Parser for network/firewall logs.

    Supports:
    - Linux iptables kernel log format
    - Generic CSV firewall export format

    Auto-detects which format a line uses.
    """

    log_source: str = LogSource.FIREWALL

    # ------------------------------------------------------------------ #
    # iptables / netfilter patterns                                       #
    # ------------------------------------------------------------------ #

    _RE_IPTABLES_HEADER: ClassVar[re.Pattern] = re.compile(
        r"^(?P<month>\w{3})\s+(?P<day>\d{1,2})\s+(?P<time>\d{2}:\d{2}:\d{2})"
        r"\s+\S+\s+kernel:\s+.*?(?P<action>DROP|ACCEPT|REJECT|BLOCK|ALLOW)"
        r".*?SRC=(?P<src_ip>\S+)\s+DST=(?P<dst_ip>\S+)",
        re.IGNORECASE,
    )
    _RE_PROTO: ClassVar[re.Pattern] = re.compile(r"PROTO=(\S+)")
    _RE_SPT: ClassVar[re.Pattern] = re.compile(r"SPT=(\d+)")
    _RE_DPT: ClassVar[re.Pattern] = re.compile(r"DPT=(\d+)")

    # ------------------------------------------------------------------ #
    # Generic CSV pattern                                                  #
    # timestamp,action,src_ip,dst_ip,src_port,dst_port,protocol,...      #
    # ------------------------------------------------------------------ #

    _RE_ISO_TS: ClassVar[re.Pattern] = re.compile(
        r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}"
    )

    # CSV header detection
    _CSV_HEADER_KEYWORDS: ClassVar[frozenset] = frozenset(
        {"timestamp", "action", "src_ip", "dst_ip", "protocol"}
    )

    # Current year fallback for syslog-style timestamps
    _CURRENT_YEAR: ClassVar[int] = 2024

    # ------------------------------------------------------------------ #
    # Action → event_type mapping                                         #
    # ------------------------------------------------------------------ #

    _ACTION_MAP: ClassVar[dict[str, str]] = {
        "accept": EventType.CONNECTION,
        "allow":  EventType.CONNECTION,
        "drop":   EventType.PORT_ACCESS,
        "block":  EventType.PORT_ACCESS,
        "reject": EventType.PORT_ACCESS,
    }

    _ACTION_SEVERITY: ClassVar[dict[str, str]] = {
        "accept": Severity.INFO,
        "allow":  Severity.INFO,
        "drop":   Severity.MEDIUM,
        "block":  Severity.MEDIUM,
        "reject": Severity.LOW,
    }

    def parse_line(self, line: str) -> RawEvent | None:
        """
        Parse a single firewall log line.

        Auto-detects iptables vs CSV format.
        Returns None for header rows or unrecognisable lines.
        """
        line = line.strip()
        if not line:
            return None

        # Skip CSV header row
        lower = line.lower()
        if any(kw in lower for kw in self._CSV_HEADER_KEYWORDS) and "," in line:
            parts = [p.strip().lower() for p in line.split(",")]
            if len(set(parts) & self._CSV_HEADER_KEYWORDS) >= 3:
                return None  # This is a header row

        # Auto-detect format
        if "SRC=" in line and "DST=" in line:
            return self._parse_iptables(line)
        if "," in line and self._RE_ISO_TS.match(line):
            return self._parse_csv(line)

        return None

    # ------------------------------------------------------------------ #
    # iptables format                                                     #
    # ------------------------------------------------------------------ #

    def _parse_iptables(self, line: str) -> RawEvent | None:
        m = self._RE_IPTABLES_HEADER.search(line)
        if not m:
            return None

        g = m.groupdict()
        action = g.get("action", "UNKNOWN").lower()
        timestamp_raw = (
            f"{g['month']} {g['day']} {g['time']} {self._CURRENT_YEAR}"
        )

        proto_m = self._RE_PROTO.search(line)
        spt_m   = self._RE_SPT.search(line)
        dpt_m   = self._RE_DPT.search(line)

        event = self._empty_raw_event()
        event.update({
            "timestamp_raw": timestamp_raw,
            "source_ip": g.get("src_ip"),
            "destination_ip": g.get("dst_ip"),
            "source_port": self._safe_int(spt_m.group(1) if spt_m else None),
            "destination_port": self._safe_int(dpt_m.group(1) if dpt_m else None),
            "event_type": self._ACTION_MAP.get(action, EventType.CONNECTION),
            "protocol": proto_m.group(1) if proto_m else None,
            "severity": self._ACTION_SEVERITY.get(action, Severity.INFO),
            "message": f"Firewall {action.upper()}: {g.get('src_ip')} → {g.get('dst_ip')}",
        })
        return event

    # ------------------------------------------------------------------ #
    # CSV format                                                          #
    # timestamp,action,src_ip,dst_ip,src_port,dst_port,protocol,...      #
    # ------------------------------------------------------------------ #

    def _parse_csv(self, line: str) -> RawEvent | None:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            return None

        try:
            timestamp_raw = parts[0]
            action = parts[1].lower()
            src_ip = parts[2] or None
            dst_ip = parts[3] or None
            src_port = self._safe_int(parts[4]) if len(parts) > 4 else None
            dst_port = self._safe_int(parts[5]) if len(parts) > 5 else None
            protocol = parts[6].upper() if len(parts) > 6 and parts[6] else None
        except (IndexError, ValueError):
            return None

        event = self._empty_raw_event()
        event.update({
            "timestamp_raw": timestamp_raw,
            "source_ip": src_ip,
            "destination_ip": dst_ip,
            "source_port": src_port,
            "destination_port": dst_port,
            "event_type": self._ACTION_MAP.get(action, EventType.CONNECTION),
            "protocol": protocol,
            "severity": self._ACTION_SEVERITY.get(action, Severity.INFO),
            "message": f"Firewall {action.upper()}: {src_ip}:{src_port} → {dst_ip}:{dst_port}",
        })
        return event
