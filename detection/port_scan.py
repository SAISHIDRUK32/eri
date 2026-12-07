"""
detection/port_scan.py — Port Scan Detector.

Rule:
    Detect >= N distinct destination ports accessed from the same source IP
    within a configurable time window.

Thresholds (all read from config.settings — never hardcoded here):
    port_scan_min_distinct_ports : default 10
    port_scan_window_seconds     : default 60

Algorithm:
    1. Filter events to those with both source_ip and destination_port set.
       (Firewall DROP/ALLOW events are the primary source; SSH events lack dest port.)
    2. Group filtered events by source_ip.
    3. For each source IP, sort events by timestamp.
    4. Apply a forward-sliding window of window_seconds duration.
    5. Count DISTINCT destination ports in the window.
    6. If distinct_ports >= threshold → create an AttackIncident.
    7. Advance past the matched window.

Why distinct ports?
    A legitimate client might make many requests to the same port (e.g., port 80).
    A port scanner hits MANY different ports in rapid succession. Counting distinct
    ports separates scanners from heavy legitimate users.

Confidence score:
    min(1.0, distinct_ports / threshold)
"""

from __future__ import annotations

import logging
import uuid

from config import settings, EventType, LogSource, Severity
from backend.schemas.schemas import AttackIncidentCreate, LogEventRead
from detection.base_detector import BaseDetector, _to_naive

logger = logging.getLogger(__name__)


class PortScanDetector(BaseDetector):
    """
    Detects port scanning behaviour using a forward-sliding time window.

    The detector is log-source agnostic: it works on any event that carries
    both source_ip and destination_port. In practice this means firewall events.
    """

    detector_name: str = "PORT_SCAN"

    def detect(self, events: list[LogEventRead]) -> list[AttackIncidentCreate]:
        """
        Scan events for port-scan patterns.

        Parameters
        ----------
        events : list[LogEventRead]
            Full event list; self-filters to events with source_ip + dest_port.

        Returns
        -------
        list[AttackIncidentCreate]
            One incident per detected scan burst per source IP.
        """
        threshold  = settings.port_scan_min_distinct_ports
        window_sec = settings.port_scan_window_seconds

        # Step 1: filter — need source_ip, destination_port, and a usable timestamp
        candidates = [
            e for e in events
            if e.source_ip is not None
            and e.destination_port is not None
            and e.timestamp is not None
        ]

        if not candidates:
            return []

        # Step 2: group by source_ip
        by_ip: dict[str, list[LogEventRead]] = {}
        for e in candidates:
            by_ip.setdefault(e.source_ip, []).append(e)  # type: ignore[index]

        incidents: list[AttackIncidentCreate] = []

        for src_ip, ip_events in by_ip.items():
            # Step 3: sort ascending by timestamp
            ip_events.sort(key=lambda e: _to_naive(e.timestamp))  # type: ignore[arg-type, return-value]
            incidents.extend(
                self._scan_windows(src_ip, ip_events, threshold, window_sec)
            )

        logger.info(
            "[%s] Scanned %d IPs, detected %d incident(s)",
            self.detector_name, len(by_ip), len(incidents),
        )
        return incidents

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _scan_windows(
        self,
        src_ip: str,
        events: list[LogEventRead],
        threshold: int,
        window_sec: int,
    ) -> list[AttackIncidentCreate]:
        """Forward-sliding window scan for a single source IP."""
        incidents: list[AttackIncidentCreate] = []
        n = len(events)
        i = 0

        while i < n:
            t_start = _to_naive(events[i].timestamp)
            if t_start is None:
                i += 1
                continue

            # Collect all events in the window
            j = i
            while j < n:
                t_j = _to_naive(events[j].timestamp)
                if t_j is None or (t_j - t_start).total_seconds() > window_sec:
                    break
                j += 1

            window_events = events[i:j]

            # Count DISTINCT destination ports in this window
            distinct_ports = {
                e.destination_port
                for e in window_events
                if e.destination_port is not None
            }

            if len(distinct_ports) >= threshold:
                target_ip  = self._most_common_dest(window_events)
                confidence = min(1.0, len(distinct_ports) / threshold)
                explanation = self._explain(
                    src_ip, len(distinct_ports), window_sec, threshold, target_ip
                )

                incidents.append(
                    AttackIncidentCreate(
                        attack_id=str(uuid.uuid4()),
                        attack_type=self.detector_name,
                        source_ip=src_ip,
                        target_ip=target_ip,
                        start_time=events[i].timestamp,
                        end_time=events[j - 1].timestamp,
                        event_count=j - i,
                        severity=Severity.HIGH,
                        confidence=round(confidence, 4),
                        explanation=explanation,
                    )
                )
                logger.debug(
                    "[%s] Scan detected: %s → %s (%d distinct ports, window=%ds)",
                    self.detector_name, src_ip, target_ip,
                    len(distinct_ports), window_sec,
                )
                i = j  # skip past this burst

            else:
                i += 1

        return incidents

    @staticmethod
    def _most_common_dest(events: list[LogEventRead]) -> str | None:
        """Return the most frequently occurring destination_ip, or None."""
        counts: dict[str, int] = {}
        for e in events:
            if e.destination_ip:
                counts[e.destination_ip] = counts.get(e.destination_ip, 0) + 1
        return max(counts, key=lambda k: counts[k]) if counts else None

    @staticmethod
    def _explain(
        src_ip: str,
        distinct_ports: int,
        window_sec: int,
        threshold: int,
        target_ip: str | None,
    ) -> str:
        target = f" against {target_ip}" if target_ip else ""
        return (
            f"{distinct_ports} distinct destination port(s) accessed by {src_ip}"
            f"{target} within a {window_sec}-second window "
            f"(detection threshold: {threshold} distinct ports). "
            f"This pattern is consistent with automated port-scanning activity."
        )
