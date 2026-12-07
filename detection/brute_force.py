"""
detection/brute_force.py — SSH Brute-Force Attack Detector.

Rule:
    Detect >= N failed SSH authentication attempts from the same source IP
    within a configurable time window.

Thresholds (all read from config.settings — never hardcoded here):
    ssh_brute_force_min_attempts   : default 20
    ssh_brute_force_window_seconds : default 120

Algorithm:
    1. Filter events to: event_type=LOGIN_FAILED AND log_source=SSH.
    2. Group filtered events by source_ip.
    3. For each source IP, sort events by timestamp.
    4. Apply a forward-sliding window of window_seconds duration.
    5. If the window contains >= threshold events → create an AttackIncident.
    6. Advance the pointer past the matched window to avoid duplicate incidents
       for the same burst.

Confidence score:
    min(1.0, event_count / threshold)
    A burst exactly at threshold scores ~1.0; larger bursts stay capped at 1.0.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime

from config import settings, EventType, LogSource, Severity
from backend.schemas.schemas import AttackIncidentCreate, LogEventRead
from detection.base_detector import BaseDetector, _to_naive

logger = logging.getLogger(__name__)


class SSHBruteForceDetector(BaseDetector):
    """
    Detects SSH brute-force attacks using a forward-sliding time window.

    Returns one AttackIncident per detected burst per source IP.
    Multiple distinct bursts from the same IP produce multiple incidents.
    """

    detector_name: str = "SSH_BRUTE_FORCE"

    def detect(self, events: list[LogEventRead]) -> list[AttackIncidentCreate]:
        """
        Scan events for SSH brute-force patterns.

        Parameters
        ----------
        events : list[LogEventRead]
            Full event list; this detector self-filters to relevant events.

        Returns
        -------
        list[AttackIncidentCreate]
            One incident per detected brute-force burst.
        """
        threshold = settings.ssh_brute_force_min_attempts
        window_sec = settings.ssh_brute_force_window_seconds

        # Step 1: filter to failed SSH logins with a usable timestamp
        failed = [
            e for e in events
            if e.event_type == EventType.LOGIN_FAILED
            and e.log_source == LogSource.SSH
            and e.timestamp is not None
            and e.source_ip is not None
        ]

        if not failed:
            return []

        # Step 2: group by source IP
        by_ip: dict[str, list[LogEventRead]] = {}
        for e in failed:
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
            if t_start is None:          # guard — already filtered above
                i += 1
                continue

            # Extend window rightward as long as within window_sec
            j = i
            while j < n:
                t_j = _to_naive(events[j].timestamp)
                if t_j is None or (t_j - t_start).total_seconds() > window_sec:
                    break
                j += 1

            window_count = j - i

            if window_count >= threshold:
                window_events = events[i:j]
                # Prefer the most common destination IP as the target
                target_ip = self._most_common_dest(window_events)

                confidence = min(1.0, window_count / threshold)
                explanation = self._explain(
                    src_ip, window_count, window_sec, threshold, target_ip
                )

                incidents.append(
                    AttackIncidentCreate(
                        attack_id=str(uuid.uuid4()),
                        attack_type=self.detector_name,
                        source_ip=src_ip,
                        target_ip=target_ip,
                        start_time=events[i].timestamp,
                        end_time=events[j - 1].timestamp,
                        event_count=window_count,
                        severity=Severity.HIGH,
                        confidence=round(confidence, 4),
                        explanation=explanation,
                    )
                )
                logger.debug(
                    "[%s] Burst detected: %s → %s (%d events, window=%ds)",
                    self.detector_name, src_ip, target_ip, window_count, window_sec,
                )
                i = j  # skip past this burst to avoid double-counting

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
        count: int,
        window_sec: int,
        threshold: int,
        target_ip: str | None,
    ) -> str:
        target = f" targeting {target_ip}" if target_ip else ""
        return (
            f"{count} failed SSH authentication attempt(s) detected from {src_ip}"
            f"{target} within a {window_sec}-second window "
            f"(detection threshold: {threshold} attempts). "
            f"This pattern is consistent with an SSH brute-force attack."
        )
