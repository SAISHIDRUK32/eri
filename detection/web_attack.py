"""
detection/web_attack.py — Suspicious Web Request Detector.

Rule:
    Detect HTTP requests whose message field contains one or more configurable
    attack signatures (path traversal, SQL injection, XSS, command injection, etc.).

Thresholds / configuration (all from config.settings):
    web_attack_signatures  : list of substrings to search for (case-sensitive)
    web_attack_min_events  : minimum matching requests per source IP to create
                             an incident (default: 1 — any match triggers alert)

Algorithm:
    1. Filter events to log_source=WEBSERVER with a non-empty message field.
    2. For each event, check whether any configured signature appears in the message.
       IMPORTANT: The message is treated as INERT TEXT — it is NEVER executed or
       interpreted. Detection is purely substring matching (str.__contains__).
    3. Group matching events by source_ip.
    4. If a source IP has >= web_attack_min_events matches → create one AttackIncident
       for that IP (event_count = total matching requests from that IP).

Grouping rationale:
    Creating one incident per attacker IP (rather than one per request) prevents
    dashboard noise when a single attacker sends dozens of payloads.

Confidence score:
    Base 0.70 + 0.05 per additional suspicious request beyond the first, capped at 1.0.
    Multiple matches from the same IP raise confidence.

SECURITY: This detector MUST NOT exec(), eval(), subprocess.run(), or in any way
execute the content of matched signatures. Signatures are matched by substring
comparison only (safe Python `in` operator).
"""

from __future__ import annotations

import logging
import uuid
from typing import NamedTuple

from config import settings, LogSource, Severity
from backend.schemas.schemas import AttackIncidentCreate, LogEventRead
from detection.base_detector import BaseDetector, _to_naive

logger = logging.getLogger(__name__)


class _MatchedEvent(NamedTuple):
    """Internal tuple: an event paired with the patterns it matched."""
    event: LogEventRead
    patterns: list[str]


class WebAttackDetector(BaseDetector):
    """
    Detects suspicious web requests via configurable signature matching.

    All matching is performed as plain string containment checks against the
    event's `message` field.  No content is executed at any point.
    """

    detector_name: str = "SUSPICIOUS_WEB_REQUEST"

    def detect(self, events: list[LogEventRead]) -> list[AttackIncidentCreate]:
        """
        Scan web server events for suspicious request signatures.

        Parameters
        ----------
        events : list[LogEventRead]
            Full event list; self-filters to WEBSERVER events with messages.

        Returns
        -------
        list[AttackIncidentCreate]
            One incident per source IP that meets the minimum-events threshold.
        """
        signatures  = settings.web_attack_signatures
        min_events  = settings.web_attack_min_events

        if not signatures:
            logger.warning("[%s] No signatures configured — skipping detection", self.detector_name)
            return []

        # Step 1: filter to web events that have a message
        web_events = [
            e for e in events
            if e.log_source == LogSource.WEBSERVER
            and e.message is not None
            and e.message.strip()
        ]

        if not web_events:
            return []

        # Step 2: check each event against all signatures (SAFE — substring only)
        matched_by_ip: dict[str, list[_MatchedEvent]] = {}
        total_checked = 0

        for event in web_events:
            total_checked += 1
            msg = event.message  # treated as inert text only
            # Collect every signature that appears in the message
            matched_patterns = [sig for sig in signatures if sig in msg]  # type: ignore[operator]

            if matched_patterns:
                key = event.source_ip or "UNKNOWN_IP"
                matched_by_ip.setdefault(key, []).append(
                    _MatchedEvent(event=event, patterns=matched_patterns)
                )

        # Step 3: build incidents for IPs meeting the minimum threshold
        incidents: list[AttackIncidentCreate] = []

        for src_ip, matches in matched_by_ip.items():
            if len(matches) < min_events:
                continue   # below threshold → not an incident

            # Sort by timestamp (ascending) to get start/end times
            timestamped = sorted(
                [m for m in matches if m.event.timestamp is not None],
                key=lambda m: _to_naive(m.event.timestamp),   # type: ignore[arg-type, return-value]
            )
            start_time = timestamped[0].event.timestamp  if timestamped else None
            end_time   = timestamped[-1].event.timestamp if timestamped else None

            # Aggregate all unique matched patterns for the explanation
            all_patterns = sorted({
                p
                for m in matches
                for p in m.patterns
            })

            target_ip = self._most_common_dest(matches)
            event_count = len(matches)
            confidence  = min(1.0, 0.70 + 0.05 * (event_count - 1))
            explanation = self._explain(
                src_ip=src_ip if src_ip != "UNKNOWN_IP" else None,
                event_count=event_count,
                patterns=all_patterns,
                target_ip=target_ip,
            )

            incidents.append(
                AttackIncidentCreate(
                    attack_id=str(uuid.uuid4()),
                    attack_type=self.detector_name,
                    source_ip=src_ip if src_ip != "UNKNOWN_IP" else None,
                    target_ip=target_ip,
                    start_time=start_time,
                    end_time=end_time,
                    event_count=event_count,
                    severity=Severity.HIGH,
                    confidence=round(confidence, 4),
                    explanation=explanation,
                )
            )
            logger.debug(
                "[%s] Attack detected: %s (%d events, patterns=%s)",
                self.detector_name, src_ip, event_count, all_patterns[:3],
            )

        logger.info(
            "[%s] Checked %d web events → %d incident(s)",
            self.detector_name, total_checked, len(incidents),
        )
        return incidents

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _most_common_dest(matches: list[_MatchedEvent]) -> str | None:
        """Return the most frequent destination_ip among matched events."""
        counts: dict[str, int] = {}
        for m in matches:
            if m.event.destination_ip:
                counts[m.event.destination_ip] = (
                    counts.get(m.event.destination_ip, 0) + 1
                )
        return max(counts, key=lambda k: counts[k]) if counts else None

    @staticmethod
    def _explain(
        src_ip: str | None,
        event_count: int,
        patterns: list[str],
        target_ip: str | None,
    ) -> str:
        src  = src_ip   or "unknown source"
        tgt  = f" against {target_ip}" if target_ip else ""
        # Show at most 5 patterns to keep explanation readable
        shown = patterns[:5]
        more  = f" and {len(patterns) - 5} more" if len(patterns) > 5 else ""
        pattern_str = ", ".join(f"'{p}'" for p in shown) + more
        return (
            f"{event_count} suspicious web request(s) detected from {src}{tgt}. "
            f"Matched rule-based signature(s): {pattern_str}. "
            f"Detection method: configurable substring matching (rule-based, not ML). "
            f"Potential attack types: path traversal, SQL injection, XSS, or command injection."
        )
