"""
tests/test_detection.py — Unit tests for the rule-based attack detection engine.

Test strategy:
  - Each detector is tested in isolation using synthetic LogEventRead objects.
  - NO database is required — detectors work purely on in-memory event lists.
  - Each detection rule is tested with:
      1. Normal-only logs    → zero incidents expected
      2. Attack logs         → exactly the right number of incidents expected
      3. Mixed logs          → attacks detected, normals NOT flagged
      4. Just-below-threshold → zero incidents (critical boundary test)
      5. Exactly-at-threshold → incident detected
      6. Edge cases          → empty input, None timestamps, unknown IPs
  - The full DetectionEngine is tested on a mixed multi-attack scenario.

IMPORTANT: These tests verify rule thresholds come from config.settings,
not from hardcoded literals inside detector code.
"""

from __future__ import annotations

import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.schemas.schemas import LogEventRead, AttackIncidentCreate
from config import EventType, LogSource, Severity, settings
from detection.brute_force import SSHBruteForceDetector
from detection.port_scan import PortScanDetector
from detection.web_attack import WebAttackDetector
from detection.engine import DetectionEngine


# ===========================================================================
# Helpers — synthetic LogEventRead factory
# ===========================================================================

_BASE_TIME = datetime(2024, 9, 23, 10, 0, 0, tzinfo=timezone.utc)


def make_ssh_event(
    event_type: str = EventType.LOGIN_FAILED,
    source_ip: str = "203.0.113.10",
    destination_ip: str = "10.0.0.1",
    timestamp: datetime | None = None,
    username: str = "root",
) -> LogEventRead:
    return LogEventRead(
        id=str(uuid.uuid4()),
        event_type=event_type,
        log_source=LogSource.SSH,
        source_ip=source_ip,
        destination_ip=destination_ip,
        source_port=54321,
        destination_port=None,   # SSH parser does not set destination_port
        protocol="SSH",
        severity=Severity.MEDIUM if event_type == EventType.LOGIN_FAILED else Severity.INFO,
        timestamp=timestamp or _BASE_TIME,
        username=username,
        message=f"Failed password for {username}",
    )


def make_fw_event(
    source_ip: str = "203.0.113.20",
    destination_ip: str = "10.0.0.1",
    destination_port: int = 80,
    timestamp: datetime | None = None,
    event_type: str = EventType.PORT_ACCESS,
    protocol: str = "TCP",
) -> LogEventRead:
    return LogEventRead(
        id=str(uuid.uuid4()),
        event_type=event_type,
        log_source=LogSource.FIREWALL,
        source_ip=source_ip,
        destination_ip=destination_ip,
        source_port=50000 + destination_port,
        destination_port=destination_port,
        protocol=protocol,
        severity=Severity.MEDIUM,
        timestamp=timestamp or _BASE_TIME,
        message=f"Firewall DROP: {source_ip} -> {destination_ip}:{destination_port}",
    )


def make_web_event(
    source_ip: str = "192.0.2.10",
    destination_ip: str = "10.0.0.1",
    message: str = "GET /index.html -> 200",
    timestamp: datetime | None = None,
    event_type: str = EventType.HTTP_REQUEST,
    severity: str = Severity.INFO,
) -> LogEventRead:
    return LogEventRead(
        id=str(uuid.uuid4()),
        event_type=event_type,
        log_source=LogSource.WEBSERVER,
        source_ip=source_ip,
        destination_ip=destination_ip,
        destination_port=80,
        protocol="HTTP",
        severity=severity,
        timestamp=timestamp or _BASE_TIME,
        message=message,
    )


def make_failed_ssh_burst(
    source_ip: str,
    count: int,
    interval_seconds: float = 3.0,
    base_time: datetime = _BASE_TIME,
    destination_ip: str = "10.0.0.1",
) -> list[LogEventRead]:
    """Generate `count` failed SSH logins spaced interval_seconds apart."""
    return [
        make_ssh_event(
            event_type=EventType.LOGIN_FAILED,
            source_ip=source_ip,
            destination_ip=destination_ip,
            timestamp=base_time + timedelta(seconds=i * interval_seconds),
        )
        for i in range(count)
    ]


def make_port_scan_events(
    source_ip: str,
    ports: list[int],
    interval_seconds: float = 0.5,
    base_time: datetime = _BASE_TIME,
    destination_ip: str = "10.0.0.1",
) -> list[LogEventRead]:
    """Generate one firewall event per port in `ports`."""
    return [
        make_fw_event(
            source_ip=source_ip,
            destination_ip=destination_ip,
            destination_port=port,
            timestamp=base_time + timedelta(seconds=i * interval_seconds),
        )
        for i, port in enumerate(ports)
    ]


# ===========================================================================
# SSH Brute-Force Detector Tests
# ===========================================================================

class TestSSHBruteForceDetector:
    """
    Tests for SSHBruteForceDetector.

    Threshold defaults: 20 attempts / 120 seconds.
    """

    @pytest.fixture(autouse=True)
    def detector(self):
        self.det = SSHBruteForceDetector()

    # --- Zero / empty ---

    def test_empty_events_returns_no_incidents(self):
        assert self.det.detect([]) == []

    def test_no_ssh_events_returns_no_incidents(self):
        """Only firewall and web events — brute-force detector stays silent."""
        events = [
            make_fw_event(),
            make_web_event(),
            make_fw_event(destination_port=443),
        ]
        assert self.det.detect(events) == []

    # --- Normal SSH activity ---

    def test_normal_ssh_logins_no_incident(self):
        """Successful logins must never trigger a brute-force incident."""
        events = [
            make_ssh_event(event_type=EventType.LOGIN_SUCCESS)
            for _ in range(50)
        ]
        assert self.det.detect(events) == []

    def test_few_failed_logins_no_incident(self):
        """5 failed logins — well below threshold of 20."""
        events = make_failed_ssh_burst("203.0.113.10", count=5)
        assert self.det.detect(events) == []

    # --- Below threshold boundary ---

    def test_exactly_one_below_threshold_no_incident(self):
        """threshold-1 (19) failed logins within window → NO incident."""
        threshold = settings.ssh_brute_force_min_attempts
        events = make_failed_ssh_burst(
            "203.0.113.10",
            count=threshold - 1,
            interval_seconds=2.0,
        )
        incidents = self.det.detect(events)
        assert incidents == [], (
            f"Expected 0 incidents for {threshold - 1} attempts (threshold={threshold})"
        )

    # --- At threshold ---

    def test_exactly_at_threshold_detects_incident(self):
        """Exactly threshold (20) failed logins within window → 1 incident."""
        threshold = settings.ssh_brute_force_min_attempts
        events = make_failed_ssh_burst(
            "203.0.113.10",
            count=threshold,
            interval_seconds=2.0,   # 19*2 = 38s < 120s window
        )
        incidents = self.det.detect(events)
        assert len(incidents) == 1
        assert incidents[0].attack_type == "SSH_BRUTE_FORCE"
        assert incidents[0].event_count == threshold

    # --- Above threshold ---

    def test_large_burst_detects_one_incident(self):
        """30 failed logins in one tight burst → exactly 1 incident (no double-count)."""
        events = make_failed_ssh_burst("203.0.113.10", count=30, interval_seconds=2.0)
        incidents = self.det.detect(events)
        assert len(incidents) == 1
        assert incidents[0].event_count == 30

    # --- Outside window ---

    def test_spread_over_many_windows_no_incident(self):
        """
        20 failed logins but spaced 30 seconds apart.
        Max window = 120s → at most 5 events per window (< threshold of 20).
        """
        events = make_failed_ssh_burst(
            "203.0.113.10",
            count=20,
            interval_seconds=30.0,  # 19*30 = 570s total span
        )
        incidents = self.det.detect(events)
        assert incidents == [], (
            "Events spread over 570s should not trigger 120s window threshold"
        )

    # --- Multiple source IPs ---

    def test_two_attackers_two_incidents(self):
        """Two distinct attacker IPs → two independent incidents."""
        burst_a = make_failed_ssh_burst("1.1.1.1", count=25, interval_seconds=2.0)
        burst_b = make_failed_ssh_burst("2.2.2.2", count=25, interval_seconds=2.0)
        incidents = self.det.detect(burst_a + burst_b)
        assert len(incidents) == 2
        ips = {i.source_ip for i in incidents}
        assert ips == {"1.1.1.1", "2.2.2.2"}

    def test_different_ips_dont_combine(self):
        """10 failed logins from IP-A and 10 from IP-B should NOT merge."""
        threshold = settings.ssh_brute_force_min_attempts  # 20
        half = threshold // 2
        burst_a = make_failed_ssh_burst("1.1.1.1", count=half, interval_seconds=2.0)
        burst_b = make_failed_ssh_burst("2.2.2.2", count=half, interval_seconds=2.0)
        incidents = self.det.detect(burst_a + burst_b)
        assert incidents == []

    # --- Mixed events ---

    def test_mixed_normal_and_attack_only_attack_flagged(self):
        """Normal SSH logins + brute-force burst → only brute-force detected."""
        normal = [
            make_ssh_event(event_type=EventType.LOGIN_SUCCESS, source_ip="192.0.2.10")
            for _ in range(50)
        ]
        attack = make_failed_ssh_burst("203.0.113.10", count=25, interval_seconds=2.0)
        incidents = self.det.detect(normal + attack)
        assert len(incidents) == 1
        assert incidents[0].source_ip == "203.0.113.10"

    def test_ignores_firewall_events(self):
        """Firewall events with high port activity must not trigger SSH brute-force."""
        fw_events = [make_fw_event(source_ip="203.0.113.10") for _ in range(50)]
        assert self.det.detect(fw_events) == []

    # --- Incident fields ---

    def test_incident_has_all_required_fields(self):
        events = make_failed_ssh_burst("203.0.113.10", count=25, interval_seconds=2.0)
        inc = self.det.detect(events)[0]
        assert inc.attack_id is not None
        assert inc.attack_type == "SSH_BRUTE_FORCE"
        assert inc.source_ip == "203.0.113.10"
        assert inc.target_ip == "10.0.0.1"
        assert inc.start_time is not None
        assert inc.end_time is not None
        assert inc.event_count >= 20
        assert inc.severity == Severity.HIGH
        assert 0.0 < inc.confidence <= 1.0
        assert inc.explanation is not None
        assert len(inc.explanation) > 20

    def test_explanation_contains_key_details(self):
        events = make_failed_ssh_burst("203.0.113.10", count=25, interval_seconds=2.0)
        inc = self.det.detect(events)[0]
        expl = inc.explanation
        assert "203.0.113.10" in expl
        assert "SSH" in expl
        assert "25" in expl or "brute" in expl.lower()

    def test_confidence_at_threshold_is_one(self):
        threshold = settings.ssh_brute_force_min_attempts
        events = make_failed_ssh_burst("203.0.113.10", count=threshold, interval_seconds=2.0)
        inc = self.det.detect(events)[0]
        assert inc.confidence == pytest.approx(1.0)

    def test_confidence_capped_at_one(self):
        """Much larger bursts should not exceed confidence of 1.0."""
        events = make_failed_ssh_burst("203.0.113.10", count=100, interval_seconds=1.0)
        inc = self.det.detect(events)[0]
        assert inc.confidence <= 1.0

    def test_start_time_before_end_time(self):
        events = make_failed_ssh_burst("203.0.113.10", count=25, interval_seconds=2.0)
        inc = self.det.detect(events)[0]
        assert inc.start_time <= inc.end_time  # type: ignore[operator]

    # --- Events without timestamps ---

    def test_events_without_timestamps_ignored(self):
        """Events with None timestamp must be skipped safely."""
        events = [
            LogEventRead(
                id=str(uuid.uuid4()),
                event_type=EventType.LOGIN_FAILED,
                log_source=LogSource.SSH,
                source_ip="203.0.113.10",
                severity=Severity.MEDIUM,
                timestamp=None,  # no timestamp
            )
            for _ in range(30)
        ]
        incidents = self.det.detect(events)
        assert incidents == []

    # --- Two separate bursts from same IP ---

    def test_two_separate_bursts_same_ip_two_incidents(self):
        """
        Two brute-force bursts from the same IP separated by a large gap
        should produce two separate incidents.
        """
        threshold = settings.ssh_brute_force_min_attempts
        burst1 = make_failed_ssh_burst(
            "203.0.113.10", count=threshold, interval_seconds=2.0,
            base_time=_BASE_TIME,
        )
        burst2 = make_failed_ssh_burst(
            "203.0.113.10", count=threshold, interval_seconds=2.0,
            base_time=_BASE_TIME + timedelta(hours=1),  # well outside window
        )
        incidents = self.det.detect(burst1 + burst2)
        assert len(incidents) == 2


# ===========================================================================
# Port Scan Detector Tests
# ===========================================================================

class TestPortScanDetector:
    """
    Tests for PortScanDetector.

    Threshold defaults: 10 distinct ports / 60 seconds.
    """

    @pytest.fixture(autouse=True)
    def detector(self):
        self.det = PortScanDetector()

    # --- Zero / empty ---

    def test_empty_events(self):
        assert self.det.detect([]) == []

    def test_no_firewall_events(self):
        """SSH and web events have no destination_port → detector ignores them."""
        events = [make_ssh_event() for _ in range(50)]
        assert self.det.detect(events) == []

    # --- Normal firewall activity ---

    def test_normal_firewall_traffic_no_incident(self):
        """5 different ports from one IP — well below threshold of 10."""
        events = make_port_scan_events("1.2.3.4", ports=list(range(80, 85)))
        assert self.det.detect(events) == []

    def test_repeated_same_port_no_incident(self):
        """
        Same port hit 50 times from one IP → only 1 DISTINCT port.
        Must NOT trigger port-scan alert (threshold is DISTINCT ports).
        """
        events = [
            make_fw_event(
                source_ip="203.0.113.20",
                destination_port=80,
                timestamp=_BASE_TIME + timedelta(seconds=i),
            )
            for i in range(50)
        ]
        assert self.det.detect(events) == []

    # --- Below threshold boundary ---

    def test_one_below_threshold_no_incident(self):
        """threshold-1 (9) distinct ports within window → NO incident."""
        threshold = settings.port_scan_min_distinct_ports
        events = make_port_scan_events(
            "203.0.113.20",
            ports=list(range(1000, 1000 + threshold - 1)),
            interval_seconds=1.0,
        )
        incidents = self.det.detect(events)
        assert incidents == [], (
            f"Expected 0 incidents for {threshold - 1} ports (threshold={threshold})"
        )

    # --- At threshold ---

    def test_exactly_at_threshold_detects_incident(self):
        """Exactly threshold (10) distinct ports within window → 1 incident."""
        threshold = settings.port_scan_min_distinct_ports
        events = make_port_scan_events(
            "203.0.113.20",
            ports=list(range(1000, 1000 + threshold)),
            interval_seconds=1.0,  # 9s total < 60s window
        )
        incidents = self.det.detect(events)
        assert len(incidents) == 1
        assert incidents[0].attack_type == "PORT_SCAN"

    # --- Outside window ---

    def test_ports_spread_outside_window_no_incident(self):
        """
        10 distinct ports but each spaced 15s apart.
        9*15=135s total span → no 60s window can contain all 10 ports.
        At most 60/15+1 = 5 ports fit in any window → below threshold.
        """
        events = make_port_scan_events(
            "203.0.113.20",
            ports=list(range(1000, 1010)),
            interval_seconds=15.0,
        )
        assert self.det.detect(events) == []

    # --- Large scan ---

    def test_large_scan_detects_one_incident(self):
        """150 distinct ports in 30s → 1 incident (no double-counting)."""
        events = make_port_scan_events(
            "203.0.113.20",
            ports=list(range(1, 151)),
            interval_seconds=0.2,  # 149*0.2 = ~30s total
        )
        incidents = self.det.detect(events)
        assert len(incidents) == 1

    # --- Multiple IPs ---

    def test_two_scanners_two_incidents(self):
        """Two different IPs scanning → two separate incidents."""
        scan_a = make_port_scan_events("1.1.1.1", ports=list(range(100, 115)), interval_seconds=1.0)
        scan_b = make_port_scan_events("2.2.2.2", ports=list(range(200, 215)), interval_seconds=1.0)
        incidents = self.det.detect(scan_a + scan_b)
        assert len(incidents) == 2

    def test_different_ips_ports_dont_merge(self):
        """5 ports from IP-A and 5 ports from IP-B must not combine (5+5 = 10)."""
        threshold = settings.port_scan_min_distinct_ports
        half = threshold // 2
        ev_a = make_port_scan_events("1.1.1.1", ports=list(range(100, 100 + half)), interval_seconds=1.0)
        ev_b = make_port_scan_events("2.2.2.2", ports=list(range(200, 200 + half)), interval_seconds=1.0)
        incidents = self.det.detect(ev_a + ev_b)
        assert incidents == []

    # --- Mixed traffic ---

    def test_mixed_normal_and_scan_only_scan_flagged(self):
        """Normal low-volume firewall events + a port scan → only scan detected."""
        normal = [
            make_fw_event(source_ip="192.0.2.10", destination_port=p)
            for p in [80, 443, 22]
        ]
        scan = make_port_scan_events(
            "203.0.113.20",
            ports=list(range(1000, 1015)),
            interval_seconds=0.5,
        )
        incidents = self.det.detect(normal + scan)
        assert len(incidents) == 1
        assert incidents[0].source_ip == "203.0.113.20"

    def test_ssh_brute_force_events_ignored(self):
        """SSH LOGIN_FAILED events have no destination_port → port scan ignores them."""
        burst = make_failed_ssh_burst("203.0.113.10", count=50, interval_seconds=1.0)
        assert self.det.detect(burst) == []

    # --- Incident fields ---

    def test_incident_has_all_required_fields(self):
        events = make_port_scan_events(
            "203.0.113.20",
            ports=list(range(1000, 1020)),
            interval_seconds=0.5,
        )
        inc = self.det.detect(events)[0]
        assert inc.attack_id is not None
        assert inc.attack_type == "PORT_SCAN"
        assert inc.source_ip == "203.0.113.20"
        assert inc.target_ip is not None
        assert inc.start_time is not None
        assert inc.end_time is not None
        assert inc.event_count > 0
        assert inc.severity == Severity.HIGH
        assert 0.0 < inc.confidence <= 1.0
        assert inc.explanation is not None

    def test_explanation_mentions_ports(self):
        events = make_port_scan_events(
            "203.0.113.20",
            ports=list(range(1000, 1015)),
            interval_seconds=0.5,
        )
        inc = self.det.detect(events)[0]
        assert "203.0.113.20" in inc.explanation
        assert "port" in inc.explanation.lower()

    def test_confidence_at_threshold_is_one(self):
        threshold = settings.port_scan_min_distinct_ports
        events = make_port_scan_events(
            "203.0.113.20",
            ports=list(range(1000, 1000 + threshold)),
            interval_seconds=1.0,
        )
        inc = self.det.detect(events)[0]
        assert inc.confidence == pytest.approx(1.0)

    def test_confidence_above_threshold_capped(self):
        events = make_port_scan_events(
            "203.0.113.20",
            ports=list(range(1000, 1100)),
            interval_seconds=0.1,
        )
        inc = self.det.detect(events)[0]
        assert inc.confidence <= 1.0


# ===========================================================================
# Web Attack Detector Tests
# ===========================================================================

class TestWebAttackDetector:
    """
    Tests for WebAttackDetector.

    Default: any matching request (min_events=1) triggers an alert.
    """

    @pytest.fixture(autouse=True)
    def detector(self):
        self.det = WebAttackDetector()

    # --- Zero / empty ---

    def test_empty_events(self):
        assert self.det.detect([]) == []

    def test_no_web_events(self):
        """Only SSH/firewall events → web detector stays silent."""
        events = [make_ssh_event(), make_fw_event()]
        assert self.det.detect(events) == []

    # --- Normal web traffic ---

    def test_normal_requests_no_incident(self):
        """Clean GET requests to ordinary paths → no alerts."""
        messages = [
            "GET /index.html -> 200",
            "GET /about -> 200",
            "POST /login -> 302",
            "GET /static/css/main.css -> 200",
            "GET /favicon.ico -> 200",
        ]
        events = [make_web_event(message=m) for m in messages]
        assert self.det.detect(events) == []

    def test_404_response_no_incident(self):
        """A 404 to a normal path is not suspicious."""
        event = make_web_event(message="GET /missing.html -> 404")
        assert self.det.detect([event]) == []

    # --- Individual attack signatures ---

    @pytest.mark.parametrize("message,pattern_name", [
        ("GET /../../../etc/passwd -> 403",          "path traversal"),
        ("GET /admin?file=/etc/passwd -> 200",       "/etc/passwd"),
        ("GET /search?q=1' UNION SELECT * -> 200",   "UNION SELECT"),
        ("GET /page?name=<script>alert(1)</script>", "XSS script tag"),
        ("GET /data?id=1 OR 1=1 -> 200",             "SQL tautology"),
        ("GET /shell?cmd=eval(os.system) -> 200",    "eval("),
        ("GET /exec?cmd=exec(whoami) -> 200",        "exec("),
        ("GET /admin?file=/etc/shadow -> 200",       "/etc/shadow"),
        ("GET /page?x=javascript:alert(1) -> 200",  "javascript:"),
        ("GET /download?file=..\\..\\etc\\shadow",   "Windows traversal"),
    ])
    def test_attack_signature_detected(self, message, pattern_name):
        event = make_web_event(
            source_ip="203.0.113.30",
            message=message,
            event_type=EventType.HTTP_ERROR,
        )
        incidents = self.det.detect([event])
        assert len(incidents) == 1, (
            f"Pattern '{pattern_name}' in message '{message}' should trigger incident"
        )
        assert incidents[0].attack_type == "SUSPICIOUS_WEB_REQUEST"

    # --- Grouping by source IP ---

    def test_multiple_attacks_same_ip_one_incident(self):
        """Multiple suspicious requests from the same IP → ONE incident (event_count > 1)."""
        events = [
            make_web_event(source_ip="203.0.113.30", message="GET /../../../etc/passwd -> 403"),
            make_web_event(source_ip="203.0.113.30", message="GET /search?q=1' UNION SELECT -> 200"),
            make_web_event(source_ip="203.0.113.30", message="GET /<script>alert(1)</script> -> 200"),
        ]
        incidents = self.det.detect(events)
        assert len(incidents) == 1
        assert incidents[0].event_count == 3
        assert incidents[0].source_ip == "203.0.113.30"

    def test_two_attackers_two_incidents(self):
        """Two different attacker IPs → two separate incidents."""
        events = [
            make_web_event(source_ip="1.1.1.1", message="GET /../../../etc/passwd -> 403"),
            make_web_event(source_ip="2.2.2.2", message="GET /search?UNION SELECT -> 200"),
        ]
        incidents = self.det.detect(events)
        assert len(incidents) == 2
        ips = {i.source_ip for i in incidents}
        assert ips == {"1.1.1.1", "2.2.2.2"}

    # --- Mixed normal + malicious ---

    def test_mixed_only_malicious_flagged(self):
        """Normal web traffic + malicious requests → only malicious IPs get incidents."""
        normal = [
            make_web_event(source_ip="192.0.2.10", message="GET /index.html -> 200"),
            make_web_event(source_ip="192.0.2.11", message="POST /login -> 302"),
            make_web_event(source_ip="192.0.2.12", message="GET /products -> 200"),
        ]
        malicious = [
            make_web_event(source_ip="203.0.113.30", message="GET /../../../etc/passwd -> 403"),
        ]
        incidents = self.det.detect(normal + malicious)
        assert len(incidents) == 1
        assert incidents[0].source_ip == "203.0.113.30"
        # None of the normal IPs are flagged
        incident_ips = {i.source_ip for i in incidents}
        for normal_ip in ["192.0.2.10", "192.0.2.11", "192.0.2.12"]:
            assert normal_ip not in incident_ips

    # --- No false positives from similar-but-safe patterns ---

    def test_no_false_positive_on_password_in_url(self):
        """A URL containing 'password' (but not /etc/passwd) must NOT trigger."""
        event = make_web_event(message="POST /change-password -> 200")
        # 'password' is NOT in the signature list — only '/etc/passwd' is
        incidents = self.det.detect([event])
        assert incidents == []

    def test_no_false_positive_on_select_keyword(self):
        """SELECT alone (without UNION) must NOT trigger."""
        event = make_web_event(message="GET /products?sort=SELECT -> 200")
        incidents = self.det.detect([event])
        assert incidents == []

    # --- Incident fields ---

    def test_incident_has_all_required_fields(self):
        event = make_web_event(
            source_ip="203.0.113.30",
            destination_ip="10.0.0.1",
            message="GET /../../../etc/passwd -> 403",
            timestamp=_BASE_TIME,
        )
        inc = self.det.detect([event])[0]
        assert inc.attack_id is not None
        assert inc.attack_type == "SUSPICIOUS_WEB_REQUEST"
        assert inc.source_ip == "203.0.113.30"
        assert inc.target_ip == "10.0.0.1"
        assert inc.event_count == 1
        assert inc.severity == Severity.HIGH
        assert 0.0 < inc.confidence <= 1.0
        assert inc.explanation is not None

    def test_explanation_mentions_pattern_and_ip(self):
        event = make_web_event(
            source_ip="203.0.113.30",
            message="GET /search?q=1' UNION SELECT * -> 200",
        )
        inc = self.det.detect([event])[0]
        assert "203.0.113.30" in inc.explanation
        assert "UNION SELECT" in inc.explanation

    def test_confidence_increases_with_more_attacks(self):
        """More suspicious requests from the same IP → higher confidence."""
        single_event = [
            make_web_event(source_ip="1.1.1.1", message="GET /../../../etc/passwd -> 403"),
        ]
        many_events = [
            make_web_event(source_ip="2.2.2.2", message=f"GET /../../../etc/passwd?x={i} -> 403")
            for i in range(10)
        ]
        inc_single = self.det.detect(single_event)[0]
        inc_many   = self.det.detect(many_events)[0]
        assert inc_many.confidence >= inc_single.confidence

    def test_confidence_capped_at_one(self):
        events = [
            make_web_event(source_ip="1.1.1.1", message="GET /../../../etc/passwd -> 403")
            for _ in range(100)
        ]
        inc = self.det.detect(events)[0]
        assert inc.confidence <= 1.0

    # --- Events without messages ---

    def test_events_with_none_message_ignored(self):
        event = LogEventRead(
            id=str(uuid.uuid4()),
            event_type=EventType.HTTP_ERROR,
            log_source=LogSource.WEBSERVER,
            source_ip="1.2.3.4",
            severity=Severity.MEDIUM,
            message=None,
        )
        assert self.det.detect([event]) == []

    def test_events_with_empty_message_ignored(self):
        event = make_web_event(source_ip="1.2.3.4", message="   ")
        assert self.det.detect([event]) == []

    # --- Security: no execution of content ---

    def test_no_execution_of_malicious_message(self):
        """
        The detector must only perform substring matching.
        Payloads like eval() in the message must NOT be executed.
        """
        malicious_messages = [
            "GET /page?x=eval(open('/etc/passwd').read()) -> 200",
            "GET /shell?cmd=exec('import os; os.system(\"rm -rf /\")') -> 403",
            "GET /x?y=__import__('subprocess').call(['whoami']) -> 500",
        ]
        for msg in malicious_messages:
            event = make_web_event(source_ip="1.2.3.4", message=msg)
            # Must not raise — and must not actually execute anything
            incidents = self.det.detect([event])
            assert isinstance(incidents, list)  # only check it ran safely


# ===========================================================================
# Detection Engine Tests
# ===========================================================================

class TestDetectionEngine:
    """Tests for the DetectionEngine orchestrator."""

    @pytest.fixture(autouse=True)
    def engine(self):
        self.engine = DetectionEngine()

    # --- Basic operation ---

    def test_empty_events(self):
        assert self.engine.run([]) == []

    def test_engine_has_three_detectors(self):
        names = self.engine.detector_names()
        assert "SSH_BRUTE_FORCE" in names
        assert "PORT_SCAN" in names
        assert "SUSPICIOUS_WEB_REQUEST" in names

    def test_normal_only_events_no_incidents(self):
        normal = (
            [make_ssh_event(event_type=EventType.LOGIN_SUCCESS) for _ in range(20)]
            + [make_fw_event(destination_port=p) for p in [80, 443, 22]]
            + [make_web_event(message="GET /index.html -> 200") for _ in range(20)]
        )
        incidents = self.engine.run(normal)
        assert incidents == []

    # --- Individual detectors fire correctly ---

    def test_ssh_brute_force_detected(self):
        events = make_failed_ssh_burst("203.0.113.10", count=25, interval_seconds=2.0)
        incidents = self.engine.run(events)
        types = [i.attack_type for i in incidents]
        assert "SSH_BRUTE_FORCE" in types

    def test_port_scan_detected(self):
        events = make_port_scan_events(
            "203.0.113.20",
            ports=list(range(1000, 1020)),
            interval_seconds=0.5,
        )
        incidents = self.engine.run(events)
        types = [i.attack_type for i in incidents]
        assert "PORT_SCAN" in types

    def test_web_attack_detected(self):
        events = [
            make_web_event(
                source_ip="203.0.113.30",
                message="GET /../../../etc/passwd -> 403",
            )
        ]
        incidents = self.engine.run(events)
        types = [i.attack_type for i in incidents]
        assert "SUSPICIOUS_WEB_REQUEST" in types

    # --- Mixed multi-attack scenario ---

    def test_all_three_attacks_in_mixed_dataset(self):
        """
        A realistic mixed log with all three attack types.
        The engine must detect all three without false positives on normals.
        """
        # Normal traffic
        normal_ssh = [
            make_ssh_event(event_type=EventType.LOGIN_SUCCESS, source_ip="192.0.2.10")
            for _ in range(30)
        ]
        normal_fw = [
            make_fw_event(source_ip="192.0.2.11", destination_port=p)
            for p in [80, 443, 22, 8080]
        ]
        normal_web = [
            make_web_event(source_ip="192.0.2.12", message="GET /page -> 200")
            for _ in range(20)
        ]

        # Attacks
        ssh_burst = make_failed_ssh_burst("203.0.113.10", count=25, interval_seconds=2.0)
        port_scan = make_port_scan_events(
            "203.0.113.20",
            ports=list(range(1000, 1015)),
            interval_seconds=0.5,
        )
        web_attack = [
            make_web_event(
                source_ip="203.0.113.30",
                message=f"GET /../../../etc/passwd?x={i} -> 403",
            )
            for i in range(3)
        ]

        all_events = (
            normal_ssh + normal_fw + normal_web
            + ssh_burst + port_scan + web_attack
        )

        incidents = self.engine.run(all_events)
        attack_types = {i.attack_type for i in incidents}
        assert "SSH_BRUTE_FORCE" in attack_types
        assert "PORT_SCAN" in attack_types
        assert "SUSPICIOUS_WEB_REQUEST" in attack_types

        # Normal IPs must not appear in incidents
        incident_ips = {i.source_ip for i in incidents}
        for safe_ip in ["192.0.2.10", "192.0.2.11", "192.0.2.12"]:
            assert safe_ip not in incident_ips, (
                f"Normal IP {safe_ip} was incorrectly flagged as an attacker"
            )

    # --- Error isolation ---

    def test_broken_detector_does_not_crash_engine(self):
        """A detector that raises an exception must not prevent other detectors."""
        from detection.base_detector import BaseDetector

        class BrokenDetector(BaseDetector):
            detector_name = "BROKEN"
            def detect(self, events):
                raise RuntimeError("Simulated detector failure")

        engine = DetectionEngine(detectors=[
            BrokenDetector(),
            WebAttackDetector(),  # should still run
        ])
        events = [
            make_web_event(source_ip="1.2.3.4", message="GET /../../../etc/passwd -> 403")
        ]
        # Must not raise — returns incidents from WebAttackDetector only
        incidents = engine.run(events)
        assert len(incidents) == 1
        assert incidents[0].attack_type == "SUSPICIOUS_WEB_REQUEST"

    # --- Custom detector registration ---

    def test_register_additional_detector(self):
        """Detectors can be added at runtime via engine.register()."""
        engine = DetectionEngine(detectors=[])
        engine.register(SSHBruteForceDetector())
        assert "SSH_BRUTE_FORCE" in engine.detector_names()

    def test_empty_engine_returns_no_incidents(self):
        """An engine with no detectors should return an empty list."""
        engine = DetectionEngine(detectors=[])
        events = make_failed_ssh_burst("1.1.1.1", count=50, interval_seconds=1.0)
        assert engine.run(events) == []

    # --- All incidents are valid AttackIncidentCreate ---

    def test_all_results_are_correct_type(self):
        events = (
            make_failed_ssh_burst("203.0.113.10", count=25, interval_seconds=2.0)
            + make_port_scan_events("203.0.113.20", ports=list(range(100, 115)), interval_seconds=0.5)
            + [make_web_event(source_ip="203.0.113.30", message="GET /../../../etc/passwd -> 403")]
        )
        incidents = self.engine.run(events)
        for inc in incidents:
            assert isinstance(inc, AttackIncidentCreate)
            assert inc.attack_id is not None
            assert inc.event_count > 0
            assert inc.severity in {Severity.LOW, Severity.MEDIUM, Severity.HIGH, Severity.CRITICAL}


# ===========================================================================
# End-to-End: Parser → Normalizer → Feature → Detection pipeline
# ===========================================================================

class TestEndToEndDetection:
    """
    Full pipeline test: real log lines → parse → normalize → detect.
    Demonstrates the complete Part 1 data flow.
    """

    def _parse_and_normalize(self, parser_cls, lines: list[str]) -> list[LogEventRead]:
        """Helper: parse raw lines → normalize → convert to LogEventRead."""
        from preprocessing.normalizer import normalize
        from database.crud import normalized_to_create
        from backend.schemas.schemas import LogEventRead

        parser = parser_cls()
        events = []
        for line in lines:
            raw = parser.parse_line(line)
            if raw is None:
                continue
            norm = normalize(raw)
            create = normalized_to_create(norm)
            # Convert LogEventCreate → LogEventRead (simulate DB round-trip)
            events.append(LogEventRead(**create.model_dump()))
        return events

    def test_ssh_brute_force_from_real_logs(self):
        """
        Parse real syslog lines containing a brute-force attack pattern
        and verify the detector fires.
        """
        from preprocessing.parsers.ssh_parser import SSHParser

        attacker_ip = "203.0.113.10"
        server = "prod-server-01"
        threshold = settings.ssh_brute_force_min_attempts  # 20

        base_time = datetime(2024, 9, 23, 10, 0, 0, tzinfo=timezone.utc)
        lines = []
        # Add threshold+5 failed logins within a tight time window
        for i in range(threshold + 5):
            ts_offset = i * 3  # 3 seconds apart → 75s total < 120s window
            ts = base_time + timedelta(seconds=ts_offset)
            month_day = ts.strftime("%b %d")
            hms = ts.strftime("%H:%M:%S")
            pid = 10000 + i
            port = 50000 + i
            lines.append(
                f"{month_day} {hms} {server} sshd[{pid}]: "
                f"Failed password for root from {attacker_ip} port {port} ssh2"
            )

        events = self._parse_and_normalize(SSHParser, lines)
        assert len(events) >= threshold, "All lines should parse successfully"

        engine = DetectionEngine()
        incidents = engine.run(events)

        brute_force = [i for i in incidents if i.attack_type == "SSH_BRUTE_FORCE"]
        assert len(brute_force) >= 1
        assert brute_force[0].source_ip == attacker_ip

    def test_web_attack_from_real_logs(self):
        """Parse real Apache access log lines with attack patterns and verify detection."""
        from preprocessing.parsers.web_parser import WebServerParser

        lines = [
            # Normal traffic
            '192.0.2.10 - - [23/Sep/2024:10:00:00 +0000] "GET /index.html HTTP/1.1" 200 2326 "-" "Mozilla/5.0"',
            '192.0.2.11 - - [23/Sep/2024:10:00:01 +0000] "GET /about HTTP/1.1" 200 1024 "-" "Mozilla/5.0"',
            # Attack traffic
            '203.0.113.30 - - [23/Sep/2024:10:01:00 +0000] "GET /../../../etc/passwd HTTP/1.1" 403 128 "-" "sqlmap"',
            '203.0.113.30 - - [23/Sep/2024:10:01:01 +0000] "GET /search?q=1\' UNION SELECT * HTTP/1.1" 200 512 "-" "sqlmap"',
        ]
        events = self._parse_and_normalize(WebServerParser, lines)
        engine = DetectionEngine()
        incidents = engine.run(events)

        web_attacks = [i for i in incidents if i.attack_type == "SUSPICIOUS_WEB_REQUEST"]
        assert len(web_attacks) >= 1
        attacker_incident = next(i for i in web_attacks if i.source_ip == "203.0.113.30")
        assert attacker_incident.event_count >= 2
        # Normal IPs not flagged
        normal_ips = {i.source_ip for i in incidents}
        assert "192.0.2.10" not in normal_ips
        assert "192.0.2.11" not in normal_ips
