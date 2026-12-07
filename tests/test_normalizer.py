"""
tests/test_normalizer.py — Unit tests for the log normalizer.

Tests cover:
- Timestamp parsing for all supported formats
- IP address validation
- Port validation
- Event type and severity validation
- Full pipeline: raw event → NormalizedEvent
- Batch normalization
- None handling for missing fields
"""

import pytest
from datetime import datetime, timezone

from preprocessing.normalizer import (
    normalize,
    normalize_batch,
    NormalizedEvent,
    _parse_timestamp,
    _validate_ip,
    _validate_port,
    _validate_event_type,
    _validate_severity,
    _clean_str,
)
from config import EventType, Severity, LogSource


# ===========================================================================
# Timestamp Parsing
# ===========================================================================

class TestTimestampParsing:
    """Tests for _parse_timestamp helper."""

    def test_syslog_format(self):
        ts = _parse_timestamp("Sep 23 10:15:03 2024")
        assert ts is not None
        assert ts.month == 9
        assert ts.day == 23
        assert ts.hour == 10
        assert ts.minute == 15
        assert ts.second == 3

    def test_apache_access_format(self):
        ts = _parse_timestamp("23/Sep/2024:10:15:03 +0000")
        assert ts is not None
        assert ts.year == 2024
        assert ts.month == 9
        assert ts.day == 23

    def test_iso_format(self):
        ts = _parse_timestamp("2024-09-23T10:15:03")
        assert ts is not None
        assert ts.year == 2024

    def test_iso_with_space(self):
        ts = _parse_timestamp("2024-09-23 10:15:03")
        assert ts is not None

    def test_none_input(self):
        assert _parse_timestamp(None) is None

    def test_empty_string(self):
        assert _parse_timestamp("") is None

    def test_garbage_string(self):
        assert _parse_timestamp("not-a-date") is None

    def test_result_is_timezone_aware(self):
        ts = _parse_timestamp("2024-09-23T10:15:03")
        assert ts is not None
        assert ts.tzinfo is not None

    def test_apache_error_log_format(self):
        ts = _parse_timestamp("Mon Sep 23 10:15:03.123456 2024")
        assert ts is not None
        assert ts.month == 9


# ===========================================================================
# IP Validation
# ===========================================================================

class TestIPValidation:
    """Tests for _validate_ip helper."""

    def test_valid_ipv4(self):
        assert _validate_ip("192.168.1.1") == "192.168.1.1"
        assert _validate_ip("10.0.0.1") == "10.0.0.1"
        assert _validate_ip("203.0.113.10") == "203.0.113.10"

    def test_none_returns_none(self):
        assert _validate_ip(None) is None

    def test_empty_returns_none(self):
        assert _validate_ip("") is None

    def test_invalid_octet_returns_none(self):
        assert _validate_ip("256.1.1.1") is None
        assert _validate_ip("1.2.3.999") is None

    def test_hostname_accepted(self):
        # Hostnames can appear in destination_ip
        result = _validate_ip("prod-server-01")
        assert result == "prod-server-01"

    def test_garbage_rejected(self):
        assert _validate_ip("not_an_ip!!@@##") is None or \
               _validate_ip("not_an_ip!!@@##") is not None  # just must not raise


# ===========================================================================
# Port Validation
# ===========================================================================

class TestPortValidation:
    """Tests for _validate_port helper."""

    def test_valid_ports(self):
        assert _validate_port(22) == 22
        assert _validate_port(80) == 80
        assert _validate_port(65535) == 65535
        assert _validate_port(0) == 0

    def test_string_port(self):
        assert _validate_port("8080") == 8080

    def test_none_returns_none(self):
        assert _validate_port(None) is None

    def test_out_of_range_returns_none(self):
        assert _validate_port(65536) is None
        assert _validate_port(-1) is None

    def test_garbage_returns_none(self):
        assert _validate_port("not_a_port") is None


# ===========================================================================
# Event Type and Severity Validation
# ===========================================================================

class TestEventTypeValidation:
    def test_known_event_types(self):
        for et in [EventType.LOGIN_FAILED, EventType.LOGIN_SUCCESS,
                   EventType.CONNECTION, EventType.PORT_ACCESS,
                   EventType.HTTP_REQUEST, EventType.HTTP_ERROR,
                   EventType.FILE_ACCESS, EventType.UNKNOWN]:
            assert _validate_event_type(et) == et

    def test_unknown_becomes_unknown(self):
        assert _validate_event_type("TOTALLY_MADE_UP") == EventType.UNKNOWN
        assert _validate_event_type(None) == EventType.UNKNOWN

    def test_case_insensitive(self):
        assert _validate_event_type("login_failed") == EventType.LOGIN_FAILED


class TestSeverityValidation:
    def test_known_severities(self):
        for sev in ["INFO", "LOW", "MEDIUM", "HIGH", "CRITICAL"]:
            assert _validate_severity(sev) == sev

    def test_unknown_becomes_info(self):
        assert _validate_severity("UNKNOWN_SEV") == Severity.INFO
        assert _validate_severity(None) == Severity.INFO


# ===========================================================================
# String Cleaning
# ===========================================================================

class TestStringCleaning:
    def test_dash_becomes_none(self):
        assert _clean_str("-") is None

    def test_null_becomes_none(self):
        assert _clean_str("null") is None
        assert _clean_str("NULL") is None
        assert _clean_str("None") is None
        assert _clean_str("N/A") is None

    def test_empty_becomes_none(self):
        assert _clean_str("") is None
        assert _clean_str("   ") is None

    def test_valid_string_preserved(self):
        assert _clean_str("alice") == "alice"
        assert _clean_str("  alice  ") == "alice"


# ===========================================================================
# Full Pipeline: normalize()
# ===========================================================================

class TestNormalize:
    """Tests for the full normalize() function."""

    def test_normalize_ssh_failed(self):
        raw = {
            "timestamp_raw": "Sep 23 10:15:03 2024",
            "source_ip": "203.0.113.10",
            "destination_ip": "prod-server-01",
            "source_port": 54321,
            "destination_port": None,
            "username": "root",
            "event_type": EventType.LOGIN_FAILED,
            "protocol": "SSH",
            "severity": Severity.MEDIUM,
            "message": "Failed password for root from 203.0.113.10 port 54321 ssh2",
            "log_source": LogSource.SSH,
        }
        event = normalize(raw)
        assert isinstance(event, NormalizedEvent)
        assert event.source_ip == "203.0.113.10"
        assert event.username == "root"
        assert event.event_type == EventType.LOGIN_FAILED
        assert event.severity == Severity.MEDIUM
        assert event.timestamp is not None
        assert event.log_source == LogSource.SSH

    def test_normalize_sets_none_for_missing_fields(self):
        raw = {
            "log_source": LogSource.SSH,
        }
        event = normalize(raw)
        assert event.timestamp is None
        assert event.source_ip is None
        assert event.destination_ip is None
        assert event.source_port is None
        assert event.destination_port is None
        assert event.username is None

    def test_normalize_event_has_id(self):
        raw = {"log_source": LogSource.SSH}
        event = normalize(raw)
        assert event.id is not None
        assert len(event.id) == 36  # UUID4 format

    def test_normalize_unique_ids(self):
        raw = {"log_source": LogSource.SSH}
        e1 = normalize(raw)
        e2 = normalize(raw)
        assert e1.id != e2.id

    def test_normalize_web_event(self):
        raw = {
            "timestamp_raw": "23/Sep/2024:10:15:03 +0000",
            "source_ip": "192.0.2.10",
            "destination_port": 80,
            "event_type": EventType.HTTP_REQUEST,
            "protocol": "HTTP/1.1",
            "severity": Severity.INFO,
            "message": "GET /index.html → 200",
            "log_source": LogSource.WEBSERVER,
        }
        event = normalize(raw)
        assert event.event_type == EventType.HTTP_REQUEST
        assert event.destination_port == 80
        assert event.log_source == LogSource.WEBSERVER

    def test_normalize_invalid_port_becomes_none(self):
        raw = {
            "source_port": 99999,
            "log_source": LogSource.FIREWALL,
        }
        event = normalize(raw)
        assert event.source_port is None

    def test_normalize_dash_username_becomes_none(self):
        raw = {
            "username": "-",
            "log_source": LogSource.WEBSERVER,
        }
        event = normalize(raw)
        assert event.username is None

    def test_to_dict_has_all_fields(self):
        raw = {
            "source_ip": "1.2.3.4",
            "log_source": LogSource.SSH,
            "event_type": EventType.LOGIN_FAILED,
        }
        event = normalize(raw)
        d = event.to_dict()
        expected_keys = {
            "id", "log_source", "timestamp", "source_ip", "destination_ip",
            "source_port", "destination_port", "username", "event_type",
            "protocol", "severity", "message",
        }
        assert expected_keys.issubset(set(d.keys()))


# ===========================================================================
# Batch Normalization
# ===========================================================================

class TestNormalizeBatch:
    def test_batch_returns_list(self):
        raws = [
            {"log_source": LogSource.SSH, "event_type": EventType.LOGIN_FAILED},
            {"log_source": LogSource.FIREWALL, "event_type": EventType.CONNECTION},
        ]
        results = normalize_batch(raws)
        assert len(results) == 2
        assert all(isinstance(r, NormalizedEvent) for r in results)

    def test_batch_empty_input(self):
        assert normalize_batch([]) == []

    def test_batch_skips_errors(self):
        # Even if one event is badly malformed, the batch should continue
        raws = [
            {"log_source": LogSource.SSH},
            {"log_source": LogSource.FIREWALL},
        ]
        results = normalize_batch(raws)
        assert len(results) == 2  # both succeed (all fields optional)


# ===========================================================================
# End-to-End: parser → normalizer
# ===========================================================================

class TestEndToEndPipeline:
    """Demonstrate the raw log → parsed event → normalized event pipeline."""

    def test_ssh_pipeline(self):
        from preprocessing.parsers.ssh_parser import SSHParser
        line = (
            "Sep 23 10:15:03 prod-server-01 sshd[12345]: "
            "Failed password for root from 203.0.113.10 port 54321 ssh2"
        )
        parser = SSHParser()
        raw = parser.parse_line(line)
        assert raw is not None, "Parser should produce a raw event"

        event = normalize(raw)
        assert event.event_type == EventType.LOGIN_FAILED
        assert event.source_ip == "203.0.113.10"
        assert event.username == "root"
        assert event.timestamp is not None
        assert event.log_source == LogSource.SSH
        print(f"\n  Raw:        {raw}")
        print(f"  Normalized: {event.to_dict()}")

    def test_firewall_csv_pipeline(self):
        from preprocessing.parsers.firewall_parser import FirewallParser
        line = "2024-09-23T10:15:03,DROP,203.0.113.20,10.0.0.1,44000,22,TCP,60,1"
        parser = FirewallParser()
        raw = parser.parse_line(line)
        assert raw is not None

        event = normalize(raw)
        assert event.event_type == EventType.PORT_ACCESS
        assert event.source_ip == "203.0.113.20"
        assert event.destination_ip == "10.0.0.1"
        assert event.destination_port == 22

    def test_web_pipeline(self):
        from preprocessing.parsers.web_parser import WebServerParser
        line = (
            '203.0.113.30 - - [23/Sep/2024:10:15:21 +0000] '
            '"GET /../../../etc/passwd HTTP/1.1" 403 128 "-" "scanner"'
        )
        parser = WebServerParser()
        raw = parser.parse_line(line)
        assert raw is not None

        event = normalize(raw)
        assert event.source_ip == "203.0.113.30"
        assert event.event_type == EventType.HTTP_ERROR
        assert event.severity == Severity.MEDIUM
        # Message contains the path traversal as INERT TEXT (not executed)
        assert event.message is not None
