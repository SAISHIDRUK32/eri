"""
tests/test_parsers.py — Unit tests for all three log parsers.

Tests cover:
- Happy-path parsing of all known line formats
- Event type assignment
- Field extraction accuracy
- Edge cases (blank lines, non-matching lines, malformed data)
- Security: log content is NOT executed
"""

import pytest
from preprocessing.parsers.ssh_parser import SSHParser
from preprocessing.parsers.firewall_parser import FirewallParser
from preprocessing.parsers.web_parser import WebServerParser
from preprocessing.parsers import get_parser, detect_log_type, PARSER_REGISTRY
from config import EventType, Severity, LogSource


# ===========================================================================
# SSH Parser Tests
# ===========================================================================

class TestSSHParser:
    """Tests for SSHParser."""

    def setup_method(self):
        self.parser = SSHParser()

    # --- Happy paths ---

    def test_parse_failed_password(self, ssh_failed_line):
        event = self.parser.parse_line(ssh_failed_line)
        assert event is not None
        assert event["event_type"] == EventType.LOGIN_FAILED
        assert event["source_ip"] == "203.0.113.10"
        assert event["source_port"] == 54321
        assert event["username"] == "root"
        assert event["protocol"] == "SSH"
        assert event["severity"] == Severity.MEDIUM
        assert event["log_source"] == LogSource.SSH

    def test_parse_accepted_password(self, ssh_accepted_line):
        event = self.parser.parse_line(ssh_accepted_line)
        assert event is not None
        assert event["event_type"] == EventType.LOGIN_SUCCESS
        assert event["source_ip"] == "192.0.2.10"
        assert event["source_port"] == 22345
        assert event["username"] == "alice"
        assert event["severity"] == Severity.INFO

    def test_parse_invalid_user(self, ssh_invalid_user_line):
        event = self.parser.parse_line(ssh_invalid_user_line)
        assert event is not None
        assert event["event_type"] == EventType.LOGIN_FAILED
        assert event["username"] == "bob"
        assert event["source_ip"] == "203.0.113.42"

    def test_parse_connection_closed(self, ssh_connection_closed_line):
        event = self.parser.parse_line(ssh_connection_closed_line)
        assert event is not None
        assert event["event_type"] == EventType.CONNECTION
        assert event["source_ip"] == "192.0.2.10"

    def test_parse_disconnected(self, ssh_disconnected_line):
        event = self.parser.parse_line(ssh_disconnected_line)
        assert event is not None
        assert event["event_type"] in (EventType.CONNECTION, EventType.UNKNOWN)
        assert event["source_ip"] == "198.51.100.1"

    # --- Timestamp extraction ---

    def test_timestamp_raw_extracted(self, ssh_failed_line):
        event = self.parser.parse_line(ssh_failed_line)
        assert event["timestamp_raw"] is not None
        assert "Sep" in event["timestamp_raw"]
        assert "10:15:03" in event["timestamp_raw"]

    # --- Edge cases ---

    def test_blank_line_returns_none(self):
        assert self.parser.parse_line("") is None
        assert self.parser.parse_line("   ") is None
        assert self.parser.parse_line("\n") is None

    def test_non_sshd_line_returns_none(self):
        line = "Sep 23 10:15:03 server sudo[1234]: alice : TTY=pts/0 ; USER=root"
        assert self.parser.parse_line(line) is None

    def test_garbage_line_returns_none(self):
        assert self.parser.parse_line("this is not a log line at all") is None
        assert self.parser.parse_line("12345 garbage data *** !!!") is None

    def test_truncated_line_does_not_raise(self):
        # Should return None, not raise
        result = self.parser.parse_line("Sep 23 10:15")
        # Either None or an UNKNOWN event — must not raise
        assert result is None or result.get("event_type") is not None

    def test_no_execution_of_content(self):
        """Security: log content with shell commands must NOT be executed."""
        malicious = (
            "Sep 23 10:15:03 server sshd[1]: "
            "Failed password for $(rm -rf /) from 1.2.3.4 port 22 ssh2"
        )
        # Must parse without executing the embedded command
        event = self.parser.parse_line(malicious)
        # Either returns an event or None — the important thing is no side effect
        # and no exception raised
        assert event is None or isinstance(event, dict)

    def test_log_source_is_always_ssh(self, ssh_failed_line):
        event = self.parser.parse_line(ssh_failed_line)
        assert event["log_source"] == LogSource.SSH

    # --- Parse multiple lines ---

    def test_parse_multiple_lines(self, ssh_failed_line, ssh_accepted_line):
        lines = [ssh_failed_line, ssh_accepted_line, "", "garbage"]
        results = [self.parser.parse_line(l) for l in lines]
        non_none = [r for r in results if r is not None]
        assert len(non_none) >= 2


# ===========================================================================
# Firewall Parser Tests
# ===========================================================================

class TestFirewallParser:
    """Tests for FirewallParser."""

    def setup_method(self):
        self.parser = FirewallParser()

    # --- iptables format ---

    def test_iptables_drop(self, fw_iptables_drop_line):
        event = self.parser.parse_line(fw_iptables_drop_line)
        assert event is not None
        assert event["source_ip"] == "203.0.113.20"
        assert event["destination_ip"] == "10.0.0.1"
        assert event["source_port"] == 44000
        assert event["destination_port"] == 22
        assert event["protocol"] == "TCP"
        assert event["event_type"] == EventType.PORT_ACCESS  # DROP → PORT_ACCESS
        assert event["log_source"] == LogSource.FIREWALL

    def test_iptables_accept(self, fw_iptables_accept_line):
        event = self.parser.parse_line(fw_iptables_accept_line)
        assert event is not None
        assert event["source_ip"] == "192.0.2.10"
        assert event["destination_ip"] == "10.0.0.1"
        assert event["event_type"] == EventType.CONNECTION  # ACCEPT → CONNECTION
        assert event["severity"] == Severity.INFO

    # --- CSV format ---

    def test_csv_allow(self, fw_csv_allow_line):
        event = self.parser.parse_line(fw_csv_allow_line)
        assert event is not None
        assert event["source_ip"] == "192.0.2.10"
        assert event["destination_ip"] == "10.0.0.1"
        assert event["source_port"] == 55000
        assert event["destination_port"] == 80
        assert event["protocol"] == "TCP"
        assert event["event_type"] == EventType.CONNECTION

    def test_csv_drop(self, fw_csv_drop_line):
        event = self.parser.parse_line(fw_csv_drop_line)
        assert event is not None
        assert event["source_ip"] == "203.0.113.20"
        assert event["destination_port"] == 22
        assert event["event_type"] == EventType.PORT_ACCESS

    def test_csv_header_skipped(self, fw_csv_header_line):
        """CSV header row must be silently skipped (returns None)."""
        event = self.parser.parse_line(fw_csv_header_line)
        assert event is None

    # --- Edge cases ---

    def test_blank_line_returns_none(self):
        assert self.parser.parse_line("") is None

    def test_garbage_returns_none(self):
        assert self.parser.parse_line("not a firewall log") is None

    def test_csv_missing_columns_returns_none(self):
        assert self.parser.parse_line("2024-09-23T10:00:00,ALLOW,1.2.3.4") is None

    def test_log_source_is_firewall(self, fw_csv_allow_line):
        event = self.parser.parse_line(fw_csv_allow_line)
        assert event["log_source"] == LogSource.FIREWALL

    def test_timestamp_extracted_csv(self, fw_csv_allow_line):
        event = self.parser.parse_line(fw_csv_allow_line)
        assert event["timestamp_raw"] == "2024-09-23T10:15:03"

    def test_timestamp_extracted_iptables(self, fw_iptables_drop_line):
        event = self.parser.parse_line(fw_iptables_drop_line)
        assert event["timestamp_raw"] is not None
        assert "10:15:03" in event["timestamp_raw"]


# ===========================================================================
# Web Server Parser Tests
# ===========================================================================

class TestWebServerParser:
    """Tests for WebServerParser."""

    def setup_method(self):
        self.parser = WebServerParser()

    # --- Access log happy paths ---

    def test_access_200(self, web_access_200_line):
        event = self.parser.parse_line(web_access_200_line)
        assert event is not None
        assert event["source_ip"] == "192.0.2.10"
        assert event["event_type"] == EventType.HTTP_REQUEST
        assert event["severity"] == Severity.INFO
        assert event["username"] == "alice"
        assert event["log_source"] == LogSource.WEBSERVER
        assert event["_http_status"] == 200
        assert event["_http_method"] == "GET"

    def test_access_404(self, web_access_404_line):
        event = self.parser.parse_line(web_access_404_line)
        assert event is not None
        assert event["event_type"] == EventType.HTTP_ERROR
        assert event["_http_status"] == 404
        assert event["username"] is None  # "-" should become None

    def test_access_403_suspicious(self, web_access_403_line):
        event = self.parser.parse_line(web_access_403_line)
        assert event is not None
        assert event["source_ip"] == "203.0.113.30"
        assert event["event_type"] == EventType.HTTP_ERROR
        assert event["severity"] == Severity.MEDIUM  # 403 → MEDIUM

    def test_sqli_path_in_message(self, web_access_sqli_line):
        """SQL injection path must appear in message — content not executed."""
        event = self.parser.parse_line(web_access_sqli_line)
        assert event is not None
        assert event["source_ip"] == "203.0.113.30"
        # Message should contain the path (as inert text only)
        msg = event.get("message") or ""
        assert "UNION SELECT" in msg or "UNION SELECT" in (event.get("_http_path") or "")

    # --- Error log ---

    def test_error_log(self, web_error_log_line):
        event = self.parser.parse_line(web_error_log_line)
        assert event is not None
        assert event["event_type"] == EventType.HTTP_ERROR
        assert event["severity"] in (Severity.HIGH, Severity.MEDIUM)
        assert event["source_ip"] == "203.0.113.30"

    # --- HTTP status classification ---

    @pytest.mark.parametrize("status,expected_type,expected_sev", [
        (200, EventType.HTTP_REQUEST, Severity.INFO),
        (301, EventType.HTTP_REQUEST, Severity.INFO),
        (401, EventType.HTTP_ERROR,   Severity.MEDIUM),
        (403, EventType.HTTP_ERROR,   Severity.MEDIUM),
        (404, EventType.HTTP_ERROR,   Severity.LOW),
        (500, EventType.HTTP_ERROR,   Severity.HIGH),
    ])
    def test_status_classification(self, status, expected_type, expected_sev):
        line = (
            f'1.2.3.4 - - [23/Sep/2024:10:00:00 +0000] '
            f'"GET /test HTTP/1.1" {status} 256 "-" "test"'
        )
        event = self.parser.parse_line(line)
        assert event is not None
        assert event["event_type"] == expected_type
        assert event["severity"] == expected_sev

    # --- Edge cases ---

    def test_blank_line_returns_none(self):
        assert self.parser.parse_line("") is None

    def test_garbage_returns_none(self):
        assert self.parser.parse_line("this is not a web log") is None

    def test_log_source_is_webserver(self, web_access_200_line):
        event = self.parser.parse_line(web_access_200_line)
        assert event["log_source"] == LogSource.WEBSERVER

    def test_timestamp_extracted(self, web_access_200_line):
        event = self.parser.parse_line(web_access_200_line)
        assert event["timestamp_raw"] is not None
        assert "23/Sep/2024" in event["timestamp_raw"]

    def test_no_execution_of_path(self):
        """Security: path-traversal strings must be stored as text, not executed."""
        line = (
            '1.2.3.4 - - [23/Sep/2024:10:00:00 +0000] '
            '"GET /../../../etc/passwd HTTP/1.1" 403 128 "-" "scanner"'
        )
        event = self.parser.parse_line(line)
        # Parse succeeds and content is stored as text
        assert event is not None
        path = event.get("_http_path") or ""
        assert "/etc/passwd" in path


# ===========================================================================
# Parser Registry Tests
# ===========================================================================

class TestParserRegistry:
    """Tests for the parser registry and auto-detection."""

    def test_get_parser_ssh(self):
        parser = get_parser("SSH")
        assert isinstance(parser, SSHParser)

    def test_get_parser_firewall(self):
        parser = get_parser("FIREWALL")
        assert isinstance(parser, FirewallParser)

    def test_get_parser_webserver(self):
        parser = get_parser("WEBSERVER")
        assert isinstance(parser, WebServerParser)

    def test_get_parser_case_insensitive(self):
        parser = get_parser("ssh")
        assert isinstance(parser, SSHParser)

    def test_get_parser_unknown_raises(self):
        with pytest.raises(ValueError, match="No parser registered"):
            get_parser("NONEXISTENT")

    def test_detect_ssh_log(self, ssh_failed_line, ssh_accepted_line):
        lines = [ssh_failed_line, ssh_accepted_line]
        detected = detect_log_type(lines)
        assert detected == LogSource.SSH

    def test_detect_firewall_log(self, fw_csv_allow_line, fw_csv_drop_line):
        lines = [fw_csv_allow_line, fw_csv_drop_line]
        detected = detect_log_type(lines)
        assert detected == LogSource.FIREWALL

    def test_detect_web_log(self, web_access_200_line, web_access_404_line):
        lines = [web_access_200_line, web_access_404_line]
        detected = detect_log_type(lines)
        assert detected == LogSource.WEBSERVER

    def test_detect_empty_returns_unknown(self):
        detected = detect_log_type([])
        assert detected == LogSource.UNKNOWN

    def test_registry_contains_all_parsers(self):
        assert "SSH" in PARSER_REGISTRY
        assert "FIREWALL" in PARSER_REGISTRY
        assert "WEBSERVER" in PARSER_REGISTRY
