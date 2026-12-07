"""
tests/conftest.py — Shared pytest fixtures for the ERI test suite.
"""

import sys
from pathlib import Path

import pytest

# Make project root importable from tests/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ---------------------------------------------------------------------------
# Sample raw log lines (fixtures)
# ---------------------------------------------------------------------------

@pytest.fixture
def ssh_failed_line() -> str:
    return (
        "Sep 23 10:15:03 prod-server-01 sshd[12345]: "
        "Failed password for root from 203.0.113.10 port 54321 ssh2"
    )


@pytest.fixture
def ssh_accepted_line() -> str:
    return (
        "Sep 23 10:15:04 prod-server-01 sshd[12346]: "
        "Accepted password for alice from 192.0.2.10 port 22345 ssh2"
    )


@pytest.fixture
def ssh_invalid_user_line() -> str:
    return (
        "Sep 23 10:15:05 prod-server-01 sshd[12347]: "
        "Invalid user bob from 203.0.113.42 port 12345"
    )


@pytest.fixture
def ssh_connection_closed_line() -> str:
    return (
        "Sep 23 10:15:06 prod-server-01 sshd[12348]: "
        "Connection closed by 192.0.2.10 port 22345"
    )


@pytest.fixture
def ssh_disconnected_line() -> str:
    return (
        "Sep 23 10:15:07 prod-server-01 sshd[12349]: "
        "Disconnected from invalid user eve 198.51.100.1 port 33333 [preauth]"
    )


@pytest.fixture
def fw_iptables_drop_line() -> str:
    return (
        "Sep 23 10:15:03 prod-server-01 kernel: [12345.678] DROP IN=eth0 OUT= "
        "MAC=aa:bb:cc:dd:ee:ff SRC=203.0.113.20 DST=10.0.0.1 "
        "LEN=60 TTL=64 ID=1234 PROTO=TCP SPT=44000 DPT=22 WINDOW=65535"
    )


@pytest.fixture
def fw_iptables_accept_line() -> str:
    return (
        "Sep 23 10:16:00 prod-server-01 kernel: [12400.000] ACCEPT IN=eth0 OUT= "
        "SRC=192.0.2.10 DST=10.0.0.1 PROTO=TCP SPT=55000 DPT=80"
    )


@pytest.fixture
def fw_csv_allow_line() -> str:
    return "2024-09-23T10:15:03,ALLOW,192.0.2.10,10.0.0.1,55000,80,TCP,1024,8"


@pytest.fixture
def fw_csv_drop_line() -> str:
    return "2024-09-23T10:15:04,DROP,203.0.113.20,10.0.0.1,44000,22,TCP,60,1"


@pytest.fixture
def fw_csv_header_line() -> str:
    return "timestamp,action,src_ip,dst_ip,src_port,dst_port,protocol,bytes,packets"


@pytest.fixture
def web_access_200_line() -> str:
    return (
        '192.0.2.10 - alice [23/Sep/2024:10:15:03 +0000] '
        '"GET /index.html HTTP/1.1" 200 2326 "-" "Mozilla/5.0"'
    )


@pytest.fixture
def web_access_404_line() -> str:
    return (
        '192.0.2.11 - - [23/Sep/2024:10:15:10 +0000] '
        '"GET /missing.html HTTP/1.1" 404 512 "-" "Mozilla/5.0"'
    )


@pytest.fixture
def web_access_403_line() -> str:
    return (
        '203.0.113.30 - - [23/Sep/2024:10:15:20 +0000] '
        '"GET /../../../etc/passwd HTTP/1.1" 403 128 "-" "sqlmap/1.7.8"'
    )


@pytest.fixture
def web_access_sqli_line() -> str:
    return (
        '203.0.113.30 - - [23/Sep/2024:10:15:21 +0000] '
        "\"GET /search?q=1' UNION SELECT username,password FROM users-- HTTP/1.1\" "
        '200 5120 "-" "sqlmap/1.7.8"'
    )


@pytest.fixture
def web_error_log_line() -> str:
    return (
        "[Mon Sep 23 10:15:25.123456 2024] [error] [pid 1234] "
        "client 203.0.113.30:54321, File does not exist: /var/www/html/shell.php"
    )
