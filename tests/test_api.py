"""
tests/test_api.py — FastAPI endpoint tests using TestClient + in-memory SQLite.

Strategy
--------
- Each test class uses a fresh in-memory SQLite database via a pytest fixture
  that overrides the `get_db` FastAPI dependency.
- The TestClient is synchronous and exercises the full request/response cycle
  including middleware, exception handlers, and dependency injection.
- No production database file is touched.

Coverage
--------
  TestRoot           → GET /  and GET /health
  TestUploadEndpoint → POST /logs/upload (success, errors, auto-detect)
  TestAnalyzeEndpoint→ POST /logs/analyze (empty, after upload, full pipeline)
  TestListLogs       → GET /logs (pagination, all filters)
  TestLogStats       → GET /logs/stats (empty, populated)
  TestListAttacks    → GET /attacks (empty, filtered)
  TestGetAttack      → GET /attacks/{id} (found, 404)
  TestFullPipeline   → upload → analyze → list → stats → attacks (end-to-end)
"""

from __future__ import annotations

import io
import sys
import uuid
from pathlib import Path
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from database.database import Base, get_db
from database import models  # ensures Base.metadata is populated
from backend.main import app
from config import EventType, LogSource, Severity


# ===========================================================================
# Fixtures — isolated in-memory DB per test
# ===========================================================================

from sqlalchemy.pool import StaticPool

@pytest.fixture()
def db_engine():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    yield engine
    Base.metadata.drop_all(bind=engine)
    engine.dispose()


@pytest.fixture()
def db_session(db_engine):
    SessionFactory = sessionmaker(bind=db_engine, autocommit=False, autoflush=False)
    session = SessionFactory()
    yield session
    session.rollback()
    session.close()


@pytest.fixture()
def client(db_session: Session):
    """TestClient with get_db overridden to use the in-memory session."""
    def override_get_db():
        try:
            yield db_session
        finally:
            pass  # session lifecycle managed by the fixture

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c
    app.dependency_overrides.clear()


# ===========================================================================
# Sample log content helpers
# ===========================================================================

def make_ssh_log(n_normal: int = 5, n_attack: int = 0) -> bytes:
    """Generate a synthetic SSH auth log as bytes."""
    lines = []
    base = "Sep 23 10:{:02d}:{:02d} server sshd[{pid}]: "
    # Normal logins
    for i in range(n_normal):
        m, s = divmod(i * 30, 60)
        pid = 10000 + i
        lines.append(f"Sep 23 10:{m:02d}:{s:02d} server sshd[{pid}]: Accepted password for alice from 192.0.2.10 port {40000+i} ssh2")
    # Attack logins (tight burst for brute force)
    for i in range(n_attack):
        pid = 20000 + i
        lines.append(f"Sep 23 11:{i // 60:02d}:{i % 60:02d} server sshd[{pid}]: Failed password for root from 203.0.113.10 port {50000+i} ssh2")
    return "\n".join(lines).encode("utf-8")


def make_web_log(n_normal: int = 3, include_attack: bool = False) -> bytes:
    """Generate a synthetic Apache access log as bytes."""
    lines = []
    for i in range(n_normal):
        lines.append(
            f'192.0.2.{10+i} - - [23/Sep/2024:10:0{i}:00 +0000] '
            f'"GET /page{i} HTTP/1.1" 200 1024 "-" "Mozilla/5.0"'
        )
    if include_attack:
        lines.append(
            '203.0.113.30 - - [23/Sep/2024:10:30:00 +0000] '
            '"GET /../../../etc/passwd HTTP/1.1" 403 128 "-" "sqlmap"'
        )
        lines.append(
            '203.0.113.30 - - [23/Sep/2024:10:30:01 +0000] '
            '"GET /search?q=1\' UNION SELECT * HTTP/1.1" 200 512 "-" "sqlmap"'
        )
    return "\n".join(lines).encode("utf-8")


def make_firewall_log(n_normal: int = 3, n_scan_ports: int = 0) -> bytes:
    """Generate a synthetic firewall CSV log as bytes."""
    lines = ["timestamp,action,src_ip,dst_ip,src_port,dst_port,proto,bytes,packets"]
    for i in range(n_normal):
        lines.append(f"2024-09-23T10:0{i}:00,ALLOW,192.0.2.10,10.0.0.1,{40000+i},80,TCP,1024,1")
    for p in range(n_scan_ports):
        lines.append(f"2024-09-23T11:00:{p:02d},DROP,203.0.113.20,10.0.0.1,{50000+p},{1000+p},TCP,60,1")
    return "\n".join(lines).encode("utf-8")


def upload_file(client, content: bytes, filename: str = "test.log",
                log_source: str | None = None) -> dict:
    """Helper: POST /logs/upload and return the JSON response body."""
    data = {}
    if log_source:
        data["log_source"] = log_source
    resp = client.post(
        "/logs/upload",
        files={"file": (filename, io.BytesIO(content), "text/plain")},
        data=data,
    )
    return resp


# ===========================================================================
# 1. Root & Health
# ===========================================================================

class TestRoot:
    def test_root_returns_200(self, client):
        resp = client.get("/")
        assert resp.status_code == 200

    def test_root_has_name_and_docs(self, client):
        body = resp = client.get("/")
        data = resp.json()
        assert "name" in data
        assert "docs" in data
        assert data["status"] == "running"

    def test_health_returns_ok(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

    def test_health_has_version(self, client):
        resp = client.get("/health")
        assert "version" in resp.json()


# ===========================================================================
# 2. POST /logs/upload
# ===========================================================================

class TestUploadEndpoint:
    """Tests for POST /logs/upload."""

    def test_upload_ssh_log_explicit_source(self, client):
        content = make_ssh_log(n_normal=5)
        resp = upload_file(client, content, "ssh.log", log_source="SSH")
        assert resp.status_code == 201
        data = resp.json()
        assert data["log_source"] == "SSH"
        assert data["parsed_events"] > 0
        assert data["stored_events"] > 0

    def test_upload_web_log_explicit_source(self, client):
        content = make_web_log(n_normal=5)
        resp = upload_file(client, content, "access.log", log_source="WEBSERVER")
        assert resp.status_code == 201
        data = resp.json()
        assert data["stored_events"] == 5

    def test_upload_firewall_log_explicit_source(self, client):
        content = make_firewall_log(n_normal=5)
        resp = upload_file(client, content, "fw.csv", log_source="FIREWALL")
        assert resp.status_code == 201
        data = resp.json()
        assert data["stored_events"] == 5

    def test_upload_returns_filename(self, client):
        content = make_ssh_log(n_normal=3)
        resp = upload_file(client, content, "my_auth.log", log_source="SSH")
        assert resp.status_code == 201
        assert resp.json()["filename"] == "my_auth.log"

    def test_upload_response_has_all_fields(self, client):
        content = make_ssh_log(n_normal=3)
        resp = upload_file(client, content, "auth.log", log_source="SSH")
        assert resp.status_code == 201
        data = resp.json()
        for field in ["filename", "log_source", "total_lines",
                      "parsed_events", "stored_events", "skipped_lines", "errors"]:
            assert field in data, f"Missing field: {field}"

    def test_upload_disallowed_extension_returns_400(self, client):
        resp = upload_file(client, b"hello", "malware.exe", log_source="SSH")
        assert resp.status_code == 400
        assert "extension" in resp.json()["detail"].lower()

    def test_upload_empty_file_returns_400(self, client):
        resp = upload_file(client, b"", "empty.log", log_source="SSH")
        assert resp.status_code == 400

    def test_upload_unknown_source_returns_400(self, client):
        resp = upload_file(client, b"test line\n", "file.log", log_source="INVALID_SOURCE")
        assert resp.status_code == 400

    def test_upload_unparseable_content_returns_400(self, client):
        """Content that produces zero events for the chosen parser → 400."""
        # Send web log to SSH parser
        content = make_web_log(n_normal=5)
        resp = upload_file(client, content, "web.log", log_source="SSH")
        assert resp.status_code == 400

    def test_upload_second_file_accumulates(self, client):
        """Two uploads to the same DB → events accumulate."""
        content_a = make_ssh_log(n_normal=3)
        content_b = make_ssh_log(n_normal=2)
        r1 = upload_file(client, content_a, "a.log", log_source="SSH")
        r2 = upload_file(client, content_b, "b.log", log_source="SSH")
        assert r1.status_code == 201
        assert r2.status_code == 201
        stored_total = r1.json()["stored_events"] + r2.json()["stored_events"]
        assert stored_total == 5

    def test_upload_csv_extension_allowed(self, client):
        content = make_firewall_log(n_normal=3)
        resp = upload_file(client, content, "fw.csv", log_source="FIREWALL")
        assert resp.status_code == 201

    def test_upload_txt_extension_allowed(self, client):
        content = make_ssh_log(n_normal=2)
        resp = upload_file(client, content, "auth.txt", log_source="SSH")
        assert resp.status_code == 201

    def test_upload_stored_matches_parsed(self, client):
        content = make_web_log(n_normal=4)
        resp = upload_file(client, content, "web.log", log_source="WEBSERVER")
        data = resp.json()
        assert data["stored_events"] == data["parsed_events"]


# ===========================================================================
# 3. POST /logs/analyze
# ===========================================================================

class TestAnalyzeEndpoint:
    """Tests for POST /logs/analyze."""

    def test_analyze_empty_db_returns_200(self, client):
        resp = client.post("/logs/analyze")
        assert resp.status_code == 200
        data = resp.json()
        assert data["events_analyzed"] == 0
        assert data["attacks_detected"] == 0
        assert data["attack_types"] == []
        assert data["new_incidents"] == []

    def test_analyze_response_has_all_fields(self, client):
        resp = client.post("/logs/analyze")
        data = resp.json()
        for field in ["events_analyzed", "attacks_detected",
                      "attack_types", "new_incidents"]:
            assert field in data

    def test_analyze_normal_traffic_no_attacks(self, client):
        """Normal log events → no attack incidents detected."""
        content = make_ssh_log(n_normal=10)
        upload_file(client, content, "auth.log", log_source="SSH")
        resp = client.post("/logs/analyze")
        assert resp.status_code == 200
        assert resp.json()["attacks_detected"] == 0

    def test_analyze_detects_ssh_brute_force(self, client):
        """25 failed SSH logins → SSH_BRUTE_FORCE incident detected."""
        from config import settings
        n = settings.ssh_brute_force_min_attempts + 5   # 25 — above threshold
        content = make_ssh_log(n_attack=n)
        upload_file(client, content, "attack.log", log_source="SSH")
        resp = client.post("/logs/analyze")
        data = resp.json()
        assert data["attacks_detected"] >= 1
        assert "SSH_BRUTE_FORCE" in data["attack_types"]

    def test_analyze_detects_web_attack(self, client):
        """SQLi + path traversal in web log → SUSPICIOUS_WEB_REQUEST detected."""
        content = make_web_log(n_normal=3, include_attack=True)
        upload_file(client, content, "access.log", log_source="WEBSERVER")
        resp = client.post("/logs/analyze")
        data = resp.json()
        assert data["attacks_detected"] >= 1
        assert "SUSPICIOUS_WEB_REQUEST" in data["attack_types"]

    def test_analyze_detects_port_scan(self, client):
        """10 distinct ports in short window → PORT_SCAN detected."""
        from config import settings
        n_ports = settings.port_scan_min_distinct_ports + 2  # 12
        content = make_firewall_log(n_scan_ports=n_ports)
        upload_file(client, content, "fw.csv", log_source="FIREWALL")
        resp = client.post("/logs/analyze")
        data = resp.json()
        assert data["attacks_detected"] >= 1
        assert "PORT_SCAN" in data["attack_types"]

    def test_analyze_incidents_have_required_fields(self, client):
        content = make_web_log(n_normal=2, include_attack=True)
        upload_file(client, content, "access.log", log_source="WEBSERVER")
        resp = client.post("/logs/analyze")
        data = resp.json()
        if data["new_incidents"]:
            inc = data["new_incidents"][0]
            for field in ["attack_id", "attack_type", "event_count",
                          "severity", "confidence", "explanation"]:
                assert field in inc, f"Missing field: {field}"

    def test_analyze_events_analyzed_matches_stored(self, client):
        content = make_ssh_log(n_normal=5)
        resp_upload = upload_file(client, content, "auth.log", log_source="SSH")
        stored = resp_upload.json()["stored_events"]
        resp_analyze = client.post("/logs/analyze")
        assert resp_analyze.json()["events_analyzed"] == stored


# ===========================================================================
# 4. GET /logs
# ===========================================================================

class TestListLogs:
    """Tests for GET /logs — paginated, filtered list of log events."""

    @pytest.fixture(autouse=True)
    def seed(self, client):
        """Upload SSH + web logs before each test in this class."""
        upload_file(client, make_ssh_log(n_normal=5), "auth.log", log_source="SSH")
        upload_file(client, make_web_log(n_normal=3), "web.log", log_source="WEBSERVER")

    def test_list_returns_200(self, client):
        assert client.get("/logs").status_code == 200

    def test_list_has_pagination_fields(self, client):
        data = client.get("/logs").json()
        for f in ["total", "skip", "limit", "items"]:
            assert f in data

    def test_list_total_count_correct(self, client):
        data = client.get("/logs").json()
        assert data["total"] == 8   # 5 SSH + 3 web

    def test_list_default_limit_100(self, client):
        data = client.get("/logs").json()
        assert data["limit"] == 100

    def test_list_items_are_events(self, client):
        items = client.get("/logs").json()["items"]
        assert len(items) > 0
        event = items[0]
        assert "id" in event
        assert "event_type" in event
        assert "log_source" in event

    def test_filter_by_log_source_ssh(self, client):
        data = client.get("/logs?log_source=SSH").json()
        assert data["total"] == 5
        assert all(e["log_source"] == "SSH" for e in data["items"])

    def test_filter_by_log_source_webserver(self, client):
        data = client.get("/logs?log_source=WEBSERVER").json()
        assert data["total"] == 3
        assert all(e["log_source"] == "WEBSERVER" for e in data["items"])

    def test_filter_by_event_type(self, client):
        data = client.get(f"/logs?event_type={EventType.LOGIN_SUCCESS}").json()
        assert data["total"] == 5
        assert all(e["event_type"] == EventType.LOGIN_SUCCESS for e in data["items"])

    def test_filter_by_source_ip(self, client):
        data = client.get("/logs?source_ip=192.0.2.10").json()
        assert data["total"] >= 1
        assert all(e["source_ip"] == "192.0.2.10" for e in data["items"])

    def test_filter_no_match_returns_empty(self, client):
        data = client.get("/logs?source_ip=255.255.255.255").json()
        assert data["total"] == 0
        assert data["items"] == []

    def test_pagination_limit(self, client):
        data = client.get("/logs?limit=2").json()
        assert len(data["items"]) == 2
        assert data["total"] == 8

    def test_pagination_skip(self, client):
        all_data  = client.get("/logs?limit=100").json()["items"]
        skip_data = client.get("/logs?skip=5&limit=100").json()["items"]
        assert len(skip_data) == len(all_data) - 5

    def test_filter_invalid_limit_returns_422(self, client):
        resp = client.get("/logs?limit=99999")
        assert resp.status_code == 422

    def test_filter_negative_skip_returns_422(self, client):
        resp = client.get("/logs?skip=-1")
        assert resp.status_code == 422


# ===========================================================================
# 5. GET /logs/stats
# ===========================================================================

class TestLogStats:
    """Tests for GET /logs/stats."""

    def test_stats_empty_db(self, client):
        resp = client.get("/logs/stats")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total_events"] == 0
        assert data["by_event_type"] == []

    def test_stats_has_all_fields(self, client):
        resp = client.get("/logs/stats")
        data = resp.json()
        for field in ["total_events", "by_event_type", "by_severity",
                      "by_log_source", "top_source_ips", "top_destination_ips"]:
            assert field in data

    def test_stats_total_count(self, client):
        upload_file(client, make_ssh_log(n_normal=4), "a.log", log_source="SSH")
        data = client.get("/logs/stats").json()
        assert data["total_events"] == 4

    def test_stats_by_log_source(self, client):
        upload_file(client, make_ssh_log(n_normal=3), "a.log", log_source="SSH")
        upload_file(client, make_web_log(n_normal=2), "b.log", log_source="WEBSERVER")
        data = client.get("/logs/stats").json()
        src_map = {s["log_source"]: s["count"] for s in data["by_log_source"]}
        assert src_map.get("SSH") == 3
        assert src_map.get("WEBSERVER") == 2

    def test_stats_top_source_ips_present(self, client):
        upload_file(client, make_ssh_log(n_normal=3), "a.log", log_source="SSH")
        data = client.get("/logs/stats").json()
        assert isinstance(data["top_source_ips"], list)


# ===========================================================================
# 6. GET /attacks
# ===========================================================================

class TestListAttacks:
    """Tests for GET /attacks."""

    def test_empty_db_returns_200(self, client):
        resp = client.get("/attacks")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 0
        assert data["items"] == []

    def test_list_has_pagination_fields(self, client):
        data = client.get("/attacks").json()
        for f in ["total", "skip", "limit", "items"]:
            assert f in data

    def test_attacks_after_analysis(self, client):
        """Upload an attack log, analyze, then list attacks → incidents appear."""
        from config import settings
        n = settings.ssh_brute_force_min_attempts + 5
        upload_file(client, make_ssh_log(n_attack=n), "attack.log", log_source="SSH")
        client.post("/logs/analyze")
        data = client.get("/attacks").json()
        assert data["total"] >= 1
        assert data["items"][0]["attack_type"] == "SSH_BRUTE_FORCE"

    def test_filter_by_attack_type(self, client):
        upload_file(client, make_web_log(n_normal=2, include_attack=True), "web.log", log_source="WEBSERVER")
        client.post("/logs/analyze")
        data = client.get("/attacks?attack_type=SUSPICIOUS_WEB_REQUEST").json()
        assert data["total"] >= 1
        assert all(a["attack_type"] == "SUSPICIOUS_WEB_REQUEST" for a in data["items"])

    def test_filter_by_source_ip(self, client):
        upload_file(client, make_web_log(n_normal=2, include_attack=True), "web.log", log_source="WEBSERVER")
        client.post("/logs/analyze")
        data = client.get("/attacks?source_ip=203.0.113.30").json()
        assert data["total"] >= 1

    def test_filter_nonexistent_type_returns_empty(self, client):
        data = client.get("/attacks?attack_type=NONEXISTENT_TYPE").json()
        assert data["total"] == 0

    def test_attack_item_has_required_fields(self, client):
        upload_file(client, make_web_log(n_normal=2, include_attack=True), "web.log", log_source="WEBSERVER")
        client.post("/logs/analyze")
        items = client.get("/attacks").json()["items"]
        if items:
            for field in ["attack_id", "attack_type", "severity",
                          "confidence", "event_count", "explanation"]:
                assert field in items[0]

    def test_pagination_limit(self, client):
        # Run detection twice to create multiple incidents
        upload_file(client, make_web_log(n_normal=2, include_attack=True), "web.log", log_source="WEBSERVER")
        client.post("/logs/analyze")
        data = client.get("/attacks?limit=1").json()
        assert len(data["items"]) <= 1

    def test_explanation_is_non_empty_string(self, client):
        upload_file(client, make_web_log(n_normal=2, include_attack=True), "web.log", log_source="WEBSERVER")
        client.post("/logs/analyze")
        items = client.get("/attacks").json()["items"]
        if items:
            explanation = items[0]["explanation"]
            assert isinstance(explanation, str)
            assert len(explanation) > 20


# ===========================================================================
# 7. GET /attacks/{attack_id}
# ===========================================================================

class TestGetAttack:
    """Tests for GET /attacks/{attack_id}."""

    def test_get_nonexistent_attack_returns_404(self, client):
        resp = client.get(f"/attacks/{uuid.uuid4()}")
        assert resp.status_code == 404

    def test_get_existing_attack_returns_200(self, client):
        upload_file(client, make_web_log(n_normal=2, include_attack=True), "web.log", log_source="WEBSERVER")
        client.post("/logs/analyze")
        all_attacks = client.get("/attacks").json()["items"]
        if all_attacks:
            attack_id = all_attacks[0]["attack_id"]
            resp = client.get(f"/attacks/{attack_id}")
            assert resp.status_code == 200

    def test_get_attack_has_all_fields(self, client):
        upload_file(client, make_web_log(n_normal=2, include_attack=True), "web.log", log_source="WEBSERVER")
        client.post("/logs/analyze")
        all_attacks = client.get("/attacks").json()["items"]
        if all_attacks:
            attack_id = all_attacks[0]["attack_id"]
            data = client.get(f"/attacks/{attack_id}").json()
            for field in ["attack_id", "attack_type", "severity", "confidence",
                          "event_count", "explanation", "created_at"]:
                assert field in data

    def test_get_attack_id_matches(self, client):
        upload_file(client, make_web_log(n_normal=2, include_attack=True), "web.log", log_source="WEBSERVER")
        client.post("/logs/analyze")
        all_attacks = client.get("/attacks").json()["items"]
        if all_attacks:
            attack_id = all_attacks[0]["attack_id"]
            data = client.get(f"/attacks/{attack_id}").json()
            assert data["attack_id"] == attack_id

    def test_get_attack_404_detail_message(self, client):
        resp = client.get(f"/attacks/does-not-exist")
        assert resp.status_code == 404
        assert "not found" in resp.json()["detail"].lower()


# ===========================================================================
# 8. Full Pipeline End-to-End
# ===========================================================================

class TestFullPipeline:
    """
    End-to-end test: Upload → Analyze → List events → Stats → Attacks.
    Uses a mixed log with both normal and attack traffic.
    """

    def test_complete_workflow(self, client):
        from config import settings

        # --- Step 1: Upload normal SSH logins ---
        normal = make_ssh_log(n_normal=10)
        r1 = upload_file(client, normal, "normal.log", log_source="SSH")
        assert r1.status_code == 201
        assert r1.json()["stored_events"] == 10

        # --- Step 2: Upload brute-force attack SSH logins ---
        n_attack = settings.ssh_brute_force_min_attempts + 5
        attack = make_ssh_log(n_attack=n_attack)
        r2 = upload_file(client, attack, "attack.log", log_source="SSH")
        assert r2.status_code == 201

        # --- Step 3: Upload suspicious web requests ---
        web = make_web_log(n_normal=3, include_attack=True)
        r3 = upload_file(client, web, "web.log", log_source="WEBSERVER")
        assert r3.status_code == 201

        # --- Step 4: Verify events are stored ---
        events_data = client.get("/logs").json()
        total_stored = r1.json()["stored_events"] + r2.json()["stored_events"] + r3.json()["stored_events"]
        assert events_data["total"] == total_stored

        # --- Step 5: Run analysis ---
        analyze = client.post("/logs/analyze")
        assert analyze.status_code == 200
        analyze_data = analyze.json()
        assert analyze_data["events_analyzed"] == total_stored
        assert analyze_data["attacks_detected"] >= 1
        assert "SSH_BRUTE_FORCE" in analyze_data["attack_types"]
        assert "SUSPICIOUS_WEB_REQUEST" in analyze_data["attack_types"]

        # --- Step 6: Check stats ---
        stats = client.get("/logs/stats").json()
        assert stats["total_events"] == total_stored
        assert len(stats["by_log_source"]) >= 2  # SSH + WEBSERVER

        # --- Step 7: List all attacks ---
        attacks = client.get("/attacks").json()
        assert attacks["total"] >= 2

        # --- Step 8: Fetch individual attack by ID ---
        attack_id = attacks["items"][0]["attack_id"]
        single = client.get(f"/attacks/{attack_id}")
        assert single.status_code == 200
        assert single.json()["attack_id"] == attack_id

        # --- Step 9: Verify normal IPs are NOT flagged ---
        incident_source_ips = {a["source_ip"] for a in attacks["items"]}
        assert "192.0.2.10" not in incident_source_ips  # normal user

        # --- Step 10: Filter attacks by type works ---
        ssh_attacks = client.get("/attacks?attack_type=SSH_BRUTE_FORCE").json()
        assert ssh_attacks["total"] >= 1

    def test_upload_without_analyze_no_attacks(self, client):
        """Uploading without running analyze → no attack incidents yet."""
        content = make_ssh_log(n_attack=30)
        upload_file(client, content, "attack.log", log_source="SSH")
        attacks = client.get("/attacks").json()
        assert attacks["total"] == 0

    def test_openapi_docs_accessible(self, client):
        """OpenAPI JSON schema must be reachable (validates app registration)."""
        resp = client.get("/openapi.json")
        assert resp.status_code == 200
        schema = resp.json()
        # Verify our endpoints are registered
        paths = schema["paths"]
        assert "/logs/upload" in paths
        assert "/logs/analyze" in paths
        assert "/logs" in paths
        assert "/logs/stats" in paths
        assert "/attacks" in paths

    def test_process_time_header_present(self, client):
        """Timing middleware must add X-Process-Time header to every response."""
        resp = client.get("/health")
        assert "x-process-time" in resp.headers
