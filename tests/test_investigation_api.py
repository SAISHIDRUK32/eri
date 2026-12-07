"""
tests/test_investigation_api.py — FastAPI integration tests for Part 2 investigation
and model endpoints using TestClient + isolated in-memory SQLite.
"""

from __future__ import annotations

import io
from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from backend.main import app
from backend.schemas.schemas import AttackIncidentCreate, LogEventCreate
from config import EventType, LogSource, Severity
from database import crud
from database.database import Base, get_db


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
    def override_get_db():
        try:
            yield db_session
        finally:
            pass

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as tc:
        yield tc
    app.dependency_overrides.clear()


def _seed_attack(db: Session) -> str:
    t0 = datetime(2026, 9, 5, 14, 0, 0)
    crud.create_log_events_bulk(
        db,
        [
            LogEventCreate(
                id="api-ev-1",
                timestamp=t0 - timedelta(seconds=20),
                source_ip="203.0.113.45",
                destination_ip="192.168.1.10",
                destination_port=22,
                event_type=EventType.PORT_ACCESS,
                protocol="TCP",
                severity=Severity.LOW,
                log_source=LogSource.FIREWALL,
                message="TCP probe 203.0.113.45 -> 192.168.1.10:22",
            ),
            LogEventCreate(
                id="api-ev-2",
                timestamp=t0 + timedelta(seconds=5),
                source_ip="203.0.113.45",
                destination_ip="192.168.1.10",
                destination_port=22,
                username="root",
                event_type=EventType.LOGIN_FAILED,
                protocol="SSH",
                severity=Severity.MEDIUM,
                log_source=LogSource.SSH,
                message="Failed password for root from 203.0.113.45 port 40001 ssh2",
            ),
            LogEventCreate(
                id="api-ev-3",
                timestamp=t0 + timedelta(seconds=25),
                source_ip="203.0.113.45",
                destination_ip="192.168.1.10",
                destination_port=22,
                username="root",
                event_type=EventType.LOGIN_SUCCESS,
                protocol="SSH",
                severity=Severity.HIGH,
                log_source=LogSource.SSH,
                message="Accepted password for root from 203.0.113.45 port 40002 ssh2",
            ),
            LogEventCreate(
                id="api-ev-noise",
                timestamp=t0 + timedelta(seconds=10),
                source_ip="10.0.0.55",
                destination_ip="10.0.0.1",
                destination_port=80,
                event_type=EventType.HTTP_REQUEST,
                protocol="HTTP",
                severity=Severity.INFO,
                log_source=LogSource.WEBSERVER,
                message="GET /health HTTP/1.1 200",
            ),
        ],
    )
    inc = crud.create_attack_incident(
        db,
        AttackIncidentCreate(
            attack_id="api-inc-1",
            attack_type="SSH_BRUTE_FORCE",
            source_ip="203.0.113.45",
            target_ip="192.168.1.10",
            start_time=t0,
            end_time=t0 + timedelta(seconds=60),
            event_count=20,
            severity=Severity.HIGH,
            confidence=0.95,
            explanation="20 failed SSH attempts from 203.0.113.45",
        ),
    )
    return inc.attack_id


def test_investigation_404_missing_attack(client: TestClient) -> None:
    assert client.post("/investigation/nonexistent").status_code == 404
    assert client.get("/investigation/nonexistent/graph").status_code == 404
    assert client.get("/investigation/nonexistent/timeline").status_code == 404
    assert client.get("/investigation/nonexistent/summary").status_code == 404
    assert client.get("/investigation/nonexistent/relevant-events").status_code == 404


def test_model_status_endpoint(client: TestClient) -> None:
    resp = client.get("/model/status")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] in ("READY", "MODEL_MISSING")
    assert "feature_count" in data
    assert "high_threshold" in data
    assert "low_threshold" in data


def test_full_investigation_endpoints_flow(client: TestClient, db_session: Session) -> None:
    attack_id = _seed_attack(db_session)

    # Pre-investigation GETs should succeed cleanly with empty/uninvestigated markers
    pre_sum = client.get(f"/investigation/{attack_id}/summary")
    assert pre_sum.status_code == 200
    assert pre_sum.json()["investigated"] is False

    # Trigger full investigation
    post_resp = client.post(f"/investigation/{attack_id}")
    assert post_resp.status_code == 200
    body = post_resp.json()
    assert body["attack_id"] == attack_id
    assert body["candidate_count"] >= 3
    assert body["relevant_count"] >= 2
    assert len(body["timeline"]) >= 2
    assert "SSH_BRUTE_FORCE" in body["summary"]["summary_text"]

    # GET /graph
    graph_resp = client.get(f"/investigation/{attack_id}/graph")
    assert graph_resp.status_code == 200
    graph_data = graph_resp.json()
    assert graph_data["investigated"] is True
    assert graph_data["graph"]["total_nodes"] == body["relevant_count"]

    # GET /timeline
    tl_resp = client.get(f"/investigation/{attack_id}/timeline")
    assert tl_resp.status_code == 200
    tl_data = tl_resp.json()
    assert tl_data["investigated"] is True
    orders = [item["sequence_order"] for item in tl_data["timeline"]]
    assert orders == list(range(1, len(orders) + 1))

    # GET /summary
    sum_resp = client.get(f"/investigation/{attack_id}/summary")
    assert sum_resp.status_code == 200
    sum_data = sum_resp.json()
    assert sum_data["investigated"] is True
    assert "203.0.113.45" in sum_data["summary_text"]
    assert len(sum_data["recommended_actions"]) >= 1

    # GET /relevant-events
    rel_resp = client.get(f"/investigation/{attack_id}/relevant-events")
    assert rel_resp.status_code == 200
    rel_data = rel_resp.json()
    assert rel_data["total"] == body["candidate_count"]
    assert any(ev["event_id"] == "api-ev-2" for ev in rel_data["events"])

    # Original log_events are completely preserved
    assert crud.get_log_stats(db_session).total_events == 4


def test_part1_upload_analyze_then_part2_investigate(client: TestClient) -> None:
    lines = "\n".join(
        f"Sep  5 10:00:{i:02d} server sshd[100{i}]: Failed password for root from 198.51.100.77 port {50000+i} ssh2"
        for i in range(22)
    )
    up = client.post(
        "/logs/upload",
        files={"file": ("ssh_test.log", io.BytesIO(lines.encode("utf-8")), "text/plain")},
    )
    assert up.status_code == 201
    assert up.json()["stored_events"] == 22

    ana = client.post("/logs/analyze")
    assert ana.status_code == 200
    assert ana.json()["attacks_detected"] >= 1

    attacks = client.get("/attacks").json()["items"]
    aid = attacks[0]["attack_id"]

    inv = client.post(f"/investigation/{aid}")
    assert inv.status_code == 200
    assert inv.json()["relevant_count"] >= 1


def test_prompt7_canonical_endpoints_and_idempotency(
    client: TestClient, db_session: Session
) -> None:
    attack_id = _seed_attack(db_session)

    # 1. GET /models/relevance/status
    m_resp = client.get("/models/relevance/status")
    assert m_resp.status_code == 200
    m_data = m_resp.json()
    assert "available" in m_data
    assert "feature_schema_version" in m_data
    assert "feature_names" in m_data

    # 2. POST /attacks/{id}/investigate (run twice to verify idempotency / no duplicates)
    inv1 = client.post(f"/attacks/{attack_id}/investigate")
    assert inv1.status_code == 200
    inv2 = client.post(f"/attacks/{attack_id}/investigate")
    assert inv2.status_code == 200

    assert len(crud.get_event_relevance_for_attack(db_session, attack_id)) == inv1.json()["candidate_count"]
    assert len(crud.get_attack_timeline(db_session, attack_id)) == len(inv1.json()["timeline"])

    # 3. GET /attacks/{id}/relevant-events with filtering & pagination
    rel_all = client.get(f"/attacks/{attack_id}/relevant-events")
    assert rel_all.status_code == 200
    rel_json = rel_all.json()
    assert "tier_counts" in rel_json
    assert rel_json["total"] >= 3

    rel_paged = client.get(f"/attacks/{attack_id}/relevant-events?skip=0&limit=2&search=root")
    assert rel_paged.status_code == 200
    assert len(rel_paged.json()["items"]) <= 2
    assert all(
        (x.get("username") == "root" or "root" in (x.get("message") or "").lower())
        for x in rel_paged.json()["items"]
    )

    # 4. GET /attacks/{id}/correlation-graph
    g_resp = client.get(f"/attacks/{attack_id}/correlation-graph")
    assert g_resp.status_code == 200
    assert g_resp.json()["investigated"] is True

    # 5. GET /attacks/{id}/timeline
    tl_resp = client.get(f"/attacks/{attack_id}/timeline")
    assert tl_resp.status_code == 200
    assert len(tl_resp.json()["timeline"]) >= 2

    # 6. GET /attacks/{id}/explanation/{event_id} (valid + non-member 404)
    exp_ok = client.get(f"/attacks/{attack_id}/explanation/api-ev-2")
    assert exp_ok.status_code == 200
    assert exp_ok.json()["event_id"] == "api-ev-2"
    assert "disclaimer" in exp_ok.json()["explanation"]

    exp_bad = client.get(f"/attacks/{attack_id}/explanation/does-not-belong")
    assert exp_bad.status_code == 404

    # 7. GET /attacks/{id}/summary
    sum_resp = client.get(f"/attacks/{attack_id}/summary")
    assert sum_resp.status_code == 200
    s_data = sum_resp.json()
    assert s_data["attack_type"] == "SSH_BRUTE_FORCE"
    assert s_data["source_ip"] == "203.0.113.45"
    assert s_data["generation_method"] == "DETERMINISTIC_TEMPLATE"
