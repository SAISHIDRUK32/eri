"""
tests/test_database.py — Tests for the ERI database layer.

Uses an in-memory SQLite database (separate from the production DB) so tests:
  - Run fast (no disk I/O)
  - Are fully isolated from each other via session rollback
  - Never touch the production data/processed/eri.db file

Coverage:
  1. DB creation — tables and indexes exist
  2. LogEvent CRUD — insert, read, bulk insert
  3. Filtering — by source_ip, event_type, severity, timestamp, log_source
  4. Pagination — skip/limit
  5. Statistics — aggregate counts, top IPs, time range
  6. AttackIncident CRUD — insert, read, bulk, filter
  7. Schema validation — invalid values, field constraints
  8. Bridge function — NormalizedEvent → LogEventCreate
  9. Error / edge cases — empty DB, missing optional fields, duplicate IDs
"""

import sys
from pathlib import Path
from datetime import datetime, timezone, timedelta

import pytest
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import sessionmaker, Session

# Make project root importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from database.database import Base
from database.models import LogEvent, AttackIncident
from database import crud
from backend.schemas.schemas import (
    LogEventCreate,
    LogEventFilter,
    AttackIncidentCreate,
)
from config import EventType, Severity, LogSource


# ===========================================================================
# Fixtures — in-memory database
# ===========================================================================

from sqlalchemy.pool import StaticPool

@pytest.fixture(scope="function")
def db_engine():
    """Create a fresh in-memory SQLite engine per test function."""
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    # Import models so Base.metadata is populated
    from database import models  # noqa: F401
    Base.metadata.create_all(bind=engine)
    yield engine
    Base.metadata.drop_all(bind=engine)
    engine.dispose()


@pytest.fixture(scope="function")
def db_session(db_engine) -> Session:
    """Yield a transactional session that is rolled back after each test."""
    SessionFactory = sessionmaker(bind=db_engine, autocommit=False, autoflush=False)
    session = SessionFactory()
    yield session
    session.rollback()
    session.close()


# ---------------------------------------------------------------------------
# Sample data factories
# ---------------------------------------------------------------------------

def make_event(
    source_ip: str = "192.0.2.10",
    destination_ip: str = "10.0.0.1",
    event_type: str = EventType.LOGIN_FAILED,
    severity: str = Severity.MEDIUM,
    log_source: str = LogSource.SSH,
    timestamp: datetime | None = None,
    username: str | None = "root",
    source_port: int | None = 54321,
    destination_port: int | None = 22,
    protocol: str | None = "SSH",
    message: str | None = "Failed password for root",
) -> LogEventCreate:
    return LogEventCreate(
        source_ip=source_ip,
        destination_ip=destination_ip,
        event_type=event_type,
        severity=severity,
        log_source=log_source,
        timestamp=timestamp or datetime(2024, 9, 23, 10, 15, 0, tzinfo=timezone.utc),
        username=username,
        source_port=source_port,
        destination_port=destination_port,
        protocol=protocol,
        message=message,
    )


def make_incident(
    attack_type: str = "SSH_BRUTE_FORCE",
    source_ip: str = "203.0.113.10",
    target_ip: str = "10.0.0.1",
    event_count: int = 25,
    severity: str = Severity.HIGH,
    confidence: float = 0.95,
    explanation: str = "25 failed SSH logins from same IP within 2 minutes.",
) -> AttackIncidentCreate:
    now = datetime(2024, 9, 23, 10, 15, 0, tzinfo=timezone.utc)
    return AttackIncidentCreate(
        attack_type=attack_type,
        source_ip=source_ip,
        target_ip=target_ip,
        start_time=now,
        end_time=now + timedelta(minutes=2),
        event_count=event_count,
        severity=severity,
        confidence=confidence,
        explanation=explanation,
    )


# ===========================================================================
# 1. Database Creation
# ===========================================================================

class TestDatabaseCreation:
    """Verify that tables, columns, and indexes are created correctly."""

    def test_log_events_table_exists(self, db_engine):
        inspector = inspect(db_engine)
        assert "log_events" in inspector.get_table_names()

    def test_attack_incidents_table_exists(self, db_engine):
        inspector = inspect(db_engine)
        assert "attack_incidents" in inspector.get_table_names()

    def test_log_events_columns(self, db_engine):
        inspector = inspect(db_engine)
        cols = {c["name"] for c in inspector.get_columns("log_events")}
        required = {
            "id", "timestamp", "source_ip", "destination_ip",
            "source_port", "destination_port", "username",
            "event_type", "protocol", "severity", "message",
            "log_source", "ingested_at",
        }
        assert required.issubset(cols), f"Missing columns: {required - cols}"

    def test_attack_incidents_columns(self, db_engine):
        inspector = inspect(db_engine)
        cols = {c["name"] for c in inspector.get_columns("attack_incidents")}
        required = {
            "attack_id", "attack_type", "source_ip", "target_ip",
            "start_time", "end_time", "event_count", "severity",
            "confidence", "explanation", "created_at",
        }
        assert required.issubset(cols)

    def test_part2_nullable_columns_exist(self, db_engine):
        """Part 2 extension columns must be present but nullable."""
        inspector = inspect(db_engine)
        log_cols = {c["name"]: c for c in inspector.get_columns("log_events")}
        assert "relevance_score" in log_cols
        assert "mitre_technique" in log_cols
        # They must be nullable
        assert log_cols["relevance_score"]["nullable"] is True
        assert log_cols["mitre_technique"]["nullable"] is True

    def test_indexes_on_log_events(self, db_engine):
        inspector = inspect(db_engine)
        index_names = {i["name"] for i in inspector.get_indexes("log_events")}
        expected = {
            "ix_log_events_timestamp",
            "ix_log_events_source_ip",
            "ix_log_events_destination_ip",
            "ix_log_events_event_type",
        }
        assert expected.issubset(index_names), (
            f"Missing indexes: {expected - index_names}"
        )

    def test_indexes_on_attack_incidents(self, db_engine):
        inspector = inspect(db_engine)
        index_names = {i["name"] for i in inspector.get_indexes("attack_incidents")}
        assert "ix_attack_incidents_attack_type" in index_names
        assert "ix_attack_incidents_source_ip" in index_names

    def test_empty_tables_on_creation(self, db_session):
        """Freshly created tables must be empty."""
        assert db_session.query(LogEvent).count() == 0
        assert db_session.query(AttackIncident).count() == 0


# ===========================================================================
# 2. LogEvent CRUD
# ===========================================================================

class TestLogEventInsert:
    """Tests for inserting log events."""

    def test_insert_single_event(self, db_session):
        event = make_event()
        result = crud.create_log_event(db_session, event)
        assert result.id is not None
        assert result.source_ip == "192.0.2.10"
        assert result.event_type == EventType.LOGIN_FAILED

    def test_insert_returns_read_schema(self, db_session):
        from backend.schemas.schemas import LogEventRead
        event = make_event()
        result = crud.create_log_event(db_session, event)
        assert isinstance(result, LogEventRead)

    def test_insert_persists_to_db(self, db_session):
        event = make_event()
        result = crud.create_log_event(db_session, event)
        # Verify row is in DB
        row = db_session.get(LogEvent, result.id)
        assert row is not None
        assert row.source_ip == "192.0.2.10"

    def test_insert_all_fields(self, db_session):
        event = make_event()
        result = crud.create_log_event(db_session, event)
        assert result.username == "root"
        assert result.source_port == 54321
        assert result.destination_port == 22
        assert result.protocol == "SSH"
        assert result.message == "Failed password for root"
        assert result.log_source == LogSource.SSH

    def test_insert_optional_fields_none(self, db_session):
        """Inserting with all optional fields None must not raise."""
        event = LogEventCreate(log_source=LogSource.SSH)
        result = crud.create_log_event(db_session, event)
        assert result.id is not None
        assert result.source_ip is None
        assert result.timestamp is None
        assert result.username is None

    def test_ingested_at_auto_set(self, db_session):
        event = make_event()
        result = crud.create_log_event(db_session, event)
        row = db_session.get(LogEvent, result.id)
        assert row.ingested_at is not None

    def test_bulk_insert(self, db_session):
        events = [make_event(source_ip=f"10.0.0.{i}") for i in range(1, 11)]
        count = crud.create_log_events_bulk(db_session, events)
        assert count == 10
        assert db_session.query(LogEvent).count() == 10

    def test_bulk_insert_empty_list(self, db_session):
        count = crud.create_log_events_bulk(db_session, [])
        assert count == 0

    def test_bulk_insert_large(self, db_session):
        events = [make_event(source_ip="1.2.3.4") for _ in range(1200)]
        count = crud.create_log_events_bulk(db_session, events, batch_size=500)
        assert count == 1200
        assert db_session.query(LogEvent).count() == 1200


class TestLogEventRead:
    """Tests for reading log events."""

    def test_get_by_id_exists(self, db_session):
        event = make_event()
        created = crud.create_log_event(db_session, event)
        fetched = crud.get_log_event(db_session, created.id)
        assert fetched is not None
        assert fetched.id == created.id

    def test_get_by_id_not_found(self, db_session):
        result = crud.get_log_event(db_session, "nonexistent-id")
        assert result is None

    def test_get_events_empty_db(self, db_session):
        page = crud.get_log_events(db_session)
        assert page.total == 0
        assert page.items == []

    def test_get_events_returns_all(self, db_session):
        for i in range(5):
            crud.create_log_event(db_session, make_event(source_ip=f"10.0.0.{i+1}"))
        page = crud.get_log_events(db_session)
        assert page.total == 5
        assert len(page.items) == 5

    def test_get_events_default_limit(self, db_session):
        """Default limit=100 should cap results."""
        events = [make_event() for _ in range(150)]
        crud.create_log_events_bulk(db_session, events)
        page = crud.get_log_events(db_session)
        assert page.total == 150
        assert len(page.items) == 100  # default limit

    def test_get_events_ordered_by_timestamp_desc(self, db_session):
        base = datetime(2024, 9, 23, 10, 0, 0, tzinfo=timezone.utc)
        for i in range(5):
            crud.create_log_event(
                db_session,
                make_event(timestamp=base + timedelta(minutes=i)),
            )
        page = crud.get_log_events(db_session)
        timestamps = [item.timestamp for item in page.items if item.timestamp]
        assert timestamps == sorted(timestamps, reverse=True)


# ===========================================================================
# 3. Filtering
# ===========================================================================

class TestLogEventFiltering:
    """Tests for the filter parameters on get_log_events."""

    @pytest.fixture(autouse=True)
    def seed_data(self, db_session):
        """Insert a varied set of events used by all filter tests."""
        events = [
            make_event(source_ip="203.0.113.10", event_type=EventType.LOGIN_FAILED,
                       severity=Severity.MEDIUM, log_source=LogSource.SSH,
                       timestamp=datetime(2024, 9, 23, 10, 0, tzinfo=timezone.utc)),
            make_event(source_ip="203.0.113.10", event_type=EventType.LOGIN_FAILED,
                       severity=Severity.MEDIUM, log_source=LogSource.SSH,
                       timestamp=datetime(2024, 9, 23, 10, 1, tzinfo=timezone.utc)),
            make_event(source_ip="192.0.2.10", event_type=EventType.LOGIN_SUCCESS,
                       severity=Severity.INFO, log_source=LogSource.SSH,
                       timestamp=datetime(2024, 9, 23, 11, 0, tzinfo=timezone.utc)),
            make_event(source_ip="192.0.2.20", event_type=EventType.HTTP_REQUEST,
                       severity=Severity.INFO, log_source=LogSource.WEBSERVER,
                       timestamp=datetime(2024, 9, 23, 12, 0, tzinfo=timezone.utc)),
            make_event(source_ip="203.0.113.20", event_type=EventType.PORT_ACCESS,
                       severity=Severity.HIGH, log_source=LogSource.FIREWALL,
                       timestamp=datetime(2024, 9, 23, 13, 0, tzinfo=timezone.utc)),
        ]
        crud.create_log_events_bulk(db_session, events)

    def test_filter_by_source_ip(self, db_session):
        f = LogEventFilter(source_ip="203.0.113.10")
        page = crud.get_log_events(db_session, f)
        assert page.total == 2
        assert all(e.source_ip == "203.0.113.10" for e in page.items)

    def test_filter_by_event_type(self, db_session):
        f = LogEventFilter(event_type=EventType.LOGIN_FAILED)
        page = crud.get_log_events(db_session, f)
        assert page.total == 2

    def test_filter_by_severity(self, db_session):
        f = LogEventFilter(severity=Severity.INFO)
        page = crud.get_log_events(db_session, f)
        assert page.total == 2

    def test_filter_by_log_source_ssh(self, db_session):
        f = LogEventFilter(log_source=LogSource.SSH)
        page = crud.get_log_events(db_session, f)
        assert page.total == 3

    def test_filter_by_log_source_webserver(self, db_session):
        f = LogEventFilter(log_source=LogSource.WEBSERVER)
        page = crud.get_log_events(db_session, f)
        assert page.total == 1

    def test_filter_by_timestamp_from(self, db_session):
        f = LogEventFilter(
            timestamp_from=datetime(2024, 9, 23, 11, 30, tzinfo=timezone.utc)
        )
        page = crud.get_log_events(db_session, f)
        assert page.total == 2  # 12:00 and 13:00 events

    def test_filter_by_timestamp_to(self, db_session):
        f = LogEventFilter(
            timestamp_to=datetime(2024, 9, 23, 10, 30, tzinfo=timezone.utc)
        )
        page = crud.get_log_events(db_session, f)
        assert page.total == 2  # 10:00 and 10:01 events

    def test_filter_timestamp_range(self, db_session):
        f = LogEventFilter(
            timestamp_from=datetime(2024, 9, 23, 10, 30, tzinfo=timezone.utc),
            timestamp_to=datetime(2024, 9, 23, 12, 30, tzinfo=timezone.utc),
        )
        page = crud.get_log_events(db_session, f)
        assert page.total == 2  # 11:00 and 12:00

    def test_filter_combined(self, db_session):
        f = LogEventFilter(
            source_ip="203.0.113.10",
            event_type=EventType.LOGIN_FAILED,
            severity=Severity.MEDIUM,
        )
        page = crud.get_log_events(db_session, f)
        assert page.total == 2

    def test_filter_no_match(self, db_session):
        f = LogEventFilter(source_ip="255.255.255.255")
        page = crud.get_log_events(db_session, f)
        assert page.total == 0
        assert page.items == []

    def test_pagination_skip(self, db_session):
        f = LogEventFilter(skip=3, limit=10)
        page = crud.get_log_events(db_session, f)
        assert page.total == 5
        assert len(page.items) == 2  # 5 total - 3 skipped

    def test_pagination_limit(self, db_session):
        f = LogEventFilter(skip=0, limit=2)
        page = crud.get_log_events(db_session, f)
        assert page.total == 5
        assert len(page.items) == 2

    def test_destination_ip_filter(self, db_session):
        f = LogEventFilter(destination_ip="10.0.0.1")
        page = crud.get_log_events(db_session, f)
        assert page.total == 5  # all seeded events have destination_ip="10.0.0.1"


# ===========================================================================
# 4. Log Statistics
# ===========================================================================

class TestLogStats:
    """Tests for the aggregate statistics function."""

    def test_stats_empty_db(self, db_session):
        stats = crud.get_log_stats(db_session)
        assert stats.total_events == 0
        assert stats.by_event_type == []
        assert stats.by_severity == []
        assert stats.earliest_event is None
        assert stats.latest_event is None

    def test_stats_total_count(self, db_session):
        events = [make_event() for _ in range(7)]
        crud.create_log_events_bulk(db_session, events)
        stats = crud.get_log_stats(db_session)
        assert stats.total_events == 7

    def test_stats_by_event_type(self, db_session):
        crud.create_log_events_bulk(db_session, [
            make_event(event_type=EventType.LOGIN_FAILED),
            make_event(event_type=EventType.LOGIN_FAILED),
            make_event(event_type=EventType.LOGIN_SUCCESS),
        ])
        stats = crud.get_log_stats(db_session)
        type_counts = {s.event_type: s.count for s in stats.by_event_type}
        assert type_counts[EventType.LOGIN_FAILED] == 2
        assert type_counts[EventType.LOGIN_SUCCESS] == 1

    def test_stats_by_severity(self, db_session):
        crud.create_log_events_bulk(db_session, [
            make_event(severity=Severity.HIGH),
            make_event(severity=Severity.HIGH),
            make_event(severity=Severity.INFO),
        ])
        stats = crud.get_log_stats(db_session)
        sev_counts = {s.severity: s.count for s in stats.by_severity}
        assert sev_counts[Severity.HIGH] == 2
        assert sev_counts[Severity.INFO] == 1

    def test_stats_top_source_ips(self, db_session):
        crud.create_log_events_bulk(db_session, [
            make_event(source_ip="1.1.1.1"),
            make_event(source_ip="1.1.1.1"),
            make_event(source_ip="1.1.1.1"),
            make_event(source_ip="2.2.2.2"),
        ])
        stats = crud.get_log_stats(db_session)
        assert len(stats.top_source_ips) >= 2
        assert stats.top_source_ips[0].ip == "1.1.1.1"
        assert stats.top_source_ips[0].count == 3

    def test_stats_time_range(self, db_session):
        t1 = datetime(2024, 9, 23, 8, 0, tzinfo=timezone.utc)
        t2 = datetime(2024, 9, 23, 18, 0, tzinfo=timezone.utc)
        crud.create_log_events_bulk(db_session, [
            make_event(timestamp=t1),
            make_event(timestamp=t2),
        ])
        stats = crud.get_log_stats(db_session)
        assert stats.earliest_event is not None
        assert stats.latest_event is not None
        # Compare timestamps (strip tz for SQLite compatibility)
        assert stats.earliest_event.replace(tzinfo=None) <= stats.latest_event.replace(tzinfo=None)

    def test_stats_by_log_source(self, db_session):
        crud.create_log_events_bulk(db_session, [
            make_event(log_source=LogSource.SSH),
            make_event(log_source=LogSource.SSH),
            make_event(log_source=LogSource.WEBSERVER),
        ])
        stats = crud.get_log_stats(db_session)
        src_counts = {s.log_source: s.count for s in stats.by_log_source}
        assert src_counts[LogSource.SSH] == 2
        assert src_counts[LogSource.WEBSERVER] == 1


# ===========================================================================
# 5. AttackIncident CRUD
# ===========================================================================

class TestAttackIncidentCRUD:
    """Tests for inserting and reading attack incidents."""

    def test_insert_single_incident(self, db_session):
        incident = make_incident()
        result = crud.create_attack_incident(db_session, incident)
        assert result.attack_id is not None
        assert result.attack_type == "SSH_BRUTE_FORCE"
        assert result.source_ip == "203.0.113.10"
        assert result.event_count == 25
        assert result.confidence == pytest.approx(0.95)

    def test_insert_incident_returns_read_schema(self, db_session):
        from backend.schemas.schemas import AttackIncidentRead
        result = crud.create_attack_incident(db_session, make_incident())
        assert isinstance(result, AttackIncidentRead)

    def test_insert_incident_persists(self, db_session):
        result = crud.create_attack_incident(db_session, make_incident())
        row = db_session.get(AttackIncident, result.attack_id)
        assert row is not None

    def test_insert_incident_explanation(self, db_session):
        result = crud.create_attack_incident(db_session, make_incident())
        assert "failed SSH logins" in result.explanation

    def test_insert_incident_time_fields(self, db_session):
        result = crud.create_attack_incident(db_session, make_incident())
        assert result.start_time is not None
        assert result.end_time is not None
        assert result.end_time > result.start_time

    def test_get_incident_by_id(self, db_session):
        created = crud.create_attack_incident(db_session, make_incident())
        fetched = crud.get_attack_incident(db_session, created.attack_id)
        assert fetched is not None
        assert fetched.attack_id == created.attack_id

    def test_get_incident_not_found(self, db_session):
        result = crud.get_attack_incident(db_session, "nonexistent-uuid")
        assert result is None

    def test_get_all_incidents(self, db_session):
        crud.create_attack_incident(db_session, make_incident(attack_type="SSH_BRUTE_FORCE"))
        crud.create_attack_incident(db_session, make_incident(attack_type="PORT_SCAN"))
        page = crud.get_attack_incidents(db_session)
        assert page.total == 2

    def test_filter_incidents_by_type(self, db_session):
        crud.create_attack_incident(db_session, make_incident(attack_type="SSH_BRUTE_FORCE"))
        crud.create_attack_incident(db_session, make_incident(attack_type="PORT_SCAN"))
        crud.create_attack_incident(db_session, make_incident(attack_type="SSH_BRUTE_FORCE"))
        page = crud.get_attack_incidents(db_session, attack_type="SSH_BRUTE_FORCE")
        assert page.total == 2
        assert all(i.attack_type == "SSH_BRUTE_FORCE" for i in page.items)

    def test_filter_incidents_by_source_ip(self, db_session):
        crud.create_attack_incident(db_session, make_incident(source_ip="1.2.3.4"))
        crud.create_attack_incident(db_session, make_incident(source_ip="5.6.7.8"))
        page = crud.get_attack_incidents(db_session, source_ip="1.2.3.4")
        assert page.total == 1

    def test_bulk_insert_incidents(self, db_session):
        incidents = [make_incident(attack_type="PORT_SCAN") for _ in range(5)]
        count = crud.create_attack_incidents_bulk(db_session, incidents)
        assert count == 5
        assert db_session.query(AttackIncident).count() == 5

    def test_bulk_insert_incidents_empty(self, db_session):
        count = crud.create_attack_incidents_bulk(db_session, [])
        assert count == 0

    def test_incident_part2_fields_are_none(self, db_session):
        """Part 2 fields must be None in Part 1."""
        result = crud.create_attack_incident(db_session, make_incident())
        assert result.attack_chain_id is None
        assert result.mitre_technique is None
        assert result.ai_summary is None

    def test_incident_pagination(self, db_session):
        for i in range(10):
            crud.create_attack_incident(db_session, make_incident())
        page = crud.get_attack_incidents(db_session, skip=3, limit=4)
        assert page.total == 10
        assert len(page.items) == 4

    def test_delete_all_incidents(self, db_session):
        crud.create_attack_incident(db_session, make_incident())
        crud.create_attack_incident(db_session, make_incident())
        deleted = crud.delete_all_attack_incidents(db_session)
        assert deleted == 2
        assert db_session.query(AttackIncident).count() == 0


# ===========================================================================
# 6. Schema Validation
# ===========================================================================

class TestSchemaValidation:
    """Tests for Pydantic schema field validation."""

    def test_invalid_event_type_becomes_unknown(self):
        event = LogEventCreate(event_type="TOTALLY_INVALID", log_source=LogSource.SSH)
        assert event.event_type == EventType.UNKNOWN

    def test_invalid_severity_becomes_info(self):
        event = LogEventCreate(severity="EXTREME", log_source=LogSource.SSH)
        assert event.severity == Severity.INFO

    def test_valid_event_types_accepted(self):
        for et in [EventType.LOGIN_FAILED, EventType.HTTP_REQUEST, EventType.PORT_ACCESS]:
            event = LogEventCreate(event_type=et, log_source=LogSource.SSH)
            assert event.event_type == et

    def test_valid_severities_accepted(self):
        for sev in [Severity.INFO, Severity.LOW, Severity.MEDIUM, Severity.HIGH, Severity.CRITICAL]:
            event = LogEventCreate(severity=sev, log_source=LogSource.SSH)
            assert event.severity == sev

    def test_port_out_of_range_rejected(self):
        import pydantic
        with pytest.raises(pydantic.ValidationError):
            LogEventCreate(source_port=99999, log_source=LogSource.SSH)

    def test_negative_port_rejected(self):
        import pydantic
        with pytest.raises(pydantic.ValidationError):
            LogEventCreate(source_port=-1, log_source=LogSource.SSH)

    def test_confidence_out_of_range_rejected(self):
        import pydantic
        with pytest.raises(pydantic.ValidationError):
            AttackIncidentCreate(attack_type="X", confidence=1.5)

    def test_attack_incident_severity_validated(self):
        incident = AttackIncidentCreate(attack_type="X", severity="EXTREME")
        assert incident.severity == "HIGH"  # fallback to HIGH for incidents

    def test_auto_id_generated(self):
        e1 = LogEventCreate(log_source=LogSource.SSH)
        e2 = LogEventCreate(log_source=LogSource.SSH)
        assert e1.id != e2.id


# ===========================================================================
# 7. Bridge Function: NormalizedEvent → LogEventCreate
# ===========================================================================

class TestNormalizedBridge:
    """Tests for the normalized_to_create bridge function."""

    def test_bridge_from_ssh_parser(self):
        """Full pipeline: SSH line → parse → normalize → create schema."""
        from preprocessing.parsers.ssh_parser import SSHParser
        from preprocessing.normalizer import normalize

        line = (
            "Sep 23 10:15:03 prod-server-01 sshd[12345]: "
            "Failed password for root from 203.0.113.10 port 54321 ssh2"
        )
        parser = SSHParser()
        raw = parser.parse_line(line)
        assert raw is not None

        normalized = normalize(raw)
        create_schema = crud.normalized_to_create(normalized)

        assert isinstance(create_schema, LogEventCreate)
        assert create_schema.source_ip == "203.0.113.10"
        assert create_schema.event_type == EventType.LOGIN_FAILED
        assert create_schema.username == "root"

    def test_bridge_inserts_to_db(self, db_session):
        """Bridge function output can be directly inserted into the DB."""
        from preprocessing.parsers.ssh_parser import SSHParser
        from preprocessing.normalizer import normalize

        line = (
            "Sep 23 10:15:03 prod-server-01 sshd[12345]: "
            "Accepted password for alice from 192.0.2.10 port 22345 ssh2"
        )
        raw = SSHParser().parse_line(line)
        normalized = normalize(raw)
        create_schema = crud.normalized_to_create(normalized)

        result = crud.create_log_event(db_session, create_schema)
        assert result.id is not None
        assert result.source_ip == "192.0.2.10"
        assert result.event_type == EventType.LOGIN_SUCCESS

    def test_bridge_from_web_parser(self, db_session):
        from preprocessing.parsers.web_parser import WebServerParser
        from preprocessing.normalizer import normalize

        line = (
            '203.0.113.30 - - [23/Sep/2024:10:15:21 +0000] '
            '"GET /../../../etc/passwd HTTP/1.1" 403 128 "-" "scanner"'
        )
        raw = WebServerParser().parse_line(line)
        normalized = normalize(raw)
        create_schema = crud.normalized_to_create(normalized)

        result = crud.create_log_event(db_session, create_schema)
        assert result.event_type == EventType.HTTP_ERROR
        assert result.source_ip == "203.0.113.30"

    def test_bridge_from_firewall_parser(self, db_session):
        from preprocessing.parsers.firewall_parser import FirewallParser
        from preprocessing.normalizer import normalize

        line = "2024-09-23T10:15:03,DROP,203.0.113.20,10.0.0.1,44000,22,TCP,60,1"
        raw = FirewallParser().parse_line(line)
        normalized = normalize(raw)
        create_schema = crud.normalized_to_create(normalized)

        result = crud.create_log_event(db_session, create_schema)
        assert result.event_type == EventType.PORT_ACCESS
        assert result.protocol == "TCP"
        assert result.destination_port == 22


# ===========================================================================
# 8. Delete / Reset
# ===========================================================================

class TestDelete:
    def test_delete_log_events(self, db_session):
        crud.create_log_events_bulk(db_session, [make_event() for _ in range(5)])
        deleted = crud.delete_all_log_events(db_session)
        assert deleted == 5
        assert db_session.query(LogEvent).count() == 0

    def test_delete_empty_table(self, db_session):
        deleted = crud.delete_all_log_events(db_session)
        assert deleted == 0
