"""
database/migrations.py — Safe, idempotent schema upgrade helper for SQLite.

Ensures new Part 2 tables and columns can be added to an existing Part 1
database without deleting or overwriting any existing records.
"""

from __future__ import annotations

import logging
from sqlalchemy import Engine, inspect, text

logger = logging.getLogger(__name__)


def _ensure_columns(engine: Engine, table_name: str, column_defs: dict[str, str]) -> None:
    """Safely add missing nullable/defaulted columns to an existing SQLite table."""
    inspector = inspect(engine)
    if table_name not in inspector.get_table_names():
        return
    existing_cols = {c["name"] for c in inspector.get_columns(table_name)}
    missing = [(col, ddl) for col, ddl in column_defs.items() if col not in existing_cols]
    if not missing:
        return
    with engine.begin() as conn:
        for col, ddl in missing:
            conn.execute(text(f"ALTER TABLE {table_name} ADD COLUMN {col} {ddl}"))
            logger.info("[Migrations] Added column %s.%s (%s)", table_name, col, ddl)


def run_migrations(engine: Engine) -> None:
    """
    Safely upgrade the database schema in-place:
    1. Creates any missing tables registered on Base.metadata.
    2. Safely adds any new columns on existing tables via ALTER TABLE ADD COLUMN.
    3. Never drops tables or deletes existing rows.
    """
    from database.database import Base
    from database import models  # noqa: F401

    inspector = inspect(engine)
    existing_tables = set(inspector.get_table_names())
    Base.metadata.create_all(bind=engine)
    updated_tables = set(inspect(engine).get_table_names())

    added = sorted(updated_tables - existing_tables)
    if added:
        logger.info("[Migrations] Created new table(s): %s", ", ".join(added))

    _ensure_columns(
        engine,
        "attack_timeline",
        {
            "stage_confidence": "FLOAT",
            "evidence_explanation": "TEXT",
            "timing_status": "VARCHAR(32)",
            "ordering_uncertain": "BOOLEAN NOT NULL DEFAULT 0",
            "branch_id": "VARCHAR(32)",
        },
    )

    _ensure_columns(
        engine,
        "incident_summaries",
        {
            "attack_type": "VARCHAR(64)",
            "source_ip": "VARCHAR(45)",
            "target_ip": "VARCHAR(45)",
            "affected_user": "VARCHAR(256)",
            "observed_impact": "TEXT",
            "evidence_references_json": "TEXT",
            "uncertainties_json": "TEXT",
            "generation_method": "VARCHAR(64) NOT NULL DEFAULT 'DETERMINISTIC_TEMPLATE'",
        },
    )
