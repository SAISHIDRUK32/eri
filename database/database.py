"""
database/database.py — SQLAlchemy engine, session factory, and DB initialisation.

Uses SQLite for Part 1.
Part 2: swap the DATABASE_URL in config.py to migrate to PostgreSQL or another DB.
"""

import logging
from sqlalchemy import create_engine, event
from sqlalchemy.orm import DeclarativeBase, sessionmaker, Session
from typing import Generator

from config import settings

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Declarative base — all ORM models inherit from this
# ---------------------------------------------------------------------------

class Base(DeclarativeBase):
    """Base class for all ORM models."""
    pass


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

engine = create_engine(
    settings.database_url,
    connect_args={"check_same_thread": False},  # required for SQLite + multi-thread
    echo=settings.debug,                         # log SQL when debug=True
)


# Enable WAL mode for better SQLite concurrency
@event.listens_for(engine, "connect")
def set_sqlite_pragma(dbapi_connection, connection_record):  # noqa: ANN001
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


# ---------------------------------------------------------------------------
# Session factory
# ---------------------------------------------------------------------------

SessionLocal = sessionmaker(
    bind=engine,
    autocommit=False,
    autoflush=False,
)


# ---------------------------------------------------------------------------
# Dependency helper (FastAPI Depends)
# ---------------------------------------------------------------------------

def get_db() -> Generator[Session, None, None]:
    """
    Yields a database session and guarantees it is closed after use.
    Use as a FastAPI dependency: `db: Session = Depends(get_db)`.
    """
    db = SessionLocal()
    try:
        yield db
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Initialise schema
# ---------------------------------------------------------------------------

def init_db() -> None:
    """Create all tables if they do not already exist and run safe migrations."""
    from database.migrations import run_migrations
    run_migrations(engine)
    logger.info("Database tables initialised at %s", settings.database_url)
