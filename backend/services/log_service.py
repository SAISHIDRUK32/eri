"""
backend/services/log_service.py — Orchestrates the log upload pipeline.

Responsibilities:
    upload(file_bytes, filename, log_source) → UploadResponse
        1. Validate file size and extension
        2. Detect log source if not provided
        3. Dispatch to the correct parser
        4. Normalize each raw event
        5. Bulk-insert normalized events into the database
        6. Return structured summary (parsed count, stored count, errors)

This service has NO dependency on the API layer or dashboard.
It calls: preprocessing/ → database/crud.py
It does NOT call: detection engine (that is attack_service.py's job).

Security:
    - File content is treated as text only — never executed or eval'd.
    - Extensions are checked against the allow-list in config.settings.
    - File size is checked against the configured maximum.
"""

from __future__ import annotations

import logging
from pathlib import Path

from sqlalchemy.orm import Session

from config import settings, LogSource
from preprocessing.parsers import get_parser, detect_log_type, PARSER_REGISTRY
from preprocessing.normalizer import normalize
from database.crud import create_log_events_bulk, normalized_to_create
from backend.schemas.schemas import UploadResponse

logger = logging.getLogger(__name__)


class LogServiceError(Exception):
    """Raised for validation errors in the log service (surfaced as 400/422)."""


def process_upload(
    db: Session,
    file_bytes: bytes,
    filename: str,
    log_source: str | None = None,
) -> UploadResponse:
    """
    Full parse → normalize → store pipeline for an uploaded log file.

    Parameters
    ----------
    db : Session
        Active SQLAlchemy session (caller/FastAPI manages lifecycle).
    file_bytes : bytes
        Raw content of the uploaded file.
    filename : str
        Original filename (used for extension validation and logging).
    log_source : str | None
        Explicit log source key ("SSH", "FIREWALL", "WEBSERVER").
        If None, the service will auto-detect from file content.

    Returns
    -------
    UploadResponse
        Summary of the upload operation.

    Raises
    ------
    LogServiceError
        If the file is too large, has a disallowed extension, or produces
        zero parseable events.
    """
    errors: list[str] = []

    # ------------------------------------------------------------------ #
    # 1. Validate extension
    # ------------------------------------------------------------------ #
    suffix = Path(filename).suffix.lower()
    if suffix not in settings.allowed_log_extensions:
        raise LogServiceError(
            f"File extension '{suffix}' is not allowed. "
            f"Accepted: {settings.allowed_log_extensions}"
        )

    # ------------------------------------------------------------------ #
    # 2. Validate file size
    # ------------------------------------------------------------------ #
    max_bytes = settings.max_upload_size_mb * 1_048_576
    if len(file_bytes) > max_bytes:
        raise LogServiceError(
            f"File size {len(file_bytes) / 1_048_576:.1f} MB exceeds "
            f"the maximum of {settings.max_upload_size_mb} MB."
        )

    # ------------------------------------------------------------------ #
    # 3. Decode content safely (replace undecodable bytes)
    # ------------------------------------------------------------------ #
    try:
        content = file_bytes.decode("utf-8", errors="replace")
    except Exception as exc:
        raise LogServiceError(f"Could not decode file as text: {exc}") from exc

    lines = content.splitlines()
    total_lines = len(lines)

    if total_lines == 0:
        raise LogServiceError("Uploaded file is empty.")

    # ------------------------------------------------------------------ #
    # 4. Auto-detect log source if not provided
    # ------------------------------------------------------------------ #
    resolved_source: str
    if log_source:
        resolved_source = log_source.upper()
        if resolved_source not in PARSER_REGISTRY:
            raise LogServiceError(
                f"Unknown log_source '{log_source}'. "
                f"Valid options: {list(PARSER_REGISTRY.keys())}"
            )
    else:
        sample = [l for l in lines[:50] if l.strip()]
        resolved_source = detect_log_type(sample)
        if resolved_source == LogSource.UNKNOWN:
            raise LogServiceError(
                "Could not auto-detect log type. "
                "Please specify log_source explicitly "
                f"(one of: {list(PARSER_REGISTRY.keys())})."
            )
        logger.info("Auto-detected log source: %s", resolved_source)

    # ------------------------------------------------------------------ #
    # 5. Parse
    # ------------------------------------------------------------------ #
    parser = get_parser(resolved_source)
    raw_events: list[dict] = []
    parse_errors = 0

    for line_no, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            raw = parser.parse_line(line)
            if raw is not None:
                raw_events.append(raw)
        except Exception as exc:  # noqa: BLE001
            parse_errors += 1
            if parse_errors <= 10:   # cap noise in the response
                errors.append(f"Line {line_no}: {exc!s}")

    parsed_count = len(raw_events)
    skipped = total_lines - parsed_count - parse_errors
    logger.info(
        "[LogService] %s: %d lines → %d parsed, %d errors",
        filename, total_lines, parsed_count, parse_errors,
    )

    if parsed_count == 0:
        raise LogServiceError(
            f"No events could be parsed from '{filename}' "
            f"as {resolved_source} format. "
            "Check that the file matches the expected log format."
        )

    # ------------------------------------------------------------------ #
    # 6. Normalize + convert to DB schema
    # ------------------------------------------------------------------ #
    create_schemas = []
    norm_errors = 0
    for raw in raw_events:
        try:
            normalized = normalize(raw)
            create_schemas.append(normalized_to_create(normalized))
        except Exception as exc:  # noqa: BLE001
            norm_errors += 1
            if norm_errors <= 5:
                errors.append(f"Normalization error: {exc!s}")

    # ------------------------------------------------------------------ #
    # 7. Bulk insert
    # ------------------------------------------------------------------ #
    stored_count = 0
    if create_schemas:
        try:
            stored_count = create_log_events_bulk(db, create_schemas, batch_size=500)
        except Exception as exc:
            logger.error("[LogService] DB insert failed: %s", exc, exc_info=True)
            raise LogServiceError(f"Database error during insert: {exc}") from exc

    logger.info(
        "[LogService] Stored %d events from '%s'", stored_count, filename
    )

    return UploadResponse(
        filename=filename,
        log_source=resolved_source,
        total_lines=total_lines,
        parsed_events=parsed_count,
        stored_events=stored_count,
        skipped_lines=skipped,
        errors=errors[:20],   # cap at 20 for response payload
    )
