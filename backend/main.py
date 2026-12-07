"""
backend/main.py — FastAPI application entry point.

To run the development server:
    python -m uvicorn backend.main:app --reload --port 8000

Or from the project root:
    python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000

API documentation:
    Swagger UI  → http://127.0.0.1:8000/docs
    ReDoc       → http://127.0.0.1:8000/redoc
    OpenAPI JSON→ http://127.0.0.1:8000/openapi.json
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator

from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from config import settings
from database.database import init_db
from backend.api import logs as logs_router
from backend.api import attacks as attacks_router
from backend.api import investigation as investigation_router

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.DEBUG if settings.debug else logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lifespan: startup / shutdown
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Initialise database tables on startup; log shutdown on exit."""
    logger.info("Starting %s v%s", settings.app_name, settings.app_version)
    try:
        init_db()
        logger.info("Database initialised at: %s", settings.database_url)
    except Exception as exc:
        logger.critical("Failed to initialise database: %s", exc, exc_info=True)
        raise

    yield  # Application runs here

    logger.info("Shutting down %s", settings.app_name)


# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------

def create_app() -> FastAPI:
    """
    Create and configure the FastAPI application instance.

    Returns a fully wired app with:
    - CORS middleware (permissive for Part 1 — tighten for production)
    - Request timing middleware
    - /logs and /attacks routers
    - Global exception handlers
    - OpenAPI metadata
    """
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "## Intelligent Post-Attack Information Filtering and Attack Analysis System\n\n"
            "**Part 1 & Part 2** — Log analysis, rule-based detection, ML relevance filtering, "
            "correlation graph, timeline reconstruction, SHAP explainability, and incident summaries.\n\n"
            "### Workflow\n"
            "1. `POST /logs/upload` — upload a security log file\n"
            "2. `POST /logs/analyze` — run detection on stored events\n"
            "3. `GET  /logs` — browse stored events with filters\n"
            "4. `GET  /logs/stats` — aggregate statistics\n"
            "5. `GET  /attacks` — list detected attack incidents\n"
            "6. `GET  /attacks/{id}` — single incident details\n"
            "7. `POST /investigation/{id}` — run full Part 2 investigation\n"
            "8. `GET  /investigation/{id}/graph|timeline|summary|relevant-events`\n"
            "9. `GET  /model/status` & `POST /model/train` — ML relevance classifier lifecycle"
        ),
        contact={
            "name": "ERI Project",
        },
        license_info={"name": "Academic Project — B.Tech Final Year"},
        openapi_tags=[
            {
                "name": "Logs",
                "description": "Upload log files, run detection, browse events, view statistics.",
            },
            {
                "name": "Attacks",
                "description": "Browse detected attack incidents.",
            },
            {
                "name": "Investigation",
                "description": "Part 2 post-attack ML filtering, correlation, timeline, SHAP & summary.",
            },
            {
                "name": "Model",
                "description": "ML relevance model status and training.",
            },
            {
                "name": "Health",
                "description": "API health and version information.",
            },
        ],
        lifespan=lifespan,
    )

    # ------------------------------------------------------------------
    # CORS — allow all origins for Part 1 (dashboard on same host)
    # ------------------------------------------------------------------
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],          # tighten in production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ------------------------------------------------------------------
    # Request timing middleware
    # ------------------------------------------------------------------
    @app.middleware("http")
    async def add_process_time_header(request: Request, call_next: Any) -> Any:
        start = time.perf_counter()
        response = await call_next(request)
        duration = time.perf_counter() - start
        response.headers["X-Process-Time"] = f"{duration:.4f}s"
        return response

    # ------------------------------------------------------------------
    # Global exception handler — convert unhandled errors to JSON
    # ------------------------------------------------------------------
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.error("Unhandled exception on %s %s: %s",
                     request.method, request.url, exc, exc_info=True)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "An unexpected internal error occurred."},
        )

    # ------------------------------------------------------------------
    # Routers
    # ------------------------------------------------------------------
    app.include_router(logs_router.router)
    app.include_router(attacks_router.router)
    app.include_router(investigation_router.attacks_part2_router)
    app.include_router(investigation_router.models_part2_router)
    app.include_router(investigation_router.router)
    app.include_router(investigation_router.model_router)

    # ------------------------------------------------------------------
    # Health / root endpoints
    # ------------------------------------------------------------------
    @app.get(
        "/",
        tags=["Health"],
        summary="API root",
        description="Returns basic API info and a link to the docs.",
    )
    def root() -> dict:
        return {
            "name": settings.app_name,
            "version": settings.app_version,
            "status": "running",
            "docs": "/docs",
            "openapi": "/openapi.json",
        }

    @app.get(
        "/health",
        tags=["Health"],
        summary="Health check",
        description="Returns HTTP 200 if the API is reachable.",
    )
    def health() -> dict:
        return {"status": "ok", "version": settings.app_version}

    return app


# ---------------------------------------------------------------------------
# Application instance (used by uvicorn)
# ---------------------------------------------------------------------------

app = create_app()
