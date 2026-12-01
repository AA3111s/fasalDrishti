"""FasalDrishti FastAPI application entry point."""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Dict, cast

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text

from src.api.database import SessionLocal, init_db
from src.api.routes import anomaly_router, village_router, yield_router
from src.config import PATHS

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize database tables on startup when PostgreSQL is reachable."""
    try:
        init_db()
        logger.info("Database initialized successfully.")
    except Exception as exc:
        logger.warning("Database unavailable at startup; running with fallback data: %s", exc)
    yield


app = FastAPI(
    title="FasalDrishti API",
    description=(
        "Satellite-based crop health monitoring, yield prediction, and early "
        "crop-loss detection API for Sehore district, Madhya Pradesh."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(yield_router)
app.include_router(anomaly_router)
app.include_router(village_router)


@app.get("/api/checkpoint", tags=["Checkpoint"])
def checkpoint_results() -> dict[str, Any]:
    """Return the exported synthetic checkpoint results."""
    try:
        payload = (PATHS.data_interim / "checkpoint.json").read_text(encoding="utf-8")
        return cast(dict[str, Any], json.loads(payload))
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503, detail="Generate results with python -m src.models.checkpoint."
        ) from exc


@app.get("/", tags=["System"])
def root() -> Dict[str, str]:
    """Root endpoint returning basic API metadata."""
    return {
        "name": "FasalDrishti API",
        "version": "0.1.0",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", tags=["System"])
def health_check() -> Dict[str, str]:
    """Health check endpoint reporting API and database connectivity status."""
    db_status = "disconnected"
    db = SessionLocal()
    try:
        db.execute(text("SELECT 1"))
        db_status = "connected"
    except Exception:
        db_status = "fallback"
    finally:
        db.close()

    return {
        "status": "ok",
        "service": "FasalDrishti API",
        "database": db_status,
    }
