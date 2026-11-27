"""
System status, operational health, and data quality endpoints.
"""

from __future__ import annotations

from datetime import datetime, timezone
from fastapi import APIRouter, Depends
from sqlalchemy import text

from marketpulse.api.schemas import HealthResponse, QualityMetricsResponse
from marketpulse.config import Settings, settings
from marketpulse.quality.monitor import DataQualityMonitor
from marketpulse.warehouse.database import DatabaseManager, get_database_manager

router = APIRouter(tags=["System & Observability"])


@router.get("/health", response_model=HealthResponse)
def get_health() -> HealthResponse:
    """Verifies backend runtime, environment, and database connectivity."""
    db = get_database_manager()
    db_connected = False
    dialect_name = "unknown"

    try:
        with db.engine.connect() as conn:
            conn.execute(text("SELECT 1"))
            db_connected = True
            dialect_name = db.engine.dialect.name
    except Exception:
        db_connected = False

    return HealthResponse(
        status="HEALTHY" if db_connected else "DEGRADED",
        environment=settings.environment,
        timestamp=datetime.now(timezone.utc).isoformat(),
        database_connected=db_connected,
        database_dialect=dialect_name,
        version="1.0.0",
    )


@router.get("/quality", response_model=QualityMetricsResponse)
def get_data_quality() -> QualityMetricsResponse:
    """Returns current data platform quality score, freshness SLAs, and alert status."""
    monitor = DataQualityMonitor(settings=settings)
    report = monitor.run_full_quality_audit()

    return QualityMetricsResponse(
        overall_status=report.overall_status,
        quality_score=report.quality_score,
        evaluated_at=report.evaluated_at,
        alerts=report.alerts,
        freshness=report.freshness,
        completeness=report.completeness,
    )
