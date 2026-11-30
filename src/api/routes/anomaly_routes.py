"""Crop-loss and anomaly detection API routes."""

from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session, joinedload

from src.api.database import CropLossEvent, Village, get_db
from src.api.routes._fallback import (
    MOCK_LOSS_EVENTS,
    MOCK_VILLAGES,
    compute_timeliness_stats,
    try_db,
)
from src.api.schemas import CropLossEventResponse, TimelinessStats

router = APIRouter(prefix="/api/v1/loss", tags=["Crop Loss & Anomalies"])


def _to_loss_schema(row: CropLossEvent) -> CropLossEventResponse:
    days_ahead = (
        (row.official_date - row.detection_date).days
        if row.official_date is not None
        else None
    )
    return CropLossEventResponse(
        id=row.id,
        village_id=row.village_id,
        village_name=row.village.name if row.village else None,
        season=row.season,
        year=row.year,
        loss_type=row.loss_type,
        severity=row.severity,
        detection_date=row.detection_date,
        official_date=row.official_date,
        days_ahead=days_ahead,
    )


def _filter_events(
    events: List[CropLossEventResponse],
    season: Optional[str] = None,
    year: Optional[int] = None,
) -> List[CropLossEventResponse]:
    result = events
    if season is not None:
        s = season.lower()
        result = [e for e in result if e.season.lower() == s]
    if year is not None:
        result = [e for e in result if e.year == year]
    return result


@router.get("/village/{village_id}", response_model=List[CropLossEventResponse])
def get_village_loss_events(
    village_id: int,
    season: Optional[str] = Query(None, description="Filter by season (kharif / rabi)"),
    year: Optional[int] = Query(None, ge=2000, le=2100, description="Filter by year"),
    db: Session = Depends(get_db),
) -> List[CropLossEventResponse]:
    """Return detected crop-loss / anomaly events for a specific village."""

    def _query(session: Session) -> List[CropLossEventResponse]:
        q = (
            session.query(CropLossEvent)
            .options(joinedload(CropLossEvent.village))
            .filter(CropLossEvent.village_id == village_id)
        )
        if season is not None:
            q = q.filter(CropLossEvent.season.ilike(season))
        if year is not None:
            q = q.filter(CropLossEvent.year == year)
        return [_to_loss_schema(r) for r in q.order_by(CropLossEvent.detection_date.desc()).all()]

    db_res = try_db(db, _query)
    if db_res:
        return db_res

    if not any(v.id == village_id for v in MOCK_VILLAGES):
        raise HTTPException(status_code=404, detail=f"Village {village_id} not found")

    matches = [e for e in MOCK_LOSS_EVENTS if e.village_id == village_id]
    return _filter_events(matches, season, year)


@router.get("/block/{block_name}", response_model=List[CropLossEventResponse])
def get_block_loss_events(
    block_name: str,
    season: Optional[str] = Query(None, description="Filter by season (kharif / rabi)"),
    year: Optional[int] = Query(None, ge=2000, le=2100, description="Filter by year"),
    db: Session = Depends(get_db),
) -> List[CropLossEventResponse]:
    """Return detected crop-loss events across all villages in a block."""

    def _query(session: Session) -> List[CropLossEventResponse]:
        q = (
            session.query(CropLossEvent)
            .join(Village)
            .options(joinedload(CropLossEvent.village))
            .filter(Village.block.ilike(block_name))
        )
        if season is not None:
            q = q.filter(CropLossEvent.season.ilike(season))
        if year is not None:
            q = q.filter(CropLossEvent.year == year)
        return [_to_loss_schema(r) for r in q.order_by(CropLossEvent.detection_date.desc()).all()]

    db_res = try_db(db, _query)
    if db_res:
        return db_res

    target = block_name.lower()
    block_village_ids = {v.id for v in MOCK_VILLAGES if v.block.lower() == target}
    if not block_village_ids:
        raise HTTPException(status_code=404, detail=f"Block '{block_name}' not found")

    matches = [e for e in MOCK_LOSS_EVENTS if e.village_id in block_village_ids]
    return _filter_events(matches, season, year)


@router.get("/active", response_model=List[CropLossEventResponse])
def get_active_loss_events(
    severity: Optional[str] = Query(None, description="Filter by severity (low/medium/high/severe)"),
    loss_type: Optional[str] = Query(None, description="Filter by loss type"),
    limit: int = Query(50, ge=1, le=500),
    db: Session = Depends(get_db),
) -> List[CropLossEventResponse]:
    """Return currently active crop-loss alerts (awaiting official CCE confirmation)."""

    def _query(session: Session) -> List[CropLossEventResponse]:
        q = (
            session.query(CropLossEvent)
            .options(joinedload(CropLossEvent.village))
            .filter(CropLossEvent.official_date.is_(None))
        )
        if severity is not None:
            q = q.filter(CropLossEvent.severity.ilike(severity))
        if loss_type is not None:
            q = q.filter(CropLossEvent.loss_type.ilike(loss_type))
        return [
            _to_loss_schema(r)
            for r in q.order_by(CropLossEvent.detection_date.desc()).limit(limit).all()
        ]

    db_res = try_db(db, _query)
    if db_res:
        return db_res

    active = [e for e in MOCK_LOSS_EVENTS if e.official_date is None]
    if severity is not None:
        active = [e for e in active if e.severity.lower() == severity.lower()]
    if loss_type is not None:
        active = [e for e in active if e.loss_type.lower() == loss_type.lower()]
    return active[:limit]


@router.get("/timeliness", response_model=TimelinessStats)
def get_detection_timeliness(
    season: Optional[str] = Query(None, description="Filter by season (kharif / rabi)"),
    year: Optional[int] = Query(None, ge=2000, le=2100, description="Filter by year"),
    db: Session = Depends(get_db),
) -> TimelinessStats:
    """Return early-detection timeliness statistics vs official CCE dates."""

    def _query(session: Session) -> List[CropLossEventResponse]:
        q = session.query(CropLossEvent).options(joinedload(CropLossEvent.village))
        if season is not None:
            q = q.filter(CropLossEvent.season.ilike(season))
        if year is not None:
            q = q.filter(CropLossEvent.year == year)
        return [_to_loss_schema(r) for r in q.all()]

    events = try_db(db, _query)
    if not events:
        events = _filter_events(MOCK_LOSS_EVENTS, season, year)

    return compute_timeliness_stats(events)
