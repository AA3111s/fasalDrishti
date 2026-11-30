"""Village, GeoJSON, time-series, and dashboard summary API routes."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session, joinedload

from src.api.database import CropLossEvent, Village, YieldPrediction, get_db
from src.api.routes._fallback import (
    MOCK_LOSS_EVENTS,
    MOCK_VILLAGES,
    MOCK_YIELD_PREDICTIONS,
    build_synthetic_timeseries,
    compute_dashboard_summary,
    geometry_to_geojson,
    try_db,
)
from src.api.schemas import (
    CropLossEventResponse,
    DashboardSummary,
    TimeSeriesResponse,
    VillageResponse,
    YieldPredictionResponse,
)

router = APIRouter(prefix="/api/v1", tags=["Villages & Dashboard"])


def _to_village_schema(row: Village) -> VillageResponse:
    return VillageResponse(
        id=row.id,
        name=row.name,
        block=row.block,
        district=row.district,
        area_ha=row.area_ha,
        geometry=geometry_to_geojson(row.geometry),
    )


@router.get("/villages", response_model=List[VillageResponse])
def list_villages(
    block: Optional[str] = Query(None, description="Filter by administrative block"),
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    db: Session = Depends(get_db),
) -> List[VillageResponse]:
    """List villages in Sehore district with optional block filtering."""

    def _query(session: Session) -> List[VillageResponse]:
        q = session.query(Village)
        if block is not None:
            q = q.filter(Village.block.ilike(block))
        return [_to_village_schema(v) for v in q.offset(skip).limit(limit).all()]

    db_res = try_db(db, _query)
    if db_res:
        return db_res

    villages = MOCK_VILLAGES
    if block is not None:
        villages = [v for v in villages if v.block.lower() == block.lower()]
    return villages[skip : skip + limit]


@router.get("/villages/geojson")
def get_villages_geojson(
    block: Optional[str] = Query(None, description="Filter by administrative block"),
    season: Optional[str] = Query("kharif", description="Season for yield/loss properties"),
    year: Optional[int] = Query(2023, ge=2000, le=2100),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Return a GeoJSON FeatureCollection of village boundaries with yield & loss properties."""

    def _query(session: Session) -> Optional[List[VillageResponse]]:
        q = session.query(Village)
        if block is not None:
            q = q.filter(Village.block.ilike(block))
        rows = q.all()
        return [_to_village_schema(v) for v in rows] if rows else None

    villages = try_db(db, _query)
    if not villages:
        villages = MOCK_VILLAGES
        if block is not None:
            villages = [v for v in villages if v.block.lower() == block.lower()]

    pred_by_village = {
        p.village_id: p.predicted_yield
        for p in MOCK_YIELD_PREDICTIONS
        if (season is None or p.season.lower() == season.lower())
        and (year is None or p.year == year)
    }
    loss_by_village = {
        e.village_id: {"loss_type": e.loss_type, "severity": e.severity}
        for e in MOCK_LOSS_EVENTS
        if (season is None or e.season.lower() == season.lower())
        and (year is None or e.year == year)
    }

    features = []
    for v in villages:
        loss_info = loss_by_village.get(v.id)
        features.append(
            {
                "type": "Feature",
                "id": v.id,
                "geometry": v.geometry,
                "properties": {
                    "id": v.id,
                    "name": v.name,
                    "block": v.block,
                    "district": v.district,
                    "area_ha": v.area_ha,
                    "predicted_yield": pred_by_village.get(v.id),
                    "has_loss_event": loss_info is not None,
                    "loss_type": loss_info["loss_type"] if loss_info else None,
                    "severity": loss_info["severity"] if loss_info else None,
                },
            }
        )

    return {"type": "FeatureCollection", "features": features}


@router.get("/villages/{village_id}", response_model=VillageResponse)
def get_village(
    village_id: int,
    db: Session = Depends(get_db),
) -> VillageResponse:
    """Return metadata and GeoJSON boundary for a single village."""

    def _query(session: Session) -> Optional[VillageResponse]:
        row = session.query(Village).filter(Village.id == village_id).first()
        return _to_village_schema(row) if row is not None else None

    db_res = try_db(db, _query)
    if db_res is not None:
        return db_res

    for v in MOCK_VILLAGES:
        if v.id == village_id:
            return v

    raise HTTPException(status_code=404, detail=f"Village {village_id} not found")


@router.get("/villages/{village_id}/timeseries", response_model=TimeSeriesResponse)
def get_village_timeseries(
    village_id: int,
    season: str = Query("kharif", description="Cropping season (kharif / rabi)"),
    year: int = Query(2023, ge=2000, le=2100, description="Year"),
    db: Session = Depends(get_db),
) -> TimeSeriesResponse:
    """Return optical (NDVI, EVI) and SAR (VV, VH) time series for a village."""
    exists_in_db = try_db(
        db, lambda s: s.query(Village.id).filter(Village.id == village_id).first() is not None
    )
    exists_in_mock = any(v.id == village_id for v in MOCK_VILLAGES)
    if not exists_in_db and not exists_in_mock:
        raise HTTPException(status_code=404, detail=f"Village {village_id} not found")

    return TimeSeriesResponse(
        village_id=village_id,
        season=season.lower(),
        data=build_synthetic_timeseries(village_id=village_id, season=season, year=year),
    )


@router.get("/dashboard/summary", response_model=DashboardSummary)
def get_dashboard_summary(
    season: Optional[str] = Query("kharif", description="Cropping season (kharif / rabi)"),
    year: Optional[int] = Query(2023, ge=2000, le=2100, description="Year"),
    db: Session = Depends(get_db),
) -> DashboardSummary:
    """Return high-level summary metrics for the FasalDrishti dashboard."""

    def _query(session: Session) -> Optional[DashboardSummary]:
        villages_orm = session.query(Village).all()
        if not villages_orm:
            return None
        villages = [_to_village_schema(v) for v in villages_orm]
        pred_q = session.query(YieldPrediction).options(joinedload(YieldPrediction.village))
        loss_q = session.query(CropLossEvent).options(joinedload(CropLossEvent.village))
        if season is not None:
            pred_q = pred_q.filter(YieldPrediction.season.ilike(season))
            loss_q = loss_q.filter(CropLossEvent.season.ilike(season))
        if year is not None:
            pred_q = pred_q.filter(YieldPrediction.year == year)
            loss_q = loss_q.filter(CropLossEvent.year == year)

        preds = [
            YieldPredictionResponse(
                id=p.id,
                village_id=p.village_id,
                season=p.season,
                year=p.year,
                predicted_yield=p.predicted_yield,
                model_version=p.model_version,
                cloud_cover_fraction=p.cloud_cover_fraction,
                created_at=p.created_at,
                village_name=p.village.name if p.village else None,
                block=p.village.block if p.village else None,
            )
            for p in pred_q.all()
        ]
        losses = [
            CropLossEventResponse(
                id=e.id,
                village_id=e.village_id,
                village_name=e.village.name if e.village else None,
                season=e.season,
                year=e.year,
                loss_type=e.loss_type,
                severity=e.severity,
                detection_date=e.detection_date,
                official_date=e.official_date,
                days_ahead=(
                    (e.official_date - e.detection_date).days
                    if e.official_date is not None
                    else None
                ),
            )
            for e in loss_q.all()
        ]
        return compute_dashboard_summary(villages, preds, losses)

    db_res = try_db(db, _query)
    if db_res is not None:
        return db_res

    preds = [
        p
        for p in MOCK_YIELD_PREDICTIONS
        if (season is None or p.season.lower() == season.lower())
        and (year is None or p.year == year)
    ]
    losses = [
        e
        for e in MOCK_LOSS_EVENTS
        if (season is None or e.season.lower() == season.lower())
        and (year is None or e.year == year)
    ]
    return compute_dashboard_summary(MOCK_VILLAGES, preds, losses)
