"""Yield prediction and comparison API routes."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session, joinedload

from src.api.database import CropLossEvent, Village, YieldPrediction, get_db
from src.api.routes._fallback import (
    MOCK_LOSS_EVENTS,
    MOCK_VILLAGES,
    MOCK_YIELD_PREDICTIONS,
    compute_dashboard_summary,
    compute_yield_comparisons,
    geometry_to_geojson,
    try_db,
)
from src.api.schemas import (
    CropLossEventResponse,
    DashboardSummary,
    VillageResponse,
    YieldComparison,
    YieldPredictionResponse,
)

router = APIRouter(prefix="/api/v1/yield", tags=["Yield"])


def _to_yield_schema(row: YieldPrediction) -> YieldPredictionResponse:
    return YieldPredictionResponse(
        id=row.id,
        village_id=row.village_id,
        season=row.season,
        year=row.year,
        predicted_yield=row.predicted_yield,
        model_version=row.model_version,
        cloud_cover_fraction=row.cloud_cover_fraction,
        created_at=row.created_at,
        village_name=row.village.name if row.village else None,
        block=row.village.block if row.village else None,
    )


def _filter_predictions(
    items: List[YieldPredictionResponse],
    season: Optional[str],
    year: Optional[int],
) -> List[YieldPredictionResponse]:
    result = items
    if season is not None:
        s = season.lower()
        result = [p for p in result if p.season.lower() == s]
    if year is not None:
        result = [p for p in result if p.year == year]
    return result


@router.get("/village/{village_id}", response_model=List[YieldPredictionResponse])
def get_village_yield(
    village_id: int,
    season: Optional[str] = Query(None, description="Filter by season (kharif / rabi)"),
    year: Optional[int] = Query(None, ge=2000, le=2100, description="Filter by year"),
    db: Session = Depends(get_db),
) -> List[YieldPredictionResponse]:
    """Return yield predictions for a specific village."""

    def _query(session: Session) -> Optional[List[YieldPredictionResponse]]:
        village = session.query(Village).filter(Village.id == village_id).first()
        if village is None:
            return []
        q = (
            session.query(YieldPrediction)
            .options(joinedload(YieldPrediction.village))
            .filter(YieldPrediction.village_id == village_id)
        )
        if season is not None:
            q = q.filter(YieldPrediction.season.ilike(season))
        if year is not None:
            q = q.filter(YieldPrediction.year == year)
        return [_to_yield_schema(r) for r in q.order_by(YieldPrediction.year.desc()).all()]

    db_res = try_db(db, _query)
    if db_res:
        return db_res

    if not any(v.id == village_id for v in MOCK_VILLAGES):
        raise HTTPException(status_code=404, detail=f"Village {village_id} not found")

    matches = [p for p in MOCK_YIELD_PREDICTIONS if p.village_id == village_id]
    return _filter_predictions(matches, season, year)


@router.get("/block/{block_name}", response_model=List[YieldPredictionResponse])
def get_block_yield(
    block_name: str,
    season: Optional[str] = Query(None, description="Filter by season (kharif / rabi)"),
    year: Optional[int] = Query(None, ge=2000, le=2100, description="Filter by year"),
    db: Session = Depends(get_db),
) -> List[YieldPredictionResponse]:
    """Return yield predictions for all villages in a block."""

    def _query(session: Session) -> List[YieldPredictionResponse]:
        q = (
            session.query(YieldPrediction)
            .join(Village)
            .options(joinedload(YieldPrediction.village))
            .filter(Village.block.ilike(block_name))
        )
        if season is not None:
            q = q.filter(YieldPrediction.season.ilike(season))
        if year is not None:
            q = q.filter(YieldPrediction.year == year)
        return [_to_yield_schema(r) for r in q.all()]

    db_res = try_db(db, _query)
    if db_res:
        return db_res

    target = block_name.lower()
    if not any(v.block.lower() == target for v in MOCK_VILLAGES):
        raise HTTPException(status_code=404, detail=f"Block '{block_name}' not found")

    matches = [p for p in MOCK_YIELD_PREDICTIONS if (p.block or "").lower() == target]
    return _filter_predictions(matches, season, year)


@router.get("/district/summary", response_model=DashboardSummary)
def get_district_yield_summary(
    season: Optional[str] = Query(None, description="Filter by season (kharif / rabi)"),
    year: Optional[int] = Query(None, ge=2000, le=2100, description="Filter by year"),
    db: Session = Depends(get_db),
) -> DashboardSummary:
    """Return district-wide yield and block-level summary statistics."""

    def _query(session: Session) -> Optional[DashboardSummary]:
        villages_orm = session.query(Village).all()
        if not villages_orm:
            return None
        villages = [
            VillageResponse(
                id=v.id,
                name=v.name,
                block=v.block,
                district=v.district,
                area_ha=v.area_ha,
                geometry=geometry_to_geojson(v.geometry),
            )
            for v in villages_orm
        ]
        pred_q = session.query(YieldPrediction).options(joinedload(YieldPrediction.village))
        loss_q = session.query(CropLossEvent).options(joinedload(CropLossEvent.village))
        if season is not None:
            pred_q = pred_q.filter(YieldPrediction.season.ilike(season))
            loss_q = loss_q.filter(CropLossEvent.season.ilike(season))
        if year is not None:
            pred_q = pred_q.filter(YieldPrediction.year == year)
            loss_q = loss_q.filter(CropLossEvent.year == year)

        preds = [_to_yield_schema(p) for p in pred_q.all()]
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

    preds = _filter_predictions(MOCK_YIELD_PREDICTIONS, season, year or 2023)
    losses = [
        e
        for e in MOCK_LOSS_EVENTS
        if (season is None or e.season.lower() == season.lower())
        and (year is None or e.year == year)
    ]
    return compute_dashboard_summary(MOCK_VILLAGES, preds, losses)


@router.get("/predict", response_model=YieldPredictionResponse)
def predict_yield_at_point(
    latitude: float = Query(..., ge=-90, le=90, description="Latitude (WGS-84)"),
    longitude: float = Query(..., ge=-180, le=180, description="Longitude (WGS-84)"),
    season: str = Query("kharif", description="Cropping season (kharif / rabi)"),
    year: int = Query(2023, ge=2000, le=2100, description="Target year"),
) -> YieldPredictionResponse:
    """Return an on-demand yield prediction for the nearest Sehore village."""
    nearest = MOCK_VILLAGES[0]
    best_dist = float("inf")
    for v in MOCK_VILLAGES:
        coords = (v.geometry or {}).get("coordinates", [[]])[0]
        if coords:
            v_lon = sum(c[0] for c in coords) / len(coords)
            v_lat = sum(c[1] for c in coords) / len(coords)
            dist = (v_lat - latitude) ** 2 + (v_lon - longitude) ** 2
            if dist < best_dist:
                best_dist = dist
                nearest = v

    seasonal_factor = 1.0 if season.lower() == "kharif" else 1.12
    base = next(
        (p.predicted_yield for p in MOCK_YIELD_PREDICTIONS if p.village_id == nearest.id),
        1050.0,
    )
    return YieldPredictionResponse(
        id=0,
        village_id=nearest.id,
        village_name=nearest.name,
        block=nearest.block,
        season=season.lower(),
        year=year,
        predicted_yield=round(base * seasonal_factor, 1),
        model_version="xgb-v1.2.0",
        cloud_cover_fraction=0.11,
        created_at=datetime.now(timezone.utc),
    )


@router.get("/comparison", response_model=List[YieldComparison])
def get_yield_comparison(
    season: Optional[str] = Query(None, description="Filter by season (kharif / rabi)"),
    year: Optional[int] = Query(None, ge=2000, le=2100, description="Filter by year"),
    block: Optional[str] = Query(None, description="Filter by block name"),
    db: Session = Depends(get_db),
) -> List[YieldComparison]:
    """Compare predicted yields against official CCE yields."""

    def _query(session: Session) -> List[YieldPredictionResponse]:
        q = session.query(YieldPrediction).options(joinedload(YieldPrediction.village))
        if block is not None:
            q = q.join(Village).filter(Village.block.ilike(block))
        if season is not None:
            q = q.filter(YieldPrediction.season.ilike(season))
        if year is not None:
            q = q.filter(YieldPrediction.year == year)
        return [_to_yield_schema(r) for r in q.all()]

    preds = try_db(db, _query)
    if not preds:
        preds = _filter_predictions(MOCK_YIELD_PREDICTIONS, season, year or 2023)
        if block is not None:
            preds = [p for p in preds if (p.block or "").lower() == block.lower()]

    return compute_yield_comparisons(preds)
