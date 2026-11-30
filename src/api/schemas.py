"""
FasalDrishti – Pydantic schemas for request / response validation.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


# ── Village ──────────────────────────────────────────────────────────────────
class VillageBase(BaseModel):
    """Shared village attributes."""

    name: str = Field(..., description="Village name")
    block: str = Field(..., description="Administrative block")
    district: str = Field(..., description="District name")
    area_ha: float = Field(..., gt=0, description="Village area in hectares")


class VillageCreate(VillageBase):
    """Payload to create a new village (geometry as GeoJSON)."""

    geometry: Dict[str, Any] = Field(
        ..., description="GeoJSON Polygon geometry for the village boundary"
    )


class VillageResponse(VillageBase):
    """Village returned from API – includes id and GeoJSON geometry."""

    id: int
    geometry: Optional[Dict[str, Any]] = Field(
        None, description="GeoJSON Polygon geometry"
    )

    model_config = {"from_attributes": True}


# ── Yield Prediction ────────────────────────────────────────────────────────
class YieldPredictionBase(BaseModel):
    """Shared yield-prediction attributes."""

    village_id: int
    season: str = Field(..., description="Cropping season (kharif / rabi)")
    year: int = Field(..., ge=2000, le=2100)
    predicted_yield: float = Field(..., ge=0, description="Predicted yield in kg/ha")
    model_version: str
    cloud_cover_fraction: Optional[float] = Field(
        None, ge=0.0, le=1.0, description="Fraction of cloud cover [0, 1]"
    )


class YieldPredictionCreate(YieldPredictionBase):
    """Payload to store a new yield prediction."""

    pass


class YieldPredictionResponse(YieldPredictionBase):
    """Yield prediction returned from API."""

    id: int
    created_at: datetime
    village_name: Optional[str] = None
    block: Optional[str] = None

    model_config = {"from_attributes": True}


# ── Crop Loss Event ─────────────────────────────────────────────────────────
class CropLossEventResponse(BaseModel):
    """Crop-loss / anomaly event returned from API."""

    id: int
    village_id: int
    village_name: Optional[str] = None
    season: str
    year: int
    loss_type: str = Field(..., description="Type of loss (drought, flood, pest, …)")
    severity: str = Field(..., description="Severity level (low / medium / high / severe)")
    detection_date: date
    official_date: Optional[date] = None
    days_ahead: Optional[int] = Field(
        None,
        description="Days the detection preceded the official CCE date (positive = earlier)",
    )

    model_config = {"from_attributes": True}


# ── Time Series ─────────────────────────────────────────────────────────────
class TimeSeriesPoint(BaseModel):
    """Single observation in a spectral / radar time series."""

    date: date
    ndvi: Optional[float] = Field(None, description="Normalized Difference Vegetation Index")
    evi: Optional[float] = Field(None, description="Enhanced Vegetation Index")
    vv: Optional[float] = Field(None, description="Sentinel-1 VV backscatter (dB)")
    vh: Optional[float] = Field(None, description="Sentinel-1 VH backscatter (dB)")
    cloud_fraction: Optional[float] = Field(None, ge=0.0, le=1.0)


class TimeSeriesResponse(BaseModel):
    """Full time series for a village / season."""

    village_id: int
    season: str
    data: List[TimeSeriesPoint]


# ── Dashboard ───────────────────────────────────────────────────────────────
class BlockSummary(BaseModel):
    """Aggregated metrics for a single block."""

    block_name: str
    avg_yield: float = Field(..., description="Average predicted yield (kg/ha)")
    total_area: float = Field(..., description="Total village area in hectares")
    loss_percentage: float = Field(
        ..., ge=0, le=100, description="Percentage of villages with active loss events"
    )


class DashboardSummary(BaseModel):
    """High-level summary for the main dashboard."""

    total_villages: int
    avg_yield: float
    loss_count: int = Field(..., description="Number of active crop-loss events")
    blocks_summary: List[BlockSummary]


# ── Generic helpers ──────────────────────────────────────────────────────────
class MessageResponse(BaseModel):
    """Generic message envelope."""

    message: str


class PredictionRequest(BaseModel):
    """Request body to trigger an on-demand yield prediction."""

    latitude: float = Field(..., ge=-90, le=90)
    longitude: float = Field(..., ge=-180, le=180)
    season: str = Field(..., description="kharif or rabi")
    year: int = Field(..., ge=2000, le=2100)


class TimelinessStats(BaseModel):
    """Aggregate timeliness statistics for early detection vs CCE."""

    total_events: int
    events_with_official: int
    avg_days_ahead: float = Field(
        ..., description="Mean days detection preceded official CCE date"
    )
    median_days_ahead: float
    max_days_ahead: int
    pct_detected_early: float = Field(
        ..., ge=0, le=100, description="% of events detected before the official date"
    )


class YieldComparison(BaseModel):
    """Predicted vs official yield for a village/season."""

    village_id: int
    village_name: str
    season: str
    year: int
    predicted_yield: float
    official_yield: Optional[float] = None
    deviation_pct: Optional[float] = Field(
        None, description="(predicted - official) / official × 100"
    )
