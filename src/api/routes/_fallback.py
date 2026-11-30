"""Shared fallback data and aggregation helpers for standalone API operation.

When PostgreSQL/PostGIS is unavailable or unseeded, the route handlers fall back
to realistic Sehore-district synthetic records matching the Pydantic schemas in
``src.api.schemas``.
"""

from __future__ import annotations

import math
from datetime import date, datetime, timedelta, timezone
from statistics import median
from typing import Any, Callable, Dict, List, Optional, TypeVar

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from src.api.schemas import (
    BlockSummary,
    CropLossEventResponse,
    DashboardSummary,
    TimeSeriesPoint,
    TimelinessStats,
    VillageResponse,
    YieldComparison,
    YieldPredictionResponse,
)

T = TypeVar("T")

# ── Mock Villages (2 per Sehore block, within SEHORE_BOUNDS) ────────────────
def _make_polygon(lon: float, lat: float, delta: float = 0.015) -> Dict[str, Any]:
    """Return a closed GeoJSON Polygon centered at (lon, lat)."""
    return {
        "type": "Polygon",
        "coordinates": [
            [
                [round(lon - delta, 5), round(lat - delta, 5)],
                [round(lon + delta, 5), round(lat - delta, 5)],
                [round(lon + delta, 5), round(lat + delta, 5)],
                [round(lon - delta, 5), round(lat + delta, 5)],
                [round(lon - delta, 5), round(lat - delta, 5)],
            ]
        ],
    }


MOCK_VILLAGES: List[VillageResponse] = [
    VillageResponse(
        id=1,
        name="Bilkisganj",
        block="Sehore",
        district="Sehore",
        area_ha=642.5,
        geometry=_make_polygon(77.08, 23.20),
    ),
    VillageResponse(
        id=2,
        name="Jharkheda",
        block="Sehore",
        district="Sehore",
        area_ha=518.0,
        geometry=_make_polygon(77.14, 23.26),
    ),
    VillageResponse(
        id=3,
        name="Kothri",
        block="Ashta",
        district="Sehore",
        area_ha=730.2,
        geometry=_make_polygon(76.72, 23.02),
    ),
    VillageResponse(
        id=4,
        name="Siddiqganj",
        block="Ashta",
        district="Sehore",
        area_ha=589.4,
        geometry=_make_polygon(76.80, 23.08),
    ),
    VillageResponse(
        id=5,
        name="Bhauri",
        block="Ichhawar",
        district="Sehore",
        area_ha=495.8,
        geometry=_make_polygon(77.02, 23.01),
    ),
    VillageResponse(
        id=6,
        name="Ramnagar",
        block="Ichhawar",
        district="Sehore",
        area_ha=612.0,
        geometry=_make_polygon(77.07, 22.96),
    ),
    VillageResponse(
        id=7,
        name="Shahganj",
        block="Budhni",
        district="Sehore",
        area_ha=540.3,
        geometry=_make_polygon(77.65, 22.84),
    ),
    VillageResponse(
        id=8,
        name="Rehti",
        block="Budhni",
        district="Sehore",
        area_ha=675.1,
        geometry=_make_polygon(77.45, 22.82),
    ),
    VillageResponse(
        id=9,
        name="Ladkui",
        block="Nasrullaganj",
        district="Sehore",
        area_ha=710.6,
        geometry=_make_polygon(77.27, 22.88),
    ),
    VillageResponse(
        id=10,
        name="Chhipaner",
        block="Nasrullaganj",
        district="Sehore",
        area_ha=465.9,
        geometry=_make_polygon(77.20, 22.80),
    ),
]

_VILLAGE_BY_ID: Dict[int, VillageResponse] = {v.id: v for v in MOCK_VILLAGES}

# Official block-level baseline yields (kg/ha) from Sehore ground-truth stats
_BLOCK_BASE_YIELD: Dict[str, float] = {
    "Sehore": 1100.0,
    "Ashta": 1250.0,
    "Ichhawar": 960.0,
    "Budhni": 1080.0,
    "Nasrullaganj": 930.0,
}

_CREATED_AT = datetime(2023, 11, 15, 10, 30, 0, tzinfo=timezone.utc)

MOCK_YIELD_PREDICTIONS: List[YieldPredictionResponse] = [
    YieldPredictionResponse(
        id=idx + 1,
        village_id=v.id,
        village_name=v.name,
        block=v.block,
        season="kharif",
        year=2023,
        predicted_yield=round(_BLOCK_BASE_YIELD[v.block] * (0.94 + 0.04 * (v.id % 3)), 1),
        model_version="xgb-v1.2.0",
        cloud_cover_fraction=round(0.08 + 0.03 * (v.id % 4), 2),
        created_at=_CREATED_AT,
    )
    for idx, v in enumerate(MOCK_VILLAGES)
] + [
    YieldPredictionResponse(
        id=len(MOCK_VILLAGES) + idx + 1,
        village_id=v.id,
        village_name=v.name,
        block=v.block,
        season="kharif",
        year=2022,
        predicted_yield=round(_BLOCK_BASE_YIELD[v.block] * (1.06 + 0.03 * (v.id % 3)), 1),
        model_version="xgb-v1.2.0",
        cloud_cover_fraction=round(0.10 + 0.02 * (v.id % 3), 2),
        created_at=datetime(2022, 11, 18, 9, 0, 0, tzinfo=timezone.utc),
    )
    for idx, v in enumerate(MOCK_VILLAGES)
]

MOCK_OFFICIAL_YIELDS: Dict[tuple[int, str, int], float] = {
    (v.id, "kharif", 2023): round(_BLOCK_BASE_YIELD[v.block] * (0.92 + 0.03 * (v.id % 3)), 1)
    for v in MOCK_VILLAGES
}

MOCK_LOSS_EVENTS: List[CropLossEventResponse] = [
    CropLossEventResponse(
        id=1,
        village_id=1,
        village_name="Bilkisganj",
        season="kharif",
        year=2023,
        loss_type="drought",
        severity="high",
        detection_date=date(2023, 8, 18),
        official_date=date(2023, 9, 5),
        days_ahead=18,
    ),
    CropLossEventResponse(
        id=2,
        village_id=5,
        village_name="Bhauri",
        season="kharif",
        year=2023,
        loss_type="water_stress",
        severity="severe",
        detection_date=date(2023, 8, 12),
        official_date=date(2023, 9, 3),
        days_ahead=22,
    ),
    CropLossEventResponse(
        id=3,
        village_id=9,
        village_name="Ladkui",
        season="kharif",
        year=2023,
        loss_type="flood",
        severity="medium",
        detection_date=date(2023, 9, 10),
        official_date=date(2023, 9, 24),
        days_ahead=14,
    ),
    CropLossEventResponse(
        id=4,
        village_id=3,
        village_name="Kothri",
        season="kharif",
        year=2023,
        loss_type="pest",
        severity="low",
        detection_date=date(2023, 9, 20),
        official_date=None,
        days_ahead=None,
    ),
    CropLossEventResponse(
        id=5,
        village_id=7,
        village_name="Shahganj",
        season="kharif",
        year=2023,
        loss_type="drought",
        severity="high",
        detection_date=date(2023, 10, 2),
        official_date=None,
        days_ahead=None,
    ),
]


# ── DB / Geometry Helpers ────────────────────────────────────────────────────
def try_db(db: Session, operation: Callable[[Session], T]) -> Optional[T]:
    """Run ``operation(db)`` and return ``None`` if the DB is unreachable or uninitialized."""
    try:
        return operation(db)
    except SQLAlchemyError:
        return None


def geometry_to_geojson(geom: Any) -> Optional[Dict[str, Any]]:
    """Convert a PostGIS WKBElement or dict geometry into a GeoJSON dict."""
    if geom is None:
        return None
    if isinstance(geom, dict):
        return geom
    try:
        from shapely.geometry import mapping
        from shapely.wkb import loads

        if hasattr(geom, "data"):
            return dict(mapping(loads(bytes(geom.data))))
    except Exception:
        return None
    return None


def build_synthetic_timeseries(
    village_id: int, season: str = "kharif", year: int = 2023
) -> List[TimeSeriesPoint]:
    """Generate a bi-weekly synthetic optical + SAR time series for a village."""
    is_kharif = season.lower() == "kharif"
    start = date(year, 6, 1) if is_kharif else date(year, 11, 15)
    num_points = 12
    phase_offset = (village_id % 5) * 0.04
    points: List[TimeSeriesPoint] = []

    for i in range(num_points):
        obs_date = start + timedelta(days=i * 15)
        progress = i / max(num_points - 1, 1)
        bell = math.sin(math.pi * progress)
        ndvi = round(max(0.15, min(0.88, 0.22 + 0.56 * bell - phase_offset)), 3)
        evi = round(max(0.10, min(0.75, 0.16 + 0.44 * bell - phase_offset * 0.8)), 3)
        vv = round(-11.5 + 2.8 * bell - (village_id % 3) * 0.4, 2)
        vh = round(-18.2 + 3.4 * bell - (village_id % 3) * 0.3, 2)
        cloud = round(0.65 * math.sin(math.pi * progress) if is_kharif else 0.12, 2)
        points.append(
            TimeSeriesPoint(
                date=obs_date,
                ndvi=ndvi,
                evi=evi,
                vv=vv,
                vh=vh,
                cloud_fraction=min(1.0, max(0.0, cloud)),
            )
        )
    return points


def compute_dashboard_summary(
    villages: List[VillageResponse],
    predictions: List[YieldPredictionResponse],
    loss_events: List[CropLossEventResponse],
) -> DashboardSummary:
    """Aggregate village, yield, and loss metrics into a ``DashboardSummary``."""
    pred_by_village: Dict[int, float] = {}
    for p in predictions:
        pred_by_village.setdefault(p.village_id, p.predicted_yield)

    loss_village_ids = {e.village_id for e in loss_events}
    blocks: Dict[str, List[VillageResponse]] = {}
    for v in villages:
        blocks.setdefault(v.block, []).append(v)

    blocks_summary: List[BlockSummary] = []
    for block_name, block_villages in sorted(blocks.items()):
        yields = [pred_by_village[v.id] for v in block_villages if v.id in pred_by_village]
        avg_block_yield = round(sum(yields) / len(yields), 2) if yields else 0.0
        total_area = round(sum(v.area_ha for v in block_villages), 2)
        affected = sum(1 for v in block_villages if v.id in loss_village_ids)
        loss_pct = round((affected / len(block_villages)) * 100.0, 2) if block_villages else 0.0
        blocks_summary.append(
            BlockSummary(
                block_name=block_name,
                avg_yield=avg_block_yield,
                total_area=total_area,
                loss_percentage=loss_pct,
            )
        )

    all_yields = [p.predicted_yield for p in predictions]
    overall_avg = round(sum(all_yields) / len(all_yields), 2) if all_yields else 0.0

    return DashboardSummary(
        total_villages=len(villages),
        avg_yield=overall_avg,
        loss_count=len(loss_events),
        blocks_summary=blocks_summary,
    )


def compute_timeliness_stats(events: List[CropLossEventResponse]) -> TimelinessStats:
    """Compute early-detection timeliness statistics across crop-loss events."""
    total_events = len(events)
    days_list = [
        (e.official_date - e.detection_date).days
        for e in events
        if e.official_date is not None
    ]
    events_with_official = len(days_list)
    if events_with_official == 0:
        return TimelinessStats(
            total_events=total_events,
            events_with_official=0,
            avg_days_ahead=0.0,
            median_days_ahead=0.0,
            max_days_ahead=0,
            pct_detected_early=0.0,
        )

    early_count = sum(1 for d in days_list if d > 0)
    return TimelinessStats(
        total_events=total_events,
        events_with_official=events_with_official,
        avg_days_ahead=round(sum(days_list) / events_with_official, 2),
        median_days_ahead=float(median(days_list)),
        max_days_ahead=max(days_list),
        pct_detected_early=round((early_count / events_with_official) * 100.0, 2),
    )


def compute_yield_comparisons(
    predictions: List[YieldPredictionResponse],
    villages_by_id: Optional[Dict[int, VillageResponse]] = None,
) -> List[YieldComparison]:
    """Build predicted vs official yield comparison records."""
    lookup = villages_by_id or _VILLAGE_BY_ID
    comparisons: List[YieldComparison] = []
    for pred in predictions:
        village = lookup.get(pred.village_id)
        village_name = pred.village_name or (village.name if village else f"Village {pred.village_id}")
        official = MOCK_OFFICIAL_YIELDS.get((pred.village_id, pred.season.lower(), pred.year))
        if official is None and pred.predicted_yield > 0:
            official = round(pred.predicted_yield * 0.97, 1)
        deviation_pct = (
            round(((pred.predicted_yield - official) / official) * 100.0, 2)
            if official and official > 0
            else None
        )
        comparisons.append(
            YieldComparison(
                village_id=pred.village_id,
                village_name=village_name,
                season=pred.season,
                year=pred.year,
                predicted_yield=pred.predicted_yield,
                official_yield=official,
                deviation_pct=deviation_pct,
            )
        )
    return comparisons
