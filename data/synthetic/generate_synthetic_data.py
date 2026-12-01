#!/usr/bin/env python3
"""Synthetic data generator for FasalDrishti.

Generates realistic Sentinel-2 optical indices, Sentinel-1 SAR backscatter,
weather observations, cloud-cover fractions, sowing metadata, and yield labels
for ~200 soybean parcels across five blocks of Sehore district (MP).

Outputs are written to ``data/interim/`` as Parquet files.

Usage
-----
Run from the project root::

    python -m data.synthetic.generate_synthetic_data

All random state is seeded for full reproducibility.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SEED = 42

BLOCKS = ["Sehore", "Ashta", "Ichhawar", "Budhni", "Nasrullaganj"]
PARCELS_PER_BLOCK = 40  # → 200 total
YEARS = [2021, 2022, 2023]

# Kharif window: 1 Jun – 30 Nov  (DOY 152–334 in non-leap year)
SEASON_START_DOY = 152  # ~1 Jun
SEASON_END_DOY = 334    # ~30 Nov
TIMESTEP_DAYS = 12      # Sentinel-2 revisit cadence

# Sowing window (DOY): soybean is typically sown mid-Jun to mid-Jul in MP
SOWING_DOY_MEAN = 175   # ~24 Jun
SOWING_DOY_STD = 8

# Crop-type distribution: 85 % soybean, 15 % non-soybean (fallow / other)
SOYBEAN_FRAC = 0.85

# NDVI growth-curve parameters (double-logistic for soybean)
NDVI_BASE = 0.15        # bare soil
NDVI_PEAK_MEAN = 0.78   # peak canopy (Sep)
NDVI_PEAK_STD = 0.05
PEAK_DOY_MEAN = 258     # ~15 Sep
PEAK_DOY_STD = 7
GREENUP_RATE = 0.06     # logistic steepness (ascending)
SENESCENCE_RATE = 0.05  # logistic steepness (descending)

# Yield model: yield ~ f(peak_NDVI, integrated_NDVI, rainfall_deviation)
YIELD_MEAN = 1.10       # t/ha, district-level baseline
YIELD_STD = 0.22

# Cloud cover – controls ablation experiment tiers
CLOUD_TIER_PROBS = [0.40, 0.35, 0.25]  # low / medium / high
CLOUD_TIER_PARAMS = {
    "low":    (0.10, 0.08),   # mean, std of cloud fraction per timestep
    "medium": (0.40, 0.15),
    "high":   (0.70, 0.12),
}

# Sentinel-1 backscatter (dB)
VV_BASE = -14.0
VH_BASE = -22.0

# Weather baseline ranges (monsoon Sehore)
RAIN_MONTHLY_MM = {
    6: 120, 7: 290, 8: 310, 9: 180, 10: 50, 11: 10,
}
TEMP_MONTHLY_C = {
    6: 34.0, 7: 30.0, 8: 29.0, 9: 30.0, 10: 29.0, 11: 24.0,
}
SOLAR_MONTHLY_MJ = {
    6: 22.0, 7: 14.0, 8: 13.0, 9: 17.0, 10: 20.0, 11: 18.0,
}

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "data" / "interim"


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def _double_logistic(doy: np.ndarray, sow_doy: float, peak_doy: float,
                     ndvi_base: float, ndvi_peak: float) -> np.ndarray:
    """Double-logistic NDVI curve mimicking soybean phenology."""
    ascending = 1.0 / (1.0 + np.exp(-GREENUP_RATE * (doy - (sow_doy + 30))))
    descending = 1.0 / (1.0 + np.exp(SENESCENCE_RATE * (doy - (peak_doy + 35))))
    envelope = ascending * descending
    return ndvi_base + (ndvi_peak - ndvi_base) * envelope


def _evi_from_ndvi(rng: np.random.Generator, ndvi: np.ndarray) -> np.ndarray:
    """Approximate EVI from NDVI (EVI ≈ 0.85·NDVI for moderate LAI)."""
    return np.clip(0.85 * ndvi + rng.normal(0, 0.02, size=ndvi.shape), 0, 1)


def _ndwi_from_ndvi(rng: np.random.Generator, ndvi: np.ndarray, rain_frac: np.ndarray) -> np.ndarray:
    """NDWI loosely tracks canopy water; boosted during heavy rain."""
    return np.clip(0.55 * ndvi + 0.20 * rain_frac
                   + rng.normal(0, 0.03, size=ndvi.shape), -0.3, 0.7)


def _backscatter(rng: np.random.Generator, ndvi: np.ndarray, is_soybean: bool):
    """Sentinel-1 VV/VH backscatter (dB).  VH correlates with biomass."""
    vv = VV_BASE + 3.0 * ndvi + rng.normal(0, 0.6, size=ndvi.shape)
    vh = VH_BASE + 5.5 * ndvi + rng.normal(0, 0.8, size=ndvi.shape)
    if not is_soybean:
        vv += rng.normal(-1.0, 0.5, size=ndvi.shape)
        vh += rng.normal(-1.5, 0.5, size=ndvi.shape)
    return vv, vh


def _cloud_fraction(rng: np.random.Generator, n_times: int, tier: str) -> np.ndarray:
    """Per-timestep cloud fraction for a parcel, shaped by monsoon peak."""
    mu, sigma = CLOUD_TIER_PARAMS[tier]
    base = rng.normal(mu, sigma, size=n_times)
    # Boost cloud during Jul-Aug (timesteps 2-6 roughly)
    monsoon_boost = np.zeros(n_times)
    monsoon_boost[2:7] = 0.15
    return np.clip(base + monsoon_boost, 0.0, 1.0)


def _parcel_yield(rng: np.random.Generator, peak_ndvi: float, integrated_ndvi: float,
                  total_rain_mm: float, is_soybean: bool) -> float:
    """Synthetic yield (t/ha) correlated with VI and weather."""
    if not is_soybean:
        return 0.0
    # Linear model with noise
    y = (0.45 * peak_ndvi
         + 0.30 * (integrated_ndvi / 10.0)
         + 0.10 * (total_rain_mm / 1000.0)
         + rng.normal(0, 0.08))
    return float(np.clip(y, 0.3, 2.2))


def _doy_to_date(year: int, doy: int) -> pd.Timestamp:
    return pd.Timestamp(year=year, month=1, day=1) + pd.Timedelta(days=int(doy) - 1)


# ---------------------------------------------------------------------------
# Main generator
# ---------------------------------------------------------------------------


def generate() -> dict[str, pd.DataFrame]:
    """Generate all synthetic datasets and return them as DataFrames."""

    rng = np.random.default_rng(SEED)
    all_optical_rows: list[dict] = []
    all_sar_rows: list[dict] = []
    all_weather_rows: list[dict] = []
    all_meta_rows: list[dict] = []

    parcel_id = 0

    for year in YEARS:
        # Build DOY time axis for this year
        doys = np.arange(SEASON_START_DOY, SEASON_END_DOY + 1, TIMESTEP_DAYS)
        dates = [_doy_to_date(year, int(d)) for d in doys]
        n_times = len(doys)

        # Year-level rainfall deviation (good / bad monsoon)
        rain_year_factor = rng.uniform(0.80, 1.20)

        for block in BLOCKS:
            # Block-level random shift
            block_yield_shift = rng.normal(0, 0.06)
            block_rain_shift = rng.uniform(-0.10, 0.10)

            for _p in range(PARCELS_PER_BLOCK):
                pid = f"P{parcel_id:04d}"
                parcel_id += 1

                is_soybean = rng.random() < SOYBEAN_FRAC
                crop_label = "soybean" if is_soybean else "non_soybean"

                # Assign cloud-cover tier
                tier_idx = rng.choice(3, p=CLOUD_TIER_PROBS)
                cloud_tier = ["low", "medium", "high"][tier_idx]

                # Sowing & peak DOY
                sow_doy = int(np.clip(rng.normal(SOWING_DOY_MEAN, SOWING_DOY_STD),
                                      SEASON_START_DOY, 210))
                peak_doy = int(np.clip(rng.normal(PEAK_DOY_MEAN, PEAK_DOY_STD),
                                       240, 280))
                ndvi_peak = np.clip(rng.normal(NDVI_PEAK_MEAN, NDVI_PEAK_STD),
                                    0.55, 0.92)
                if not is_soybean:
                    ndvi_peak *= rng.uniform(0.3, 0.6)

                # --- Optical indices ---
                ndvi_clean = _double_logistic(doys, sow_doy, peak_doy,
                                              NDVI_BASE, ndvi_peak)
                # Per-month rainfall fraction for NDWI
                rain_frac = np.array([
                    RAIN_MONTHLY_MM.get(d.month, 10) / 310.0 for d in dates
                ])
                evi_clean = _evi_from_ndvi(rng, ndvi_clean)
                ndwi_clean = _ndwi_from_ndvi(rng, ndvi_clean, rain_frac)

                # Cloud masking: replace cloudy obs with NaN
                cloud_frac = _cloud_fraction(rng, n_times, cloud_tier)
                cloud_mask = rng.random(n_times) < cloud_frac

                ndvi_obs = np.where(cloud_mask, np.nan, ndvi_clean
                                    + rng.normal(0, 0.02, n_times))
                evi_obs = np.where(cloud_mask, np.nan, evi_clean
                                   + rng.normal(0, 0.02, n_times))
                ndwi_obs = np.where(cloud_mask, np.nan, ndwi_clean
                                    + rng.normal(0, 0.02, n_times))

                # --- SAR backscatter (not cloud-affected) ---
                vv, vh = _backscatter(rng, ndvi_clean, is_soybean)

                # --- Weather (parcel-level slight perturbation) ---
                rain_parcel = []
                temp_parcel = []
                solar_parcel = []
                for d in dates:
                    m = d.month
                    r = (RAIN_MONTHLY_MM.get(m, 10) / 30.0 * TIMESTEP_DAYS
                         * rain_year_factor * (1 + block_rain_shift)
                         * rng.uniform(0.6, 1.4))
                    rain_parcel.append(max(r, 0.0))
                    temp_parcel.append(
                        TEMP_MONTHLY_C.get(m, 28) + rng.normal(0, 1.2))
                    solar_parcel.append(
                        SOLAR_MONTHLY_MJ.get(m, 16) * rng.uniform(0.85, 1.15))
                rain_arr = np.array(rain_parcel)

                # --- Yield ---
                integrated_ndvi = float(np.nansum(ndvi_clean))
                total_rain_mm = float(rain_arr.sum())
                parcel_yield = _parcel_yield(
                    rng, float(ndvi_peak), integrated_ndvi, total_rain_mm, is_soybean
                )
                parcel_yield += block_yield_shift

                # --- Collect rows ---
                for t in range(n_times):
                    common = dict(parcel_id=pid, year=year, block=block,
                                  date=dates[t], doy=int(doys[t]))
                    all_optical_rows.append({
                        **common,
                        "ndvi": ndvi_obs[t],
                        "evi": evi_obs[t],
                        "ndwi": ndwi_obs[t],
                        "cloud_fraction": round(cloud_frac[t], 3),
                        "is_cloudy": bool(cloud_mask[t]),
                    })
                    all_sar_rows.append({
                        **common,
                        "vv_db": round(vv[t], 2),
                        "vh_db": round(vh[t], 2),
                    })
                    all_weather_rows.append({
                        **common,
                        "rainfall_mm": round(rain_parcel[t], 1),
                        "temperature_c": round(temp_parcel[t], 1),
                        "solar_radiation_mj": round(solar_parcel[t], 1),
                    })

                sow_date = _doy_to_date(year, sow_doy)
                all_meta_rows.append(dict(
                    parcel_id=pid,
                    year=year,
                    block=block,
                    crop_label=crop_label,
                    sowing_date=sow_date,
                    sowing_doy=sow_doy,
                    cloud_tier=cloud_tier,
                    area_ha=round(rng.uniform(0.5, 8.0), 2),
                    yield_t_per_ha=round(max(parcel_yield, 0.0), 3),
                    lat=round(23.20 + rng.uniform(-0.25, 0.25), 5),
                    lon=round(77.08 + rng.uniform(-0.35, 0.35), 5),
                ))

    # Build DataFrames
    df_optical = pd.DataFrame(all_optical_rows)
    df_sar = pd.DataFrame(all_sar_rows)
    df_weather = pd.DataFrame(all_weather_rows)
    df_meta = pd.DataFrame(all_meta_rows)

    return {
        "optical": df_optical,
        "sar": df_sar,
        "weather": df_weather,
        "parcel_meta": df_meta,
    }


def save(dfs: dict[str, pd.DataFrame], out_dir: Path | None = None) -> None:
    """Write each DataFrame to a Parquet file in *out_dir*."""
    out_dir = out_dir or OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    for name, df in dfs.items():
        path = out_dir / f"{name}.parquet"
        df.to_parquet(path, index=False, engine="pyarrow")
        print(f"  ✓ {path}  ({len(df):,} rows, {df.shape[1]} cols)")


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------

def main() -> None:
    print("╔══════════════════════════════════════════════════════════╗")
    print("║  FasalDrishti — Synthetic Data Generator                ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()
    print(f"  Blocks        : {', '.join(BLOCKS)}")
    print(f"  Parcels/block : {PARCELS_PER_BLOCK}")
    print(f"  Years         : {YEARS}")
    print(f"  Seed          : {SEED}")
    print()

    dfs = generate()

    print("Writing Parquet files …")
    save(dfs)

    # Quick summary
    meta = dfs["parcel_meta"]
    print()
    print("── Summary ──────────────────────────────────────────────")
    print(f"  Total parcels        : {len(meta):,}")
    print(f"  Soybean parcels      : {(meta['crop_label'] == 'soybean').sum():,}")
    print(f"  Mean yield (soybean) : "
          f"{meta.loc[meta['crop_label'] == 'soybean', 'yield_t_per_ha'].mean():.2f} t/ha")
    print(f"  Cloud tiers          : "
          f"{meta['cloud_tier'].value_counts().to_dict()}")
    print()
    for name, df in dfs.items():
        print(f"  {name:15s}  {len(df):>8,} rows  ×  {df.shape[1]} cols")
    print()
    print("Done ✓")


if __name__ == "__main__":
    main()
