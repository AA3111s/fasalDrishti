"""Run the synthetic soybean checkpoint and export results for the API."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
from sklearn.metrics import mean_squared_error

from data.synthetic.generate_synthetic_data import generate
from src.config import PATHS
from src.ingest.gap_filling import linear_interpolation
from src.models.feature_engineering import extract_seasonal_features
from src.models.xgboost_baseline import SoybeanYieldXGBoost

ARTIFACT_NAME = "checkpoint.json"
HOLDOUT_YEAR = 2023
KEYS = ["parcel_id", "year", "block", "date", "doy"]


def build_checkpoint() -> dict:
    data = generate()
    series = (
        data["optical"].merge(data["sar"], on=KEYS, validate="one_to_one")
        .merge(data["weather"], on=KEYS, validate="one_to_one")
        .sort_values("date")
    )
    metadata = data["parcel_meta"].query("crop_label == 'soybean'").set_index("parcel_id")
    series = series[series["parcel_id"].isin(metadata.index)].copy()
    series[["ndvi", "evi"]] = series.groupby("parcel_id")[["ndvi", "evi"]].transform(
        linear_interpolation
    )
    # A fully clouded parcel has no optical signal to interpolate.
    usable = series.dropna(subset=["ndvi", "evi"])["parcel_id"].unique()
    series = series[series["parcel_id"].isin(usable)]
    features = pd.DataFrame.from_dict(
        {
            parcel: extract_seasonal_features(
                rows.ndvi.to_numpy(),
                rows.evi.to_numpy(),
                {"vv": rows.vv_db.to_numpy(), "vh": rows.vh_db.to_numpy()},
                {
                    "rainfall": rows.rainfall_mm.to_numpy(),
                    "temperature": rows.temperature_c.to_numpy(),
                    "cloud_cover": rows.cloud_fraction.to_numpy(),
                },
            )
            for parcel, rows in series.groupby("parcel_id")
        },
        orient="index",
    )
    parcels = metadata.loc[features.index].copy()
    train = parcels.year < HOLDOUT_YEAR
    test = parcels.year == HOLDOUT_YEAR
    target = parcels.yield_t_per_ha
    model = SoybeanYieldXGBoost({"n_jobs": 2, "n_estimators": 100, "max_depth": 4})
    model.train(features.loc[train], target.loc[train])
    metrics = model.evaluate(features.loc[test], target.loc[test])
    mean_baseline = [float(target.loc[train].mean())] * int(test.sum())
    baseline_rmse = mean_squared_error(target.loc[test], mean_baseline) ** 0.5

    held_out = parcels.loc[test, ["block", "lat", "lon", "yield_t_per_ha"]].rename(
        columns={"yield_t_per_ha": "actual"}
    )
    held_out["predicted"] = model.predict(features.loc[test])
    held_out["peak_ndvi"] = features.loc[test, "peak_ndvi"]
    thresholds = features.loc[train, "peak_ndvi"].groupby(parcels.loc[train, "block"]).quantile(0.1)
    held_out["flagged"] = held_out.peak_ndvi < held_out.block.map(thresholds)
    blocks = held_out.groupby("block")[["actual", "predicted"]].mean().round(3).reset_index()
    trajectory = (
        series.loc[series.parcel_id.isin(held_out.index)]
        .groupby("date")[["ndvi", "vh_db"]].mean().round(3)
        .rename(columns={"vh_db": "vh"}).reset_index()
    )
    trajectory["date"] = trajectory["date"].dt.strftime("%b %d")
    held_out.index.name = "parcel_id"
    return {
        "source": "synthetic",
        "year": HOLDOUT_YEAR,
        "train_count": int(train.sum()),
        "test_count": int(test.sum()),
        "metrics": {name: round(metrics[name], 4) for name in ("rmse", "mae", "r2")},
        "baseline_rmse": round(float(baseline_rmse), 4),
        "blocks": blocks.to_dict("records"),
        "parcels": held_out.round(4).reset_index().to_dict("records"),
        "trajectory": trajectory.to_dict("records"),
    }


def main() -> None:
    result = build_checkpoint()
    destination = PATHS.data_interim / ARTIFACT_NAME
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=destination.parent, delete=False) as f:
        staging = Path(f.name)
        try:
            json.dump(result, f, allow_nan=False)
            f.close()
            staging.replace(destination)
        finally:
            staging.unlink(missing_ok=True)
    print(f"Wrote {destination}")
    print(
        f"Synthetic {result['year']} holdout ({result['test_count']} parcels): "
        f"{result['metrics']}"
    )


if __name__ == "__main__":
    main()
