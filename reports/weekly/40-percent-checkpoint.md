# FasalDrishti synthetic checkpoint

The demo runs from simulated optical, radar, and weather time series through seasonal feature extraction, XGBoost yield prediction, and a FastAPI endpoint. The React checkpoint page displays block-level yield comparisons, a parcel map, a seasonal time-series chart, and low-NDVI flags.

## Holdout results

The model trained on 345 synthetic soybean parcels from Kharif 2021–2022 and was evaluated on 172 synthetic parcels from Kharif 2023 across five Sehore blocks.

| Metric | Value |
| --- | ---: |
| XGBoost RMSE | 0.1236 t/ha |
| XGBoost MAE | 0.0970 t/ha |
| XGBoost R² | −0.3378 |
| Training-mean baseline RMSE | 0.1268 t/ha |
| Low-NDVI flags | 18 |

XGBoost slightly beat the training-mean predictor on RMSE. Negative R² means its squared error exceeded that of a constant equal to the holdout mean, which would be unknown at prediction time.

The seasonal features use observations across the full season. The results measure a synthetic workflow and do not establish real-world yield accuracy, early-season forecasting, or verified crop loss. Real imagery and field labels are still needed for those evaluations.

Follow the [README](../../README.md) to regenerate the results and open the demo.
