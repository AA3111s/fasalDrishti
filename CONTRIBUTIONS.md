# FasalDrishti — Contributions & Workstream Map

## Workstream Assignments

| # | Workstream | Description | Lead | Members |
|---|-----------|-------------|------|---------|
| 1 | **Data Ingestion** | Sentinel-1/2 acquisition via GEE, cloud masking, compositing | _TBD_ | _TBD_ |
| 2 | **SAR Processing** | Speckle filtering, backscatter computation, VV/VH features | _TBD_ | _TBD_ |
| 3 | **Phenology & Indices** | NDVI/EVI time-series, smoothing, phenometric extraction | _TBD_ | _TBD_ |
| 4 | **ML Modelling** | XGBoost & LSTM training, hyper-parameter tuning, MLflow tracking | _TBD_ | _TBD_ |
| 5 | **Anomaly Detection** | Z-score analysis, Isolation Forest, spatial clustering | _TBD_ | _TBD_ |
| 6 | **Backend / API** | FastAPI endpoints, PostGIS integration, data serving | _TBD_ | _TBD_ |
| 7 | **Frontend Dashboard** | React/Next.js map UI, charts, alert panels | _TBD_ | _TBD_ |
| 8 | **Ground Truth & Validation** | Field-data collection, accuracy assessment, reporting | _TBD_ | _TBD_ |

---

## How to Claim a Workstream

1. Open a PR that edits this file, replacing _TBD_ with your name.
2. Tag the project lead for review.
3. Once merged, you own that workstream's deliverables for the current sprint.

## Contribution Guidelines

- **Branching**: Create feature branches named `ws<#>/<short-description>` (e.g., `ws1/gee-ingest`).
- **Commits**: Use conventional commits (`feat:`, `fix:`, `docs:`, `refactor:`).
- **Code review**: Every PR requires at least one approval before merge.
- **Testing**: Add or update tests for any code changes in `tests/`.
- **Documentation**: Update relevant docstrings and `docs/` when interfaces change.

## Weekly Sync

- **When**: Every Monday, 9:00 PM IST
- **Minutes**: Stored in `docs/minutes/`
- **Reports**: Stored in `reports/weekly/`
