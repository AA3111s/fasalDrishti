# FasalDrishti

FasalDrishti explores satellite-based crop monitoring and yield estimation for Sehore district, Madhya Pradesh.

## Run the synthetic checkpoint

Use Python 3.11 or newer and Node.js 20 or newer. The commands below run from the repository root unless noted.

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy pandas scipy scikit-learn xgboost fastapi 'uvicorn[standard]' sqlalchemy geoalchemy2 psycopg2-binary
.\.venv\Scripts\python.exe -m src.models.checkpoint
.\.venv\Scripts\python.exe -m uvicorn src.api.main:app --port 8010
```

On macOS or Linux:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy pandas scipy scikit-learn xgboost-cpu fastapi 'uvicorn[standard]' sqlalchemy geoalchemy2 psycopg2-binary
python -m src.models.checkpoint
python -m uvicorn src.api.main:app --port 8010
```

In a second terminal, start the dashboard.

```sh
cd frontend
npm ci
npm run dev -- --host 127.0.0.1 --port 5173 --strictPort --no-open
```

Open [the checkpoint dashboard](http://127.0.0.1:5173/checkpoint). The demo runs without Earth Engine credentials or PostGIS. Generate the results again after changing the model or inputs. The API reads the generated `data/interim/checkpoint.json` on each request.

## What the demo measures

The pipeline aligns simulated optical, radar, and weather observations, fills optical gaps, and extracts seasonal features. XGBoost trains on Kharif 2021–2022 soybean parcels and evaluates against synthetic Kharif 2023 yield labels. A separate rule flags parcels whose peak NDVI is below the training-period 10th percentile for their block. Simulated parcel locations, full-season inputs, and synthetic labels limit this demo to pipeline testing.

See the [checkpoint report](reports/weekly/40-percent-checkpoint.md) for results. To run the integration test, install `pytest` and `httpx`, then run `python -m pytest`.
