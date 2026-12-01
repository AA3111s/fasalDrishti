import json

from fastapi.testclient import TestClient

from src.api.main import app
from src.config import PATHS
from src.models.checkpoint import ARTIFACT_NAME, build_checkpoint


def test_checkpoint_pipeline_and_api(tmp_path, monkeypatch):
    monkeypatch.setattr(PATHS, "data_interim", tmp_path)
    client = TestClient(app)
    assert client.get("/api/checkpoint").status_code == 503

    result = build_checkpoint()
    assert result["source"] == "synthetic"
    assert result["year"] == 2023
    assert result["train_count"] > result["test_count"] > 0
    assert result["test_count"] == len(result["parcels"])
    assert len(result["blocks"]) == 5
    assert len(result["trajectory"]) == 16
    assert result["metrics"]["rmse"] > 0
    assert any(parcel["flagged"] for parcel in result["parcels"])

    (tmp_path / ARTIFACT_NAME).write_text(json.dumps(result, allow_nan=False), encoding="utf-8")
    response = client.get("/api/checkpoint")
    assert response.status_code == 200
    assert response.json() == result
