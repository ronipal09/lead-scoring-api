"""Automated tests for lead-scoring-api endpoints, validation, artifacts, and explanations."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.config import Settings, ThresholdConfig
from app.main import create_app
from app.predictor import categorize_lead

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "lead_scoring_model.joblib"
METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"


def _compute_reference_linear_explanation(pipeline: Any, lead: dict[str, Any]) -> tuple[float, dict[str, float]]:
    """Independently compute baseline and per-feature log-odds contributions from the pipeline."""
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    feature_order = list(preprocessor.feature_names_in_)

    row = {k: (np.nan if v is None else v) for k, v in lead.items()}
    frame = pd.DataFrame([row], columns=feature_order)
    for col in feature_order:
        frame[col] = frame[col].astype(object if col == "source" else float)

    transformed_row = np.asarray(preprocessor.transform(frame)[0], dtype=float)
    background = np.asarray(pipeline.explanation_background_, dtype=float)
    coef = np.asarray(classifier.coef_[0], dtype=float)
    baseline = float(classifier.intercept_[0] + coef @ background)
    raw = coef * (transformed_row - background)

    totals = {feature: 0.0 for feature in feature_order}
    for transformed_name, contrib in zip(preprocessor.get_feature_names_out(), raw):
        prefix, name = str(transformed_name).split("__", 1)
        if prefix == "num":
            original = name
        else:
            original = next(
                f for f in ("requested_demo", "source") if name == f or name.startswith(f"{f}_")
            )
        totals[original] += float(contrib)
    return baseline, totals


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _valid_lead(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "age": 36,
        "income": 90000,
        "website_visits": 12,
        "emails_opened": 8,
        "pages_viewed": 35,
        "days_since_last_contact": 3,
        "requested_demo": 1,
        "source": "referral",
    }
    payload.update(overrides)
    return payload


@pytest.fixture(scope="module")
def real_client() -> TestClient:
    """TestClient backed by the real exported artifacts in artifacts/."""
    assert MODEL_PATH.is_file(), f"Expected real model artifact at {MODEL_PATH}"
    app = create_app(Settings(artifacts_dir=ARTIFACTS_DIR, top_features=5))
    with TestClient(app) as client:
        yield client


def test_root_returns_api_name_and_version(real_client: TestClient) -> None:
    response = real_client.get("/")
    assert response.status_code == 200
    body = response.json()
    assert body == {"api_name": "Lead Scoring API", "api_version": "1.0.0"}


def test_root_respects_custom_settings(tmp_path: Path) -> None:
    app = create_app(
        Settings(api_name="Custom Lead API", api_version="2.3.4", artifacts_dir=tmp_path)
    )
    with TestClient(app) as client:
        response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"api_name": "Custom Lead API", "api_version": "2.3.4"}


def test_health_ok_when_model_loaded(real_client: TestClient) -> None:
    response = real_client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_model_info_matches_exported_artifacts(real_client: TestClient) -> None:
    expected_metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    expected_metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    response = real_client.get("/model-info")
    assert response.status_code == 200
    body = response.json()

    assert body["model_name"] == expected_metadata["model_name"]
    assert body["model_version"] == expected_metadata["model_version"]
    assert body["selected_model"] == expected_metadata["selected_model"]
    assert body["feature_names"] == expected_metadata["feature_names"]
    assert body["training_date"] == expected_metadata["training_date"]
    assert body["dataset_type"] == expected_metadata["dataset_type"]
    assert body["evaluation_metrics"] == pytest.approx(expected_metrics, rel=0, abs=1e-12)
    assert body["thresholds"] == {"hot_min": 0.70, "warm_min": 0.40}


def test_predict_matches_real_model_and_nullable_fields(real_client: TestClient) -> None:
    pipeline = joblib.load(MODEL_PATH)
    feature_order = list(pipeline.named_steps["preprocessor"].feature_names_in_)

    samples = [
        _valid_lead(),
        _valid_lead(age=24, income=30000, website_visits=1, emails_opened=0, pages_viewed=2, days_since_last_contact=75, requested_demo=0, source="advertisement"),
        _valid_lead(age=None, income=None, emails_opened=None, source=None),
    ]

    probabilities: list[float] = []
    for sample in samples:
        response = real_client.post("/predict", json=sample)
        assert response.status_code == 200
        body = response.json()

        row = {k: (np.nan if v is None else v) for k, v in sample.items()}
        frame = pd.DataFrame([row], columns=feature_order)
        for col in feature_order:
            if col == "source":
                frame[col] = frame[col].astype(object)
            else:
                frame[col] = frame[col].astype(float)
        expected_prob = float(pipeline.predict_proba(frame)[0, 1])

        assert body["conversion_probability"] == pytest.approx(expected_prob, rel=0, abs=1e-12)
        assert body["lead_score"] == round(expected_prob * 100.0, 2)
        assert 0.0 <= body["lead_score"] <= 100.0
        assert body["lead_category"] == categorize_lead(expected_prob, ThresholdConfig())
        assert body["thresholds"] == {"hot_min": 0.70, "warm_min": 0.40}
        assert len(body["top_features"]) == 5
        probabilities.append(body["conversion_probability"])

    # Strong lead must score higher than stale lead (proves real model, not hardcoded)
    assert probabilities[0] > probabilities[1]


def test_explanation_matches_reference_and_log_odds_identity() -> None:
    pipeline = joblib.load(MODEL_PATH)

    # Request all 8 features so we can assert the exact additive decomposition identity
    app = create_app(Settings(artifacts_dir=ARTIFACTS_DIR, top_features=8))
    lead = _valid_lead(age=51, income=75000, website_visits=4, emails_opened=2, pages_viewed=9, days_since_last_contact=60, requested_demo=1, source="website")
    expected_baseline, expected_contribs = _compute_reference_linear_explanation(pipeline, lead)
    expected_total_abs = sum(abs(v) for v in expected_contribs.values()) or 1.0
    expected_ranked = sorted(expected_contribs.items(), key=lambda item: abs(item[1]), reverse=True)

    with TestClient(app) as client:
        response = client.post("/predict", json=lead)

    assert response.status_code == 200
    body = response.json()

    assert body["explanation_scale"] == "log_odds"
    assert body["baseline"] == pytest.approx(expected_baseline, rel=0, abs=1e-12)
    assert body["baseline_probability"] == pytest.approx(
        _sigmoid(expected_baseline), rel=0, abs=1e-12
    )

    returned_features = body["top_features"]
    assert len(returned_features) == 8
    assert [f["feature"] for f in returned_features] == [name for name, _ in expected_ranked]

    for actual_item, (expected_name, expected_value) in zip(returned_features, expected_ranked):
        expected_dir = (
            "increases" if expected_value > 0 else "decreases" if expected_value < 0 else "neutral"
        )
        assert actual_item["value"] == lead[expected_name]
        assert actual_item["contribution"] == pytest.approx(expected_value, rel=0, abs=1e-12)
        assert actual_item["direction"] == expected_dir
        assert actual_item["relative_contribution"] == pytest.approx(
            abs(expected_value) / expected_total_abs, rel=0, abs=1e-12
        )
        text = actual_item["explanation"].lower()
        assert "model baseline" in text
        if actual_item["direction"] == "increases":
            assert "increases" in text
        elif actual_item["direction"] == "decreases":
            assert "decreases" in text
        else:
            assert "no effect" in text

    # Exact additive identity: sigmoid(baseline + sum(contributions)) == probability
    reconstructed_logit = body["baseline"] + sum(f["contribution"] for f in returned_features)
    assert _sigmoid(reconstructed_logit) == pytest.approx(
        body["conversion_probability"], rel=0, abs=1e-12
    )


def test_explanation_notes_imputed_missing_value() -> None:
    app = create_app(Settings(artifacts_dir=ARTIFACTS_DIR, top_features=8))
    lead = _valid_lead(income=None, source=None)
    with TestClient(app) as client:
        response = client.post("/predict", json=lead)
    assert response.status_code == 200
    by_name = {item["feature"]: item for item in response.json()["top_features"]}
    assert "missing (imputed by pipeline)" in by_name["income"]["explanation"]
    assert "missing (imputed by pipeline)" in by_name["source"]["explanation"]


def test_configurable_thresholds_change_category() -> None:
    lead = _valid_lead()
    low_thresholds = ThresholdConfig(hot_min=0.99, warm_min=0.95)
    high_thresholds = ThresholdConfig(hot_min=0.10, warm_min=0.05)

    with TestClient(
        create_app(Settings(artifacts_dir=ARTIFACTS_DIR, thresholds=low_thresholds))
    ) as client_low:
        resp_low = client_low.post("/predict", json=lead)
    assert resp_low.status_code == 200
    prob = resp_low.json()["conversion_probability"]
    if prob < 0.95:
        assert resp_low.json()["lead_category"] == "Cold"
    assert resp_low.json()["thresholds"] == {"hot_min": 0.99, "warm_min": 0.95}

    with TestClient(
        create_app(Settings(artifacts_dir=ARTIFACTS_DIR, thresholds=high_thresholds))
    ) as client_high:
        resp_high = client_high.post("/predict", json=lead)
    assert resp_high.status_code == 200
    if prob >= 0.10:
        assert resp_high.json()["lead_category"] == "Hot"
    assert resp_high.json()["thresholds"] == {"hot_min": 0.10, "warm_min": 0.05}


@pytest.mark.parametrize(
    ("hot_min", "warm_min"),
    [
        (0.40, 0.70),
        (0.50, 0.50),
        (-0.1, 0.2),
        (1.1, 0.4),
        (float("nan"), 0.4),
    ],
)
def test_invalid_threshold_config_rejected(hot_min: float, warm_min: float) -> None:
    with pytest.raises(ValueError):
        ThresholdConfig(hot_min=hot_min, warm_min=warm_min)


@pytest.mark.parametrize(
    "bad_override",
    [
        {"age": 17},
        {"age": 101},
        {"age": 30.5},
        {"age": "30"},
        {"age": True},
        {"income": -1},
        {"income": 10_000_001},
        {"income": False},
        {"website_visits": -1},
        {"website_visits": 10_001},
        {"website_visits": None},
        {"emails_opened": -1},
        {"emails_opened": 10_001},
        {"pages_viewed": -1},
        {"pages_viewed": 100_001},
        {"pages_viewed": None},
        {"days_since_last_contact": -1},
        {"days_since_last_contact": 3651},
        {"days_since_last_contact": None},
        {"requested_demo": 2},
        {"requested_demo": -1},
        {"requested_demo": True},
        {"requested_demo": None},
        {"source": "social_media"},
        {"source": 123},
        {"unexpected_extra_field": 42},
    ],
)
def test_predict_rejects_invalid_inputs(
    real_client: TestClient, bad_override: dict[str, Any]
) -> None:
    response = real_client.post("/predict", json=_valid_lead(**bad_override))
    assert response.status_code == 422


def test_predict_rejects_missing_required_field(real_client: TestClient) -> None:
    payload = _valid_lead()
    del payload["pages_viewed"]
    response = real_client.post("/predict", json=payload)
    assert response.status_code == 422


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_predict_rejects_non_finite_json_number(real_client: TestClient, token: str) -> None:
    raw = json.dumps(_valid_lead()).replace("90000", token)
    response = real_client.post(
        "/predict", content=raw, headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 422


def test_missing_artifacts_handled_gracefully_without_leaking_paths(tmp_path: Path) -> None:
    app = create_app(Settings(artifacts_dir=tmp_path))
    secret_path = str(tmp_path)

    with TestClient(app) as client:
        root_resp = client.get("/")
        assert root_resp.status_code == 200

        health_resp = client.get("/health")
        assert health_resp.status_code == 503
        assert health_resp.json()["model_loaded"] is False
        assert health_resp.json()["status"] == "unavailable"
        assert secret_path not in health_resp.text

        predict_resp = client.post("/predict", json=_valid_lead())
        assert predict_resp.status_code == 503
        assert secret_path not in predict_resp.text

        info_resp = client.get("/model-info")
        assert info_resp.status_code == 503
        assert secret_path not in info_resp.text


def test_corrupt_model_file_returns_503_without_leaking_internals(tmp_path: Path) -> None:
    corrupt_model = tmp_path / "lead_scoring_model.joblib"
    corrupt_model.write_bytes(b"not-a-valid-joblib-pickle")

    app = create_app(Settings(artifacts_dir=tmp_path))
    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 503
        assert health_resp.json()["model_loaded"] is False
        assert str(tmp_path) not in health_resp.text

        predict_resp = client.post("/predict", json=_valid_lead())
        assert predict_resp.status_code == 503
        assert str(tmp_path) not in predict_resp.text
        assert "pickle" not in predict_resp.text.lower()


def test_model_info_returns_503_when_metrics_missing(tmp_path: Path) -> None:
    shutil.copy2(MODEL_PATH, tmp_path / "lead_scoring_model.joblib")
    shutil.copy2(METADATA_PATH, tmp_path / "model_metadata.json")
    # Deliberately omit metrics.json

    app = create_app(Settings(artifacts_dir=tmp_path))
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.post("/predict", json=_valid_lead()).status_code == 200
        info_resp = client.get("/model-info")
        assert info_resp.status_code == 503
        assert str(tmp_path) not in info_resp.text


@pytest.mark.parametrize("bad_name", ["../secret.joblib", "sub/model.joblib", "sub\\model.joblib", "..", ""])
def test_artifact_filename_traversal_rejected(tmp_path: Path, bad_name: str) -> None:
    with pytest.raises(ValueError):
        Settings(artifacts_dir=tmp_path, model_filename=bad_name)


@pytest.mark.parametrize("bad_level", ["TRACE", "VERBOSE", ""])
def test_invalid_log_level_rejected(tmp_path: Path, bad_level: str) -> None:
    with pytest.raises(ValueError):
        Settings(artifacts_dir=tmp_path, log_level=bad_level)


def test_log_level_normalized_to_uppercase(tmp_path: Path) -> None:
    cfg = Settings(artifacts_dir=tmp_path, log_level="debug")
    assert cfg.log_level == "DEBUG"


def test_model_info_returns_503_when_metrics_invalid(tmp_path: Path) -> None:
    shutil.copy2(MODEL_PATH, tmp_path / "lead_scoring_model.joblib")
    shutil.copy2(METADATA_PATH, tmp_path / "model_metadata.json")
    (tmp_path / "metrics.json").write_text('{"accuracy": "bad"}', encoding="utf-8")

    app = create_app(Settings(artifacts_dir=tmp_path))
    with TestClient(app) as client:
        info_resp = client.get("/model-info")
        assert info_resp.status_code == 503
        assert str(tmp_path) not in info_resp.text
