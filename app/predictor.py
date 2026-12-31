"""Model loading, prediction, categorization, and feature explanation service."""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from app.config import Settings, ThresholdConfig
from app.schemas import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    ContributionDirection,
    ExplanationScale,
    FeatureContribution,
    LeadCategory,
    LeadFeaturesRequest,
    ModelInfoResponse,
    PredictionResponse,
    ThresholdsResponse,
)

logger = logging.getLogger(__name__)


class PredictorError(Exception):
    """Base error for controlled, client-safe predictor failures."""


class ModelNotLoadedError(PredictorError):
    """Raised when the trained model artifact is missing or failed to load."""


class ModelInfoUnavailableError(PredictorError):
    """Raised when model metadata or evaluation metrics artifacts are unavailable."""


class ModelInferenceError(PredictorError):
    """Raised when scoring or explaining a lead fails unexpectedly."""


def _sigmoid(value: float) -> float:
    """Numerically stable logistic sigmoid."""
    if value >= 0:
        exp_neg = math.exp(-value)
        return 1.0 / (1.0 + exp_neg)
    exp_pos = math.exp(value)
    return exp_pos / (1.0 + exp_pos)


def categorize_lead(probability: float, thresholds: ThresholdConfig) -> LeadCategory:
    """Map conversion probability to Hot, Warm, or Cold using configured thresholds."""
    if probability >= thresholds.hot_min:
        return "Hot"
    if probability >= thresholds.warm_min:
        return "Warm"
    return "Cold"


def _original_feature_name(transformed_name: str) -> str:
    """Map a ColumnTransformer output name back to its original input feature."""
    if "__" not in transformed_name:
        raise ModelInferenceError("Unsupported preprocessor feature naming format.")
    prefix, raw_name = transformed_name.split("__", 1)
    if prefix == "num":
        return raw_name
    for feature in CATEGORICAL_FEATURES:
        if raw_name == feature or raw_name.startswith(f"{feature}_"):
            return feature
    raise ModelInferenceError("Unable to map transformed feature to original feature.")


def _forest_contributions(model: Any, transformed_row: np.ndarray) -> tuple[float, np.ndarray]:
    """Compute exact tree-path feature contributions averaged across a forest."""
    contributions = np.zeros(len(transformed_row), dtype=float)
    baseline = 0.0
    x32 = transformed_row.astype(np.float32)  # scikit-learn trees compare in float32
    for estimator in model.estimators_:
        tree = estimator.tree_
        values = tree.value[:, 0, :]
        probs = values[:, 1] / values.sum(axis=1)
        node = 0
        baseline += float(probs[0])
        while tree.children_left[node] != -1:
            feature_idx = int(tree.feature[node])
            if x32[feature_idx] <= tree.threshold[node]:
                child = int(tree.children_left[node])
            else:
                child = int(tree.children_right[node])
            contributions[feature_idx] += float(probs[child] - probs[node])
            node = child
    n_trees = len(model.estimators_)
    return baseline / n_trees, contributions / n_trees


def _format_feature_explanation(
    feature: str,
    value: int | float | str | None,
    contribution: float,
    direction: ContributionDirection,
    scale: ExplanationScale,
) -> str:
    """Produce a clear human-readable explanation relative to the model baseline."""
    unit = "log-odds" if scale == "log_odds" else "probability"
    display_value = "missing (imputed by pipeline)" if value is None else repr(value)
    if direction == "increases":
        return (
            f"{feature}={display_value} increases conversion likelihood relative "
            f"to the model baseline ({contribution:+.4f} {unit})."
        )
    if direction == "decreases":
        return (
            f"{feature}={display_value} decreases conversion likelihood relative "
            f"to the model baseline ({contribution:+.4f} {unit})."
        )
    return (
        f"{feature}={display_value} has no effect on conversion likelihood relative "
        f"to the model baseline (0.0000 {unit})."
    )


def _read_json_object(path: Path, artifact_label: str) -> dict[str, Any]:
    """Read and validate a JSON object artifact without leaking paths to callers."""
    if not path.is_file():
        logger.error("Required %s artifact is missing at %s", artifact_label, path)
        raise ModelInfoUnavailableError(f"Required {artifact_label} artifact is unavailable.")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        logger.exception("Failed to read %s artifact at %s", artifact_label, path)
        raise ModelInfoUnavailableError(f"Required {artifact_label} artifact could not be loaded.")
    if not isinstance(data, dict):
        logger.error("Artifact %s at %s did not contain a JSON object", artifact_label, path)
        raise ModelInfoUnavailableError(f"Required {artifact_label} artifact is invalid.")
    return data


def _extract_numeric_metrics(raw_metrics: dict[str, Any]) -> dict[str, float]:
    """Validate that exported metrics are real finite numeric values."""
    if not raw_metrics:
        raise ModelInfoUnavailableError("Evaluation metrics artifact is empty.")
    metrics: dict[str, float] = {}
    for key, value in raw_metrics.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            logger.error("Non-numeric metric value found for key '%s'", key)
            raise ModelInfoUnavailableError("Evaluation metrics artifact contains invalid values.")
        numeric_value = float(value)
        if not math.isfinite(numeric_value):
            logger.error("Non-finite metric value found for key '%s'", key)
            raise ModelInfoUnavailableError("Evaluation metrics artifact contains invalid values.")
        metrics[str(key)] = numeric_value
    return metrics


@dataclass
class ExplanationResult:
    """Internal result of feature contribution analysis for one lead."""

    scale: ExplanationScale
    baseline: float
    baseline_probability: float
    contributions: dict[str, float]


class LeadScoringPredictor:
    """Loads exported model artifacts and serves validated predictions and explanations."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._pipeline: Any | None = None
        self._feature_order: tuple[str, ...] = ALL_FEATURES
        self._model_metadata: dict[str, Any] | None = None
        self._metrics: dict[str, float] | None = None

    @property
    def is_model_loaded(self) -> bool:
        """Return True only when the trained pipeline artifact loaded successfully."""
        return self._pipeline is not None

    @property
    def thresholds(self) -> ThresholdConfig:
        """Return active lead-category probability thresholds."""
        return self._settings.thresholds

    @property
    def model_version(self) -> str:
        """Return the model version from metadata, or 'unknown' if unavailable."""
        if self._model_metadata and isinstance(self._model_metadata.get("model_version"), str):
            return self._model_metadata["model_version"]
        return "unknown"

    def load_artifacts(self) -> None:
        """Attempt to load the trained pipeline, model metadata, and metrics artifacts.

        Missing or unreadable files are logged server-side and leave the corresponding
        state unloaded so endpoints can return safe HTTP 503 responses instead of
        crashing or fabricating data.
        """
        self._load_pipeline()
        self._load_metadata()
        self._load_metrics()

    def _load_pipeline(self) -> None:
        model_path = self._settings.model_path
        if not model_path.is_file():
            logger.error("Model artifact not found at %s", model_path)
            self._pipeline = None
            return

        try:
            pipeline = joblib.load(model_path)
        except Exception:
            logger.exception("Failed to deserialize model artifact at %s", model_path)
            self._pipeline = None
            return

        if not (
            hasattr(pipeline, "predict_proba")
            and hasattr(pipeline, "named_steps")
            and "preprocessor" in pipeline.named_steps
            and "classifier" in pipeline.named_steps
        ):
            logger.error("Loaded artifact at %s is not a valid scoring pipeline.", model_path)
            self._pipeline = None
            return

        preprocessor = pipeline.named_steps["preprocessor"]
        if hasattr(preprocessor, "feature_names_in_"):
            expected = tuple(str(name) for name in preprocessor.feature_names_in_)
            if set(expected) != set(ALL_FEATURES):
                logger.error(
                    "Pipeline feature set %s does not match API schema %s.",
                    expected,
                    ALL_FEATURES,
                )
                self._pipeline = None
                return
            self._feature_order = expected
        else:
            self._feature_order = ALL_FEATURES

        self._pipeline = pipeline
        logger.info("Loaded trained lead scoring model pipeline successfully.")

    def _load_metadata(self) -> None:
        try:
            metadata = _read_json_object(
                self._settings.model_metadata_path, "model metadata"
            )
            if not isinstance(metadata.get("model_version"), str) or not isinstance(
                metadata.get("feature_names"), list
            ):
                logger.error("Model metadata artifact is missing required fields.")
                self._model_metadata = None
                return
            self._model_metadata = metadata
        except ModelInfoUnavailableError:
            self._model_metadata = None

    def _load_metrics(self) -> None:
        try:
            raw_metrics = _read_json_object(
                self._settings.metrics_path, "evaluation metrics"
            )
            self._metrics = _extract_numeric_metrics(raw_metrics)
        except ModelInfoUnavailableError:
            self._metrics = None

    def _build_feature_frame(self, lead_data: dict[str, Any]) -> pd.DataFrame:
        """Convert validated lead payload into a 1-row DataFrame matching training order and dtypes."""
        row: dict[str, Any] = {}
        for name in self._feature_order:
            value = lead_data[name]
            if value is None:
                row[name] = np.nan
            elif name == "source":
                row[name] = value
            else:
                row[name] = float(value)

        frame = pd.DataFrame([row], columns=list(self._feature_order))
        numeric_cols = [c for c in (*NUMERIC_FEATURES, "requested_demo") if c in frame.columns]
        frame[numeric_cols] = frame[numeric_cols].astype(float)
        if "source" in frame.columns:
            frame["source"] = frame["source"].astype(object)
        return frame

    def explain(self, frame: pd.DataFrame) -> ExplanationResult:
        """Compute baseline and per-original-feature contributions using the trained pipeline."""
        if self._pipeline is None:
            raise ModelNotLoadedError("Model artifact is not loaded.")

        preprocessor = self._pipeline.named_steps["preprocessor"]
        classifier = self._pipeline.named_steps["classifier"]

        transformed = preprocessor.transform(frame)
        transformed_row = np.asarray(transformed[0], dtype=float)
        transformed_names = preprocessor.get_feature_names_out()

        if hasattr(classifier, "coef_"):
            background = getattr(self._pipeline, "explanation_background_", None)
            if background is None:
                logger.error("Loaded linear pipeline is missing explanation_background_.")
                raise ModelInferenceError("Model explanation baseline is unavailable.")
            background_arr = np.asarray(background, dtype=float)
            coef = np.asarray(classifier.coef_[0], dtype=float)
            if background_arr.shape != transformed_row.shape or coef.shape != transformed_row.shape:
                logger.error("Feature dimension mismatch between pipeline and background baseline.")
                raise ModelInferenceError("Failed to compute feature explanations.")
            baseline = float(classifier.intercept_[0] + coef @ background_arr)
            baseline_probability = _sigmoid(baseline)
            raw_contributions = coef * (transformed_row - background_arr)
            scale: ExplanationScale = "log_odds"
        elif hasattr(classifier, "estimators_"):
            baseline, raw_contributions = _forest_contributions(classifier, transformed_row)
            baseline_probability = float(baseline)
            scale = "probability"
        else:
            logger.error("Unsupported classifier type for explanations: %s", type(classifier).__name__)
            raise ModelInferenceError("Feature explanations are not supported for this model type.")

        totals: dict[str, float] = {feature: 0.0 for feature in self._feature_order}
        for transformed_name, contribution in zip(transformed_names, raw_contributions):
            original_name = _original_feature_name(str(transformed_name))
            totals[original_name] += float(contribution)

        return ExplanationResult(
            scale=scale,
            baseline=baseline,
            baseline_probability=baseline_probability,
            contributions=totals,
        )

    def predict(self, lead: LeadFeaturesRequest) -> PredictionResponse:
        """Predict conversion probability, score, category, and feature explanations."""
        if self._pipeline is None:
            raise ModelNotLoadedError("Model artifact is not loaded.")

        lead_data = lead.model_dump()
        try:
            frame = self._build_feature_frame(lead_data)
            probabilities = self._pipeline.predict_proba(frame)
            probability = float(probabilities[0, 1])
            if not math.isfinite(probability) or not (0.0 <= probability <= 1.0):
                raise ModelInferenceError("Model returned an invalid probability value.")
            explanation = self.explain(frame)
        except PredictorError:
            raise
        except Exception as exc:
            logger.exception("Prediction failed unexpectedly.")
            raise ModelInferenceError("Prediction could not be completed.") from exc

        total_abs = sum(abs(v) for v in explanation.contributions.values()) or 1.0
        ranked = sorted(
            explanation.contributions.items(),
            key=lambda item: abs(item[1]),
            reverse=True,
        )[: self._settings.top_features]

        top_features: list[FeatureContribution] = []
        for feature_name, value in ranked:
            direction: ContributionDirection = (
                "increases" if value > 0 else "decreases" if value < 0 else "neutral"
            )
            input_value = lead_data[feature_name]
            top_features.append(
                FeatureContribution(
                    feature=feature_name,
                    value=input_value,
                    contribution=value,
                    direction=direction,
                    relative_contribution=abs(value) / total_abs,
                    explanation=_format_feature_explanation(
                        feature=feature_name,
                        value=input_value,
                        contribution=value,
                        direction=direction,
                        scale=explanation.scale,
                    ),
                )
            )

        return PredictionResponse(
            conversion_probability=probability,
            lead_score=round(probability * 100.0, 2),
            lead_category=categorize_lead(probability, self._settings.thresholds),
            thresholds=ThresholdsResponse(
                hot_min=self._settings.thresholds.hot_min,
                warm_min=self._settings.thresholds.warm_min,
            ),
            baseline=explanation.baseline,
            baseline_probability=explanation.baseline_probability,
            explanation_scale=explanation.scale,
            top_features=top_features,
            model_version=self.model_version,
        )

    def get_model_info(self) -> ModelInfoResponse:
        """Return model metadata and actual evaluation metrics loaded from artifacts."""
        if self._model_metadata is None or self._metrics is None:
            raise ModelInfoUnavailableError(
                "Model metadata or evaluation metrics artifacts are unavailable."
            )

        feature_names = [str(f) for f in self._model_metadata.get("feature_names", [])]
        model_name = str(self._model_metadata.get("model_name", "lead-scoring-model"))
        selected_model = str(self._model_metadata.get("selected_model", "unknown"))
        training_date = self._model_metadata.get("training_date")
        dataset_type = self._model_metadata.get("dataset_type")

        return ModelInfoResponse(
            model_name=model_name,
            model_version=self.model_version,
            selected_model=selected_model,
            feature_names=feature_names,
            evaluation_metrics=dict(self._metrics),
            thresholds=ThresholdsResponse(
                hot_min=self._settings.thresholds.hot_min,
                warm_min=self._settings.thresholds.warm_min,
            ),
            training_date=training_date if isinstance(training_date, str) else None,
            dataset_type=dataset_type if isinstance(dataset_type, str) else None,
        )
