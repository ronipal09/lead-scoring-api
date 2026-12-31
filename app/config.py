"""Application configuration loaded from environment variables."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VALID_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})


def _parse_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a valid number.") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number.")
    return value


def _parse_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a valid integer.") from exc


@dataclass(frozen=True)
class ThresholdConfig:
    """Probability thresholds for categorizing leads into Hot, Warm, and Cold."""

    hot_min: float = 0.70
    warm_min: float = 0.40

    def __post_init__(self) -> None:
        if not (math.isfinite(self.warm_min) and math.isfinite(self.hot_min)):
            raise ValueError("Lead category thresholds must be finite numbers.")
        if not (0.0 <= self.warm_min < self.hot_min <= 1.0):
            raise ValueError(
                "Thresholds must satisfy 0.0 <= warm_min < hot_min <= 1.0."
            )


def _validate_artifact_filename(filename: str, label: str) -> str:
    """Reject directory separators or parent-directory traversal in artifact filenames."""
    if not filename or filename in {".", ".."} or "/" in filename or "\\" in filename:
        raise ValueError(f"{label} must be a plain filename without path separators.")
    if Path(filename).name != filename:
        raise ValueError(f"{label} must be a plain filename without path separators.")
    return filename


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the Lead Scoring API."""

    api_name: str = "Lead Scoring API"
    api_version: str = "1.0.0"
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"
    model_filename: str = "lead_scoring_model.joblib"
    model_metadata_filename: str = "model_metadata.json"
    metrics_filename: str = "metrics.json"
    thresholds: ThresholdConfig = ThresholdConfig()
    top_features: int = 5
    log_level: str = "INFO"

    def __post_init__(self) -> None:
        if self.top_features < 1:
            raise ValueError("top_features must be at least 1.")
        normalized_level = self.log_level.upper()
        if normalized_level not in VALID_LOG_LEVELS:
            raise ValueError(
                f"log_level must be one of {sorted(VALID_LOG_LEVELS)}."
            )
        object.__setattr__(self, "log_level", normalized_level)
        _validate_artifact_filename(self.model_filename, "model_filename")
        _validate_artifact_filename(self.model_metadata_filename, "model_metadata_filename")
        _validate_artifact_filename(self.metrics_filename, "metrics_filename")

    @property
    def model_path(self) -> Path:
        return self.artifacts_dir / self.model_filename

    @property
    def model_metadata_path(self) -> Path:
        return self.artifacts_dir / self.model_metadata_filename

    @property
    def metrics_path(self) -> Path:
        return self.artifacts_dir / self.metrics_filename


def load_settings() -> Settings:
    """Build immutable settings from environment variables with safe defaults."""
    artifacts_env = os.getenv("ARTIFACTS_DIR")
    artifacts_dir = (
        Path(artifacts_env).expanduser().resolve()
        if artifacts_env and artifacts_env.strip()
        else PROJECT_ROOT / "artifacts"
    )
    thresholds = ThresholdConfig(
        hot_min=_parse_float("HOT_THRESHOLD", 0.70),
        warm_min=_parse_float("WARM_THRESHOLD", 0.40),
    )
    return Settings(
        api_name=os.getenv("API_NAME", "Lead Scoring API").strip() or "Lead Scoring API",
        api_version=os.getenv("API_VERSION", "1.0.0").strip() or "1.0.0",
        artifacts_dir=artifacts_dir,
        model_filename=os.getenv("MODEL_FILENAME", "lead_scoring_model.joblib").strip()
        or "lead_scoring_model.joblib",
        model_metadata_filename=os.getenv(
            "MODEL_METADATA_FILENAME", "model_metadata.json"
        ).strip()
        or "model_metadata.json",
        metrics_filename=os.getenv("METRICS_FILENAME", "metrics.json").strip()
        or "metrics.json",
        thresholds=thresholds,
        top_features=_parse_int("TOP_FEATURES", 5),
        log_level=(os.getenv("LOG_LEVEL", "INFO").strip() or "INFO").upper(),
    )
