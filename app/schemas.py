"""Pydantic request and response schemas for the Lead Scoring API."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

NUMERIC_FEATURES: tuple[str, ...] = (
    "age",
    "income",
    "website_visits",
    "emails_opened",
    "pages_viewed",
    "days_since_last_contact",
)
CATEGORICAL_FEATURES: tuple[str, ...] = (
    "requested_demo",
    "source",
)
ALL_FEATURES: tuple[str, ...] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

LeadSource = Literal["website", "referral", "advertisement"]
LeadCategory = Literal["Hot", "Warm", "Cold"]
ContributionDirection = Literal["increases", "decreases", "neutral"]
ExplanationScale = Literal["log_odds", "probability"]


def _reject_bool_and_non_int(value: Any) -> Any:
    if value is None:
        return value
    if isinstance(value, bool):
        raise ValueError("Boolean values are not allowed; provide an integer.")
    if not isinstance(value, int):
        raise ValueError("Value must be an integer.")
    return value


def _reject_bool_and_non_finite_number(value: Any) -> Any:
    if value is None:
        return value
    if isinstance(value, bool):
        raise ValueError("Boolean values are not allowed; provide a number.")
    if not isinstance(value, (int, float)):
        raise ValueError("Value must be a finite number.")
    if not math.isfinite(float(value)):
        raise ValueError("Value must be a finite number.")
    return float(value)


class LeadFeaturesRequest(BaseModel):
    """Validated input schema matching the features used during model training."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "age": 36,
                "income": 90000,
                "website_visits": 12,
                "emails_opened": 8,
                "pages_viewed": 35,
                "days_since_last_contact": 3,
                "requested_demo": 1,
                "source": "referral",
            }
        },
    )

    age: int | None = Field(
        ...,
        ge=18,
        le=100,
        description="Age of the potential customer in years (18-100, nullable).",
    )
    income: float | None = Field(
        ...,
        ge=0,
        le=10_000_000,
        description="Estimated annual income in currency units (0-10,000,000, nullable).",
    )
    website_visits: int = Field(
        ...,
        ge=0,
        le=10_000,
        description="Number of website visits (0-10,000).",
    )
    emails_opened: int | None = Field(
        ...,
        ge=0,
        le=10_000,
        description="Number of marketing emails opened (0-10,000, nullable).",
    )
    pages_viewed: int = Field(
        ...,
        ge=0,
        le=100_000,
        description="Number of website pages viewed (0-100,000).",
    )
    days_since_last_contact: int = Field(
        ...,
        ge=0,
        le=3650,
        description="Days since the last interaction (0-3650).",
    )
    requested_demo: Literal[0, 1] = Field(
        ...,
        description="Whether the lead requested a demo (0 or 1).",
    )
    source: LeadSource | None = Field(
        ...,
        description="Marketing lead source ('website', 'referral', 'advertisement', or null).",
    )

    @field_validator(
        "age",
        "website_visits",
        "emails_opened",
        "pages_viewed",
        "days_since_last_contact",
        "requested_demo",
        mode="before",
    )
    @classmethod
    def validate_strict_int(cls, value: Any) -> Any:
        return _reject_bool_and_non_int(value)

    @field_validator("income", mode="before")
    @classmethod
    def validate_finite_income(cls, value: Any) -> Any:
        return _reject_bool_and_non_finite_number(value)


class RootResponse(BaseModel):
    """Response for GET /."""

    api_name: str
    api_version: str


class HealthResponse(BaseModel):
    """Response for GET /health."""

    status: Literal["ok", "unavailable"]
    model_loaded: bool
    detail: str


class ThresholdsResponse(BaseModel):
    """Active probability thresholds used for lead categorization."""

    hot_min: float = Field(..., ge=0.0, le=1.0)
    warm_min: float = Field(..., ge=0.0, le=1.0)


class FeatureContribution(BaseModel):
    """Explanation entry for a single original input feature."""

    feature: str
    value: int | float | str | None
    contribution: float
    direction: ContributionDirection
    relative_contribution: float = Field(..., ge=0.0, le=1.0)
    explanation: str


class PredictionResponse(BaseModel):
    """Response for POST /predict."""

    conversion_probability: float = Field(..., ge=0.0, le=1.0)
    lead_score: float = Field(..., ge=0.0, le=100.0)
    lead_category: LeadCategory
    thresholds: ThresholdsResponse
    baseline: float
    baseline_probability: float = Field(..., ge=0.0, le=1.0)
    explanation_scale: ExplanationScale
    top_features: list[FeatureContribution]
    model_version: str


class ModelInfoResponse(BaseModel):
    """Response for GET /model-info loaded directly from exported artifacts."""

    model_name: str
    model_version: str
    selected_model: str
    feature_names: list[str]
    evaluation_metrics: dict[str, float]
    thresholds: ThresholdsResponse
    training_date: str | None = None
    dataset_type: str | None = None


class ErrorResponse(BaseModel):
    """Safe error payload containing no local paths or internal tracebacks."""

    detail: str
