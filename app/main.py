"""FastAPI application entrypoint and endpoint definitions for lead-scoring-api."""

from __future__ import annotations

import logging
import math
import time
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from fastapi import Depends, FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.config import Settings, load_settings
from app.predictor import (
    LeadScoringPredictor,
    ModelInferenceError,
    ModelInfoUnavailableError,
    ModelNotLoadedError,
)
from app.schemas import (
    ErrorResponse,
    HealthResponse,
    LeadFeaturesRequest,
    ModelInfoResponse,
    PredictionResponse,
    RootResponse,
)

logger = logging.getLogger(__name__)


def _configure_logging(level: str) -> None:
    """Configure concise structured application logging without overriding test harnesses."""
    root_logger = logging.getLogger()
    if not root_logger.handlers:
        logging.basicConfig(
            level=level,
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        )
    logging.getLogger("app").setLevel(level)


def _sanitize_validation_value(value: Any) -> Any:
    """Make validation error details strictly JSON-safe (e.g. NaN/Inf -> str)."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _sanitize_validation_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_validation_value(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def get_settings(request: Request) -> Settings:
    """Dependency providing active application settings."""
    return request.app.state.settings


def get_predictor(request: Request) -> LeadScoringPredictor:
    """Dependency providing the initialized LeadScoringPredictor instance."""
    return request.app.state.predictor


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    app_settings = settings if settings is not None else load_settings()
    _configure_logging(app_settings.log_level)
    predictor = LeadScoringPredictor(app_settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        logger.info(
            "Starting %s v%s (artifacts_loaded_on_startup=true)",
            app_settings.api_name,
            app_settings.api_version,
        )
        app.state.predictor.load_artifacts()
        logger.info(
            "Startup complete (model_loaded=%s, hot_min=%.2f, warm_min=%.2f)",
            app.state.predictor.is_model_loaded,
            app_settings.thresholds.hot_min,
            app_settings.thresholds.warm_min,
        )
        yield
        logger.info("Shutting down %s", app_settings.api_name)

    application = FastAPI(
        title=app_settings.api_name,
        version=app_settings.api_version,
        description=(
            "Predicts marketing lead conversion probability and explains the top "
            "contributing features relative to the trained model baseline."
        ),
        lifespan=lifespan,
    )
    application.state.settings = app_settings
    application.state.predictor = predictor

    @application.exception_handler(RequestValidationError)
    async def handle_validation_exception(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        """Return safe 422 JSON even when input contains non-finite floats (NaN/Inf)."""
        safe_errors = [
            {
                "loc": list(err.get("loc", ())),
                "msg": str(err.get("msg", "Invalid input.")),
                "type": str(err.get("type", "value_error")),
                "input": _sanitize_validation_value(err.get("input")),
            }
            for err in exc.errors()
        ]
        return JSONResponse(
            status_code=422,
            content={"detail": safe_errors},
        )

    @application.exception_handler(Exception)
    async def handle_unexpected_exception(_request: Request, exc: Exception) -> JSONResponse:
        """Prevent internal exceptions or local file paths from leaking to API clients."""
        logger.exception("Unhandled exception while processing request: %s", type(exc).__name__)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "An unexpected internal error occurred."},
        )

    @application.get(
        "/",
        response_model=RootResponse,
        status_code=status.HTTP_200_OK,
        summary="API metadata",
    )
    def root(cfg: Settings = Depends(get_settings)) -> RootResponse:
        """Return the API name and version."""
        return RootResponse(api_name=cfg.api_name, api_version=cfg.api_version)

    @application.get(
        "/health",
        response_model=HealthResponse,
        responses={
            status.HTTP_503_SERVICE_UNAVAILABLE: {
                "model": HealthResponse,
                "description": "Model artifact is not loaded.",
            }
        },
        summary="Model readiness health check",
    )
    def health(service: LeadScoringPredictor = Depends(get_predictor)) -> JSONResponse:
        """Check whether the trained model artifact loaded successfully."""
        if service.is_model_loaded:
            payload = HealthResponse(
                status="ok",
                model_loaded=True,
                detail="Model artifact is loaded and ready for inference.",
            )
            return JSONResponse(
                status_code=status.HTTP_200_OK,
                content=payload.model_dump(),
            )
        payload = HealthResponse(
            status="unavailable",
            model_loaded=False,
            detail="Model artifact is not loaded.",
        )
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=payload.model_dump(),
        )

    @application.post(
        "/predict",
        response_model=PredictionResponse,
        status_code=status.HTTP_200_OK,
        responses={
            status.HTTP_503_SERVICE_UNAVAILABLE: {
                "model": ErrorResponse,
                "description": "Model artifact is unavailable.",
            },
            status.HTTP_500_INTERNAL_SERVER_ERROR: {
                "model": ErrorResponse,
                "description": "Prediction or explanation failed.",
            },
        },
        summary="Predict lead conversion probability and explain top features",
    )
    def predict(
        lead: LeadFeaturesRequest,
        service: LeadScoringPredictor = Depends(get_predictor),
    ) -> PredictionResponse | JSONResponse:
        """Validate lead features, run inference, and return baseline-relative explanations."""
        start = time.perf_counter()
        try:
            result = service.predict(lead)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            logger.info(
                "Prediction served (model_version=%s, category=%s, prob=%.4f, latency_ms=%.2f)",
                result.model_version,
                result.lead_category,
                result.conversion_probability,
                elapsed_ms,
            )
            return result
        except ModelNotLoadedError:
            logger.warning("Prediction rejected: model artifact is not loaded.")
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content={"detail": "Model artifact is unavailable. Prediction cannot be served."},
            )
        except ModelInferenceError:
            logger.error("Prediction failed due to an inference error.")
            return JSONResponse(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                content={"detail": "Prediction could not be completed."},
            )

    @application.get(
        "/model-info",
        response_model=ModelInfoResponse,
        status_code=status.HTTP_200_OK,
        responses={
            status.HTTP_503_SERVICE_UNAVAILABLE: {
                "model": ErrorResponse,
                "description": "Model metadata or evaluation metrics artifacts are unavailable.",
            }
        },
        summary="Model version, feature names, and evaluation metrics",
    )
    def model_info(
        service: LeadScoringPredictor = Depends(get_predictor),
    ) -> ModelInfoResponse | JSONResponse:
        """Return model version, feature names, and actual metrics loaded from artifacts."""
        try:
            return service.get_model_info()
        except ModelInfoUnavailableError:
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content={
                    "detail": "Model metadata or evaluation metrics artifacts are unavailable."
                },
            )

    return application


app = create_app()
