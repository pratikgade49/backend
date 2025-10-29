"""Router registration."""

from fastapi import APIRouter, FastAPI

# Import all routers from individual route files
from .database import router as database_router
from .forecast import router as forecast_router
from .configuration import router as configuration_router
from .algorithm import router as algorithm_router
from .auth import router as auth_router
from .health import router as health_router
from .external_factor import router as external_factor_router
from .model_cache import router as model_cache_router
from .scheduled_forecast import router as scheduled_forecast_router
from .fred_data import router as fred_data_router

# Create the main API router
api_router = APIRouter()

# Include all routers with appropriate tags
api_router.include_router(database_router, tags=["database"])
api_router.include_router(forecast_router, tags=["forecast"])
api_router.include_router(configuration_router, tags=["configuration"])
api_router.include_router(algorithm_router, tags=["algorithm"])
api_router.include_router(auth_router, tags=["auth"])
api_router.include_router(health_router, tags=["health"])
api_router.include_router(external_factor_router, tags=["external_factor"])
api_router.include_router(model_cache_router, tags=["model_cache"])
api_router.include_router(scheduled_forecast_router, tags=["scheduled_forecast"])
api_router.include_router(fred_data_router, tags=["fred_data"])


def register_routes(app: FastAPI) -> None:
    """Attach API routers to the FastAPI app."""
    app.include_router(api_router)
