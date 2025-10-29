"""Pydantic schemas."""

from .auth import Token
from .best_fit import BestFitRecommendationRequest, BestFitRecommendationResponse
from .db_schema import FilterOptionsRequest, DatabaseStats, DataViewRequest, DataViewResponse
from .forecast import (
    ForecastConfig,
    DataPoint,
    AlgorithmResult,
    ForecastResult,
    MultiForecastResult,
    SavedForecastRequest,
    SavedForecastResponse,
    
)
from .fred_data import FredDataRequest, FredDataResponse
from .save_config import SaveConfigRequest, ConfigurationResponse
from .scheduled_forecast import (
    ScheduledForecastCreate,
    ScheduledForecastResponse,
    ScheduledForecastUpdate,
    ForecastExecutionResponse,
)
from .user import UserCreate, UserLogin, UserResponse, AdminSetActiveRequest


__all__ = [
    'Token',
    'BestFitRecommendationRequest',
    'BestFitRecommendationResponse',
    'FilterOptionsRequest',
    'DatabaseStats',
    'DataViewRequest',
    'DataViewResponse',
    'ForecastConfig',
    'DataPoint',
    'AlgorithmResult',
    'ForecastResult',
    'MultiForecastResult',
    'SavedForecastRequest',
    'SavedForecastResponse',
    'FredDataRequest',
    'FredDataResponse',
    'SaveConfigRequest',
    'ConfigurationResponse',
    'ScheduledForecastCreate',
    'ScheduledForecastResponse',
    'ScheduledForecastUpdate',
    'ForecastExecutionResponse',
    'UserCreate',
    'UserLogin',
    'UserResponse',
    'AdminSetActiveRequest',
]
