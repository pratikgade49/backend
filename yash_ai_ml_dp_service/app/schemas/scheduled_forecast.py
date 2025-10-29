from pydantic import BaseModel, ConfigDict , field_serializer
from datetime import datetime
from typing import Optional, Dict, Any


# Scheduled Forecasts Endpoints
class ScheduledForecastCreate(BaseModel):
    name: str
    description: Optional[str] = None
    forecast_config: Dict[str, Any]
    frequency: str
    start_date: datetime
    end_date: Optional[datetime] = None


# Update your ScheduledForecastResponse model
class ScheduledForecastResponse(BaseModel):
    id: int
    user_id: int
    name: str
    description: str =""
    forecast_config: dict
    frequency: str
    start_date: datetime
    end_date: Optional[datetime]
    next_run: datetime
    last_run: Optional[datetime]
    status: str
    run_count: int = 0
    success_count: int = 0
    failure_count: int = 0
    last_error: Optional[str]
    created_at: datetime
    updated_at: datetime
    
    # Enable JSON serialization of datetime objects
    model_config = ConfigDict(from_attributes=True)

    @field_serializer('start_date', 'end_date', 'next_run', 'last_run', 'created_at', 'updated_at')
    def serialize_datetime(self, value: Optional[datetime]) -> Optional[str]:
        return value.isoformat() if value else None


class ScheduledForecastUpdate(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    frequency: Optional[str] = None
    start_date: Optional[datetime] = None
    end_date: Optional[datetime] = None
    status: Optional[str] = None


class ForecastExecutionResponse(BaseModel):
    id: int
    scheduled_forecast_id: int
    execution_time: datetime
    status: str
    duration_seconds: Optional[int] = None
    result_summary: Optional[Dict[str, Any]] = None
    error_message: Optional[str] = None
    created_at: datetime
