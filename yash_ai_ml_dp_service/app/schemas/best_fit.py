from pydantic import BaseModel
from typing import Optional
from app.schemas.forecast import ForecastConfig


class BestFitRecommendationRequest(BaseModel):
    config: ForecastConfig


class BestFitRecommendationResponse(BaseModel):
    recommended_algorithm: Optional[str] = None
    confidence: Optional[float] = None
    last_accuracy: Optional[float] = None
    last_run_date: Optional[str] = None
    message: str
