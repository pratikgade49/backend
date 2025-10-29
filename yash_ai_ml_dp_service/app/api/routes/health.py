from fastapi import APIRouter

from app.utils.response import success_response, error_response
from app.controller.forecast import ForecastingEngine

router = APIRouter()


@router.get("/")
async def health_check():
    """Health check endpoint"""
    try:
        return success_response({"message": "Advanced Multi-variant Forecasting API with MySQL is running", "algorithms": list(ForecastingEngine.ALGORITHMS.values())})
    except Exception as e:
        return error_response(f"Error in health check: {str(e)}")
