import logging
from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.orm import Session

from app.utils.response import success_response, error_response
from app.core.database import get_db
from app.core.security import get_current_user
from app.model.db_models import User
from app.controller.forecast import ForecastingEngine
from app.model.model_persistence import ModelPersistenceManager

logger = logging.getLogger(__name__)

router = APIRouter()

@router.get("/algorithms")
async def get_algorithms():
    """Get available algorithms"""
    try:
        return success_response({"algorithms": ForecastingEngine.ALGORITHMS})
    except Exception as e:
        return error_response(f"Error getting algorithms: {str(e)}")

@router.get("/accuracy_history/{config_hash}")
async def get_accuracy_history(
    config_hash: str,
    days_back: int = 30,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """Get accuracy history for a configuration"""
    try:
        history = ModelPersistenceManager.get_accuracy_history(db, config_hash, days_back)
        return success_response(history)
    except Exception as e:
        return error_response(f"Error getting accuracy history: {str(e)}")
