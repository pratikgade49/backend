from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.utils.response import success_response, error_response
from app.core.database import get_db
from app.core.security import get_current_user
from app.model.model_persistence import SavedModel
from app.model.db_models import User
from app.model.model_persistence import ModelPersistenceManager, ModelAccuracyHistory

router = APIRouter()


@router.get("/model_cache_info")
async def get_model_cache_info(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """Get information about cached models"""
    try:
        models = db.query(SavedModel).order_by(SavedModel.last_used.desc()).limit(50).all()

        result = []
        for model in models:
            result.append({
                'model_hash': model.model_hash,
                'algorithm': model.algorithm,
                'accuracy': model.accuracy,
                'created_at': model.created_at.isoformat(),
                'last_used': model.last_used.isoformat(),
                'use_count': model.use_count
            })

        return success_response(result)
    except Exception as e:
        return error_response(f"Error getting model cache info: {str(e)}")



@router.post("/clear_all_model_cache")
async def clear_all_model_cache(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """Clear ALL cached models immediately"""
    try:
        # Count models before cleanup
        before_count = db.query(SavedModel).count()

        # Delete all models
        db.query(SavedModel).delete()
        db.query(ModelAccuracyHistory).delete()
        db.commit()

        # Count models after cleanup
        after_count = db.query(SavedModel).count()
        cleared_count = before_count - after_count

        return success_response({
            "message": f"All model cache cleared successfully",
            "cleared_count": cleared_count
        })
    except Exception as e:
        return error_response(f"Error clearing all model cache: {str(e)}")

@router.post("/clear_model_cache")
async def clear_model_cache(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """Clear old cached models"""
    try:
        # Count models before cleanup
        before_count = db.query(SavedModel).count()

        # Cleanup old models
        ModelPersistenceManager.cleanup_old_models(db, days_old=7, max_models=50)

        # Count models after cleanup
        after_count = db.query(SavedModel).count()
        cleared_count = before_count - after_count

        return success_response({
            "message": f"Model cache cleanup completed",
            "cleared_count": cleared_count
        })
    except Exception as e:
        return error_response(f"Error clearing model cache: {str(e)}")
