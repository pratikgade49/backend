import json, logging
from typing import List
from datetime import datetime, timedelta
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.utils.response import success_response, error_response
from app.core.database import get_db
from app.core.security import get_current_user
from app.controller.scheduler import get_scheduler_status
from app.model.db_models import ScheduledForecast, ForecastExecution, ScheduleFrequency, ScheduleStatus, User
from app.schemas.scheduled_forecast import ScheduledForecastCreate, ScheduledForecastResponse, ScheduledForecastUpdate, ForecastExecutionResponse
from app.schemas.best_fit import BestFitRecommendationRequest, BestFitRecommendationResponse

from app.model.model_persistence import ModelPersistenceManager, SavedModel
from app.controller.forecast import ForecastingEngine

logger = logging.getLogger(__name__)

router = APIRouter()



@router.post("/scheduled_forecasts", response_model=ScheduledForecastResponse)
async def create_scheduled_forecast(
    request: ScheduledForecastCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Create a new scheduled forecast"""
    try:
        # Validate frequency
        try:
            frequency_enum = ScheduleFrequency(request.frequency.lower())
        except (ValueError, AttributeError):
            valid_values = [f.value for f in ScheduleFrequency]
            return error_response(f"Invalid frequency. Must be one of: {valid_values}", 400)

        # Calculate next run time
        next_run = request.start_date
        if request.start_date <= datetime.utcnow():
            # If start date is in the past or now, schedule for next interval
            if frequency_enum == ScheduleFrequency.DAILY:
                next_run = datetime.utcnow() + timedelta(days=1)
            elif frequency_enum == ScheduleFrequency.WEEKLY:
                next_run = datetime.utcnow() + timedelta(weeks=1)
            elif frequency_enum == ScheduleFrequency.MONTHLY:
                now = datetime.utcnow()
                if now.month == 12:
                    next_run = now.replace(year=now.year + 1, month=1)
                else:
                    next_run = now.replace(month=now.month + 1)
        
        # Create scheduled forecast with proper default values
        scheduled_forecast = ScheduledForecast(
            user_id=current_user.id,
            name=request.name,
            description=request.description or "",  # Ensure not None
            forecast_config=json.dumps(request.forecast_config),    
            frequency=frequency_enum.value,
            start_date=request.start_date,
            end_date=request.end_date,
            next_run=next_run,
            status=ScheduleStatus.ACTIVE.value,
        )

        db.add(scheduled_forecast)
        db.commit()
        db.refresh(scheduled_forecast)
        
        response_data = ScheduledForecastResponse(
            id=scheduled_forecast.id,
            user_id=scheduled_forecast.user_id,
            name=scheduled_forecast.name,
            description=scheduled_forecast.description or "",  # Ensure not None
            forecast_config=json.loads(scheduled_forecast.forecast_config),
            frequency=scheduled_forecast.frequency,
            start_date=scheduled_forecast.start_date,
            end_date=scheduled_forecast.end_date,
            next_run=scheduled_forecast.next_run,
            last_run=scheduled_forecast.last_run,
            status=scheduled_forecast.status,
            run_count=scheduled_forecast.run_count or 0,
            success_count=scheduled_forecast.success_count or 0,
            failure_count=scheduled_forecast.failure_count or 0,
            last_error=scheduled_forecast.last_error or "",
            created_at=scheduled_forecast.created_at,
            updated_at=scheduled_forecast.updated_at
        )
        
        return success_response(response_data)

    except Exception as e:
        logger.error(f"Error creating scheduled forecast: {e}")
        return error_response(f"Error creating scheduled forecast: {str(e)}")

@router.get("/scheduled_forecasts", response_model=List[ScheduledForecastResponse])
async def get_scheduled_forecasts(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Get all scheduled forecasts for the current user"""
    try:
        scheduled_forecasts = db.query(ScheduledForecast).filter(
            ScheduledForecast.user_id == current_user.id
        ).order_by(ScheduledForecast.created_at.desc()).all()
        
        # Helper function to safely get enum value
        def get_enum_value(value):
            return value.value if hasattr(value, 'value') else value
        
        # Build response list with proper handling of None values
        response_list = []
        for sf in scheduled_forecasts:
            try:
                response_item = ScheduledForecastResponse(
                    id=sf.id,
                    user_id=sf.user_id,
                    name=sf.name,
                    description=sf.description or "",  # Convert None to empty string
                    forecast_config=json.loads(sf.forecast_config) if sf.forecast_config else {},
                    frequency=get_enum_value(sf.frequency),
                    start_date=sf.start_date,
                    end_date=sf.end_date,
                    next_run=sf.next_run,
                    last_run=sf.last_run,
                    status=get_enum_value(sf.status),
                    run_count=sf.run_count or 0,
                    success_count=sf.success_count or 0,
                    failure_count=sf.failure_count or 0,
                    last_error=sf.last_error or "",
                    created_at=sf.created_at,
                    updated_at=sf.updated_at
                )
                response_list.append(response_item)
            except Exception as e:
                logger.error(f"Error processing scheduled forecast {sf.id}: {e}")
                continue
        
        return success_response(response_list)

    except Exception as e:
        logger.error(f"Error fetching scheduled forecasts: {e}")
        return error_response(f"Error fetching scheduled forecasts: {str(e)}")

@router.get("/scheduled_forecasts/{forecast_id}", response_model=ScheduledForecastResponse)
async def get_scheduled_forecast(
    forecast_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Get a specific scheduled forecast"""
    try:
        scheduled_forecast = db.query(ScheduledForecast).filter(
            ScheduledForecast.id == forecast_id,
            ScheduledForecast.user_id == current_user.id
        ).first()
        
        if not scheduled_forecast:
            return error_response("Scheduled forecast not found", 404)

        # Helper function to safely get enum value
        def get_enum_value(value):
            return value.value if hasattr(value, 'value') else value

        return success_response(ScheduledForecastResponse(
            id=scheduled_forecast.id,
            user_id=scheduled_forecast.user_id,
            name=scheduled_forecast.name,
            description=scheduled_forecast.description,
            forecast_config=json.loads(scheduled_forecast.forecast_config),
            frequency=get_enum_value(scheduled_forecast.frequency),
            start_date=scheduled_forecast.start_date,
            end_date=scheduled_forecast.end_date,
            next_run=scheduled_forecast.next_run,
            last_run=scheduled_forecast.last_run,
            status=get_enum_value(scheduled_forecast.status),
            run_count=scheduled_forecast.run_count,
            success_count=scheduled_forecast.success_count,
            failure_count=scheduled_forecast.failure_count,
            last_error=scheduled_forecast.last_error,
            created_at=scheduled_forecast.created_at,
            updated_at=scheduled_forecast.updated_at
        ))

    except Exception as e:
        logger.error(f"Error fetching scheduled forecast: {e}")
        return error_response(f"Error fetching scheduled forecast: {str(e)}")

@router.put("/scheduled_forecasts/{forecast_id}", response_model=ScheduledForecastResponse)
async def update_scheduled_forecast(
    forecast_id: int,
    request: ScheduledForecastUpdate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Update a scheduled forecast"""
    try:
        scheduled_forecast = db.query(ScheduledForecast).filter(
            ScheduledForecast.id == forecast_id,
            ScheduledForecast.user_id == current_user.id
        ).first()
        
        if not scheduled_forecast:
            return error_response("Scheduled forecast not found", 404)

        # Update fields if provided
        if request.name is not None:
            scheduled_forecast.name = request.name
        if request.description is not None:
            scheduled_forecast.description = request.description
        if request.frequency is not None:
            try:
                scheduled_forecast.frequency = ScheduleFrequency(request.frequency.lower())
            except ValueError:
                return error_response(f"Invalid frequency. Must be one of: {[f.value for f in ScheduleFrequency]}", 400)
        if request.start_date is not None:
            scheduled_forecast.start_date = request.start_date
        if request.end_date is not None:
            scheduled_forecast.end_date = request.end_date
        if request.status is not None:
            try:
                scheduled_forecast.status = ScheduleStatus(request.status.lower())
            except ValueError:
                return error_response(f"Invalid status. Must be one of: {[s.value for s in ScheduleStatus]}", 400)
        
        scheduled_forecast.updated_at = datetime.utcnow()
        db.commit()
        db.refresh(scheduled_forecast)
        
        # Helper function to safely get enum value
        def get_enum_value(value):
            return value.value if hasattr(value, 'value') else value
        
        return success_response(ScheduledForecastResponse(
            id=scheduled_forecast.id,
            user_id=scheduled_forecast.user_id,
            name=scheduled_forecast.name,
            description=scheduled_forecast.description,
            forecast_config=json.loads(scheduled_forecast.forecast_config),
            frequency=get_enum_value(scheduled_forecast.frequency),
            start_date=scheduled_forecast.start_date,
            end_date=scheduled_forecast.end_date,
            next_run=scheduled_forecast.next_run,
            last_run=scheduled_forecast.last_run,
            status=get_enum_value(scheduled_forecast.status),
            run_count=scheduled_forecast.run_count,
            success_count=scheduled_forecast.success_count,
            failure_count=scheduled_forecast.failure_count,
            last_error=scheduled_forecast.last_error,
            created_at=scheduled_forecast.created_at,
            updated_at=scheduled_forecast.updated_at
        ))

    except Exception as e:
        logger.error(f"Error updating scheduled forecast: {e}")
        return error_response(f"Error updating scheduled forecast: {str(e)}")

        
@router.delete("/scheduled_forecasts/{forecast_id}")
async def delete_scheduled_forecast(
    forecast_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Delete a scheduled forecast"""
    try:
        scheduled_forecast = db.query(ScheduledForecast).filter(
            ScheduledForecast.id == forecast_id,
            ScheduledForecast.user_id == current_user.id
        ).first()
        
        if not scheduled_forecast:
            return error_response("Scheduled forecast not found", 404)

        # Also delete execution history
        db.query(ForecastExecution).filter(
            ForecastExecution.scheduled_forecast_id == forecast_id
        ).delete()

        db.delete(scheduled_forecast)
        db.commit()

        return success_response({"message": "Scheduled forecast deleted successfully"})

    except Exception as e:
        logger.error(f"Error deleting scheduled forecast: {e}")
        return error_response(f"Error deleting scheduled forecast: {str(e)}")

@router.get("/scheduled_forecasts/{forecast_id}/executions", response_model=List[ForecastExecutionResponse])
async def get_forecast_executions(
    forecast_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Get execution history for a scheduled forecast"""
    try:
        # Verify user owns the scheduled forecast
        scheduled_forecast = db.query(ScheduledForecast).filter(
            ScheduledForecast.id == forecast_id,
            ScheduledForecast.user_id == current_user.id
        ).first()
        
        if not scheduled_forecast:
            return error_response("Scheduled forecast not found", 404)

        executions = db.query(ForecastExecution).filter(
            ForecastExecution.scheduled_forecast_id == forecast_id
        ).order_by(ForecastExecution.execution_time.desc()).all()

        return success_response([
            ForecastExecutionResponse(
                id=execution.id,
                scheduled_forecast_id=execution.scheduled_forecast_id,
                execution_time=execution.execution_time,
                status=execution.status,
                duration_seconds=execution.duration_seconds,
                result_summary=json.loads(execution.result_summary) if execution.result_summary else None,
                error_message=execution.error_message,
                created_at=execution.created_at
            )
            for execution in executions
        ])

    except Exception as e:
        logger.error(f"Error fetching forecast executions: {e}")
        return error_response(f"Error fetching forecast executions: {str(e)}")

@router.get("/scheduler/status")
async def get_scheduler_status_endpoint():
    """Get the current scheduler status"""
    try:
        return success_response(get_scheduler_status())
    except Exception as e:
        return error_response(f"Error getting scheduler status: {str(e)}")


@router.post("/best_fit_recommendation", response_model=BestFitRecommendationResponse)
async def get_best_fit_recommendation(
    request: BestFitRecommendationRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """Get algorithm recommendation based on previous best fit runs"""
    try:
        config = request.config
        print("\n=== [DEBUG] /best_fit_recommendation called ===")
        print("[DEBUG] Request type:", type(request))
        print("[DEBUG] Full request:", request)
        print("[DEBUG] Config type:", type(request.config))
        print("[DEBUG] Incoming config:", request.config.dict())
        print("[DEBUG] Multi-select:", request.config.dict().get('multiSelect', False))
        print("[DEBUG] Multi-mode:", request.config.dict().get('advancedMode', False))
        print("[DEBUG] Selected products:", request.config.dict().get('selectedProducts', []))
        print("[DEBUG] Selected customers:", request.config.dict().get('selectedCustomers', []))
        print("[DEBUG] Selected locations:", request.config.dict().get('selectedLocations', []))

        # Create a copy of config without the algorithm field for hashing
        config_dict = request.config.dict()
        config_for_hash = config_dict.copy()
        config_for_hash.pop('algorithm', None)  # Remove algorithm from hash calculation

        # Handle multi-select or advanced mode
        if config_for_hash.get('multiSelect', False) or config_for_hash.get('advancedMode', False):
            print("[DEBUG] Processing multi-select/advanced mode")
            print("[DEBUG] Configuration details before processing:")
            print(f"- Multi-select: {config_for_hash.get('multiSelect', False)}")
            print(f"- Advanced mode: {config_for_hash.get('advancedMode', False)}")
            
            # Prepare base query conditions
            base_query = db.query(SavedModel).filter(
                SavedModel.algorithm != 'best_fit'  # Exclude best_fit entries
            )

            # Collect all relevant models based on selected combinations
            all_saved_models = []
            
            # For multi-select/advanced mode, we need to look at each combination separately
            selected_products = config_for_hash.get('selectedProducts', []) or config_for_hash.get('selectedItems', [])
            selected_customers = config_for_hash.get('selectedCustomers', [])
            selected_locations = config_for_hash.get('selectedLocations', [])
            
            print("[DEBUG] Selected items for processing:")
            print(f"- Products/Items: {selected_products}")
            print(f"- Customers: {selected_customers}")
            print(f"- Locations: {selected_locations}")

            # Generate config hashes for all valid combinations
            for product in (selected_products or [None]):
                for customer in (selected_customers or [None]):
                    for location in (selected_locations or [None]):
                        combo_config = config_for_hash.copy()
                        if product: combo_config['selectedProducts'] = [product]
                        if customer: combo_config['selectedCustomers'] = [customer]
                        if location: combo_config['selectedLocations'] = [location]
                        
                        config_hash = ModelPersistenceManager.generate_config_hash(combo_config)
                        print(f"[DEBUG] Checking combination hash: {config_hash}")
                        
                        # Get models for this combination
                        combo_models = base_query.filter(
                            SavedModel.config_hash == config_hash
                        ).order_by(
                            SavedModel.accuracy.desc(),
                            SavedModel.last_used.desc()
                        ).limit(5).all()
                        
                        all_saved_models.extend(combo_models)

            if not all_saved_models:
                return success_response(BestFitRecommendationResponse(
                    recommended_algorithm=None,
                    message="No previous best fit runs found for any selected combinations. Running best fit will help build recommendations for future use."
                ))

            # Analyze algorithm performance across all combinations
            algorithm_stats = {}
            for model in all_saved_models:
                if model.algorithm not in algorithm_stats:
                    algorithm_stats[model.algorithm] = {
                        'count': 0,
                        'total_accuracy': 0,
                        'max_accuracy': 0,
                        'latest_use': model.last_used
                    }
                
                stats = algorithm_stats[model.algorithm]
                stats['count'] += 1
                stats['total_accuracy'] += model.accuracy
                stats['max_accuracy'] = max(stats['max_accuracy'], model.accuracy)
                stats['latest_use'] = max(stats['latest_use'], model.last_used)

            # Find the best overall algorithm
            best_algorithm = max(
                algorithm_stats.items(),
                key=lambda x: (
                    x[1]['total_accuracy'] / x[1]['count'],  # Average accuracy
                    x[1]['count'],  # Frequency of success
                    x[1]['latest_use']  # Recency
                )
            )[0]

            best_stats = algorithm_stats[best_algorithm]
            avg_accuracy = best_stats['total_accuracy'] / best_stats['count']
            confidence = (best_stats['count'] / len(all_saved_models)) * 100

            # Get algorithm display name
            algorithm_display_name = ForecastingEngine.ALGORITHMS.get(
                best_algorithm, 
                best_algorithm
            )

            response_obj = BestFitRecommendationResponse(
                recommended_algorithm=best_algorithm,
                confidence=round(confidence, 1),
                last_accuracy=round(best_stats['max_accuracy'], 1),
                last_run_date=best_stats['latest_use'].isoformat(),
                message=f"Based on {best_stats['count']} previous runs across different combinations, {algorithm_display_name} performed best with average accuracy of {avg_accuracy:.1f}%. Confidence: {confidence:.1f}%"
            )
            return success_response(response_obj.dict())

        else:
            # Single select mode - original logic
            print("[DEBUG] Processing single select mode")
            
            # Generate config hash for this specific forecast problem
            config_hash = ModelPersistenceManager.generate_config_hash(config_for_hash)
            print(f"[DEBUG] Generated config_hash: {config_hash}")

            # Query for saved models with this config hash
            saved_models = db.query(SavedModel).filter(
                SavedModel.config_hash == config_hash,
                SavedModel.algorithm != 'best_fit'  # Exclude best_fit entries
            ).order_by(
                SavedModel.accuracy.desc(),  # Order by accuracy first
                SavedModel.last_used.desc()   # Then by most recent
            ).limit(5).all()

            if not saved_models:
                return success_response(BestFitRecommendationResponse(
                    recommended_algorithm=None,
                    message="No previous best fit runs found for this configuration. Running best fit will help build recommendations for future use."
                ))

            # Get the best performing algorithm
            best_model = saved_models[0]
            print(f"[DEBUG] Best model: algorithm={best_model.algorithm}, accuracy={best_model.accuracy}, last_used={best_model.last_used}")

            # Calculate confidence based on consistency of results
            if len(saved_models) > 1:
                top_algorithm_count = sum(1 for model in saved_models if model.algorithm == best_model.algorithm)
                confidence = (top_algorithm_count / len(saved_models)) * 100
            else:
                confidence = 75.0  # Default confidence for single result

            # Get algorithm display name
            algorithm_display_name = ForecastingEngine.ALGORITHMS.get(
                best_model.algorithm, 
                best_model.algorithm
            )

                    # CHANGE THIS PART:
            result = BestFitRecommendationResponse(
                recommended_algorithm=best_model.algorithm,
                    confidence=round(confidence, 1),
                    last_accuracy=round(best_model.accuracy, 1),
                    last_run_date=best_model.last_used.isoformat(),
                    message=f"Based on previous runs, {algorithm_display_name} performed best with {best_model.accuracy:.1f}% accuracy. Confidence: {confidence:.1f}%"
                )

            return success_response(result)

    except Exception as e:
        print(f"[DEBUG] Exception in best_fit_recommendation: {str(e)}")
        return error_response(f"Error getting recommendation: {str(e)}")
