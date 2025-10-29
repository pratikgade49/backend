import json
from datetime import datetime
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from sqlalchemy import and_

from app.utils.response import success_response, error_response
from app.core.database import get_db
from app.core.security import get_current_user
from app.model.db_models import ForecastConfiguration, DimensionManager, User
from app.schemas.save_config import SaveConfigRequest, ConfigurationResponse
from app.schemas.forecast import ForecastConfig

router = APIRouter()


@router.get("/configurations")
async def get_configurations(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """Get all saved configurations"""
    try:
        configs = db.query(ForecastConfiguration).order_by(ForecastConfiguration.updated_at.desc()).all()
        
        result = []
        for config in configs:
            # Resolve dimension names from IDs
            selected_item_name = None
            selected_product_name = None
            selected_customer_name = None
            selected_location_name = None
            selected_items_names = None

            if config.selected_item_id:
                selected_item_name = DimensionManager.get_dimension_name(db, config.forecast_by, config.selected_item_id)
            if config.selected_product_id:
                selected_product_name = DimensionManager.get_dimension_name(db, 'product', config.selected_product_id)
            if config.selected_customer_id:
                selected_customer_name = DimensionManager.get_dimension_name(db, 'customer', config.selected_customer_id)
            if config.selected_location_id:
                selected_location_name = DimensionManager.get_dimension_name(db, 'location', config.selected_location_id)
            if config.selected_items_ids:
                selected_items_names = []
                for item_id in json.loads(config.selected_items_ids):
                    item_name = DimensionManager.get_dimension_name(db, config.forecast_by, item_id)
                    if item_name:
                        selected_items_names.append(item_name)

            result.append(ConfigurationResponse(
                id=config.id,
                name=config.name,
                description=config.description,
                config=ForecastConfig(
                    forecastBy=config.forecast_by,
                    selectedItem=selected_item_name,
                    selectedProduct=selected_product_name,
                    selectedCustomer=selected_customer_name,
                    selectedLocation=selected_location_name,
                    selectedItems=selected_items_names if selected_items_names else None,
                    algorithm=config.algorithm,
                    interval=config.interval,
                    historicPeriod=config.historic_period,
                    forecastPeriod=config.forecast_period
                ),
                createdAt=config.created_at.isoformat(),
                updatedAt=config.updated_at.isoformat()
            ))
        
        # Convert Pydantic models to dict for JSON serialization
        return success_response({"configurations": [config.model_dump() for config in result]})
    except Exception as e:
        return error_response(f"Error getting configurations: {str(e)}")

        
@router.post("/configurations")
async def save_configuration(
    request: SaveConfigRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """Save a new configuration"""
    try:
        # Check if configuration name already exists
        existing = db.query(ForecastConfiguration).filter(ForecastConfiguration.name == request.name).first()
        if existing:
            return error_response(f"Configuration with name '{request.name}' already exists", 400)
        
        # Resolve dimension IDs from names
        selected_item_id = None
        selected_product_id = None
        selected_customer_id = None
        selected_location_id = None
        selected_items_ids_json = None

        if request.config.selectedItem:
            selected_item_id = DimensionManager.get_dimension_id(db, request.config.forecastBy, request.config.selectedItem)
        if request.config.selectedProduct:
            selected_product_id = DimensionManager.get_dimension_id(db, 'product', request.config.selectedProduct)
        if request.config.selectedCustomer:
            selected_customer_id = DimensionManager.get_dimension_id(db, 'customer', request.config.selectedCustomer)
        if request.config.selectedLocation:
            selected_location_id = DimensionManager.get_dimension_id(db, 'location', request.config.selectedLocation)
        if request.config.selectedItems:
            selected_items_ids = []
            for item_name in request.config.selectedItems:
                item_id = DimensionManager.get_dimension_id(db, request.config.forecastBy, item_name)
                if item_id:
                    selected_items_ids.append(item_id)
            selected_items_ids_json = json.dumps(selected_items_ids)

        # Create new configuration
        config = ForecastConfiguration(
            name=request.name,
            description=request.description,
            forecast_by=request.config.forecastBy,
            selected_item_id=selected_item_id,
            selected_product_id=selected_product_id,
            selected_customer_id=selected_customer_id,
            selected_location_id=selected_location_id,
            selected_items_ids=selected_items_ids_json, # Store multi-select IDs
            algorithm=request.config.algorithm,
            interval=request.config.interval,
            historic_period=request.config.historicPeriod,
            forecast_period=request.config.forecastPeriod
        )
        
        db.add(config)
        db.commit()
        db.refresh(config)
        
        return success_response({
            "message": "Configuration saved successfully",
            "id": config.id,
            "name": config.name
        })
    except Exception as e:
        db.rollback()
        return error_response(f"Error saving configuration: {str(e)}")

@router.get("/configurations/{config_id}")
async def get_configuration(
    config_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """Get a specific configuration by ID"""
    try:
        config = db.query(ForecastConfiguration).filter(ForecastConfiguration.id == config_id).first()
        if not config:
            return error_response("Configuration not found", 404)
        
        
        # Resolve dimension names from IDs
        selected_item_name = None
        selected_product_name = None
        selected_customer_name = None
        selected_location_name = None
        selected_items_names = None

        if config.selected_item_id:
            selected_item_name = DimensionManager.get_dimension_name(db, config.forecast_by, config.selected_item_id)
        if config.selected_product_id:
            selected_product_name = DimensionManager.get_dimension_name(db, 'product', config.selected_product_id)
        if config.selected_customer_id:
            selected_customer_name = DimensionManager.get_dimension_name(db, 'customer', config.selected_customer_id)
        if config.selected_location_id:
            selected_location_name = DimensionManager.get_dimension_name(db, 'location', config.selected_location_id)
        if config.selected_items_ids:
            selected_items_names = []
            for item_id in json.loads(config.selected_items_ids):
                item_name = DimensionManager.get_dimension_name(db, config.forecast_by, item_id)
                if item_name:
                    selected_items_names.append(item_name)

        return success_response(ConfigurationResponse(
            id=config.id,
            name=config.name,
            description=config.description,
            config=ForecastConfig(
                forecastBy=config.forecast_by,
                selectedItem=selected_item_name,
                selectedProduct=selected_product_name,
                selectedCustomer=selected_customer_name,
                selectedLocation=selected_location_name,
                selectedItems=selected_items_names if selected_items_names else None, # Populate selectedItems
                algorithm=config.algorithm,
                interval=config.interval,
                historicPeriod=config.historic_period,
                forecastPeriod=config.forecast_period
            ),
            createdAt=config.created_at.isoformat(),
            updatedAt=config.updated_at.isoformat()
        ))
    except Exception as e:
        return error_response(f"Error getting configuration: {str(e)}")

@router.put("/configurations/{config_id}")
async def update_configuration(
    config_id: int,
    request: SaveConfigRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """Update an existing configuration"""
    try:
        config = db.query(ForecastConfiguration).filter(ForecastConfiguration.id == config_id).first()
        if not config:
            return error_response("Configuration not found", 404)
        
        # Check if new name conflicts with existing (excluding current config)
        if request.name != config.name:
            existing = db.query(ForecastConfiguration).filter(
                and_(ForecastConfiguration.name == request.name, ForecastConfiguration.id != config_id)
            ).first()
            if existing:
                return error_response(f"Configuration with name '{request.name}' already exists", 400)
        
        
        # Resolve dimension IDs from names
        selected_item_id = None
        selected_product_id = None
        selected_customer_id = None
        selected_location_id = None
        selected_items_ids_json = None

        if request.config.selectedItem:
            selected_item_id = DimensionManager.get_dimension_id(db, request.config.forecastBy, request.config.selectedItem)
        if request.config.selectedProduct:
            selected_product_id = DimensionManager.get_dimension_id(db, 'product', request.config.selectedProduct)
        if request.config.selectedCustomer:
            selected_customer_id = DimensionManager.get_dimension_id(db, 'customer', request.config.selectedCustomer)
        if request.config.selectedLocation:
            selected_location_id = DimensionManager.get_dimension_id(db, 'location', request.config.selectedLocation)
        if request.config.selectedItems:
            selected_items_ids = []
            for item_name in request.config.selectedItems:
                item_id = DimensionManager.get_dimension_id(db, request.config.forecastBy, item_name)
                if item_id:
                    selected_items_ids.append(item_id)
            selected_items_ids_json = json.dumps(selected_items_ids)

        # Update configuration
        config.name = request.name
        config.description = request.description
        config.forecast_by = request.config.forecastBy
        config.selected_item_id = selected_item_id
        config.selected_product_id = selected_product_id
        config.selected_customer_id = selected_customer_id
        config.selected_location_id = selected_location_id
        config.selected_items_ids = selected_items_ids_json # Update multi-select IDs
        config.algorithm = request.config.algorithm
        config.interval = request.config.interval
        config.historic_period = request.config.historicPeriod
        config.forecast_period = request.config.forecastPeriod
        config.updated_at = datetime.utcnow()
        
        db.commit()
        
        return success_response({
            "message": "Configuration updated successfully",
            "id": config.id,
            "name": config.name
        })
    except Exception as e:
        db.rollback()
        return error_response(f"Error updating configuration: {str(e)}")
        
@router.delete("/configurations/{config_id}")
async def delete_configuration(
    config_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """Delete a configuration"""
    try:
        config = db.query(ForecastConfiguration).filter(ForecastConfiguration.id == config_id).first()
        if not config:
            return error_response("Configuration not found", 404)
        
        db.delete(config)
        db.commit()
        
        return success_response({"message": "Configuration deleted successfully"})
    except Exception as e:
        db.rollback()
        return error_response(f"Error deleting configuration: {str(e)}")
