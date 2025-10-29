from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from sqlalchemy import func
from sqlalchemy.sql import distinct
from datetime import datetime

from app.utils.response import success_response, error_response
from app.core.database import get_db
from app.core.security import get_current_user
from app.model import ForecastData, ProductDimension, CustomerDimension, LocationDimension, User, DimensionManager
from app.schemas.db_schema import FilterOptionsRequest, DatabaseStats, DataViewRequest, DataViewResponse

router = APIRouter()

@router.get("/database/stats")
async def get_database_stats(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    try:
        total_records = db.query(func.count(ForecastData.id)).scalar()

        # Get date range
        min_date = db.query(func.min(ForecastData.date)).scalar()
        max_date = db.query(func.max(ForecastData.date)).scalar()

        # Get unique counts
        unique_products = db.query(func.count(distinct(ForecastData.product))).scalar()
        unique_customers = db.query(func.count(distinct(ForecastData.customer))).scalar()
        unique_locations = db.query(func.count(distinct(ForecastData.location))).scalar()

        stats = DatabaseStats(
            totalRecords=total_records or 0,
            dateRange={
                "start": min_date.strftime('%Y-%m-%d') if min_date else "No data",
                "end": max_date.strftime('%Y-%m-%d') if max_date else "No data"
            },
            uniqueProducts=unique_products or 0,
            uniqueCustomers=unique_customers or 0,
            uniqueLocations=unique_locations or 0
        )
        return success_response(stats.model_dump())
    except Exception as e:
        return error_response(f"Error getting database stats: {str(e)}")

@router.get("/database/options")
async def get_database_options(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    try:
        products = db.query(distinct(ForecastData.product)).filter(ForecastData.product.isnot(None)).all()
        customers = db.query(distinct(ForecastData.customer)).filter(ForecastData.customer.isnot(None)).all()
        locations = db.query(distinct(ForecastData.location)).filter(ForecastData.location.isnot(None)).all()

        result = {
            "products": sorted([p[0] for p in products if p[0]]),
            "customers": sorted([c[0] for c in customers if c[0]]),
            "locations": sorted([l[0] for l in locations if l[0]])
        }
        return success_response(result)
    except Exception as e:
        return error_response(f"Error getting database options: {str(e)}")

@router.post("/database/filtered_options")
async def get_filtered_options(
    filters: dict,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    
    try:
        query = db.query(ForecastData)
        # Apply filters
        selected_products = filters.get('selectedProducts', [])
        selected_customers = filters.get('selectedCustomers', [])
        selected_locations = filters.get('selectedLocations', [])

        if selected_products:
            query = query.filter(ForecastData.product.in_(selected_products))
        if selected_customers:
            query = query.filter(ForecastData.customer.in_(selected_customers))
        if selected_locations:
            query = query.filter(ForecastData.location.in_(selected_locations))

        # Get filtered unique values
        products = query.with_entities(distinct(ForecastData.product)).filter(ForecastData.product.isnot(None)).all()
        customers = query.with_entities(distinct(ForecastData.customer)).filter(ForecastData.customer.isnot(None)).all()
        locations = query.with_entities(distinct(ForecastData.location)).filter(ForecastData.location.isnot(None)).all()

        result = {
            "products": sorted([p[0] for p in products if p[0]]),
            "customers": sorted([c[0] for c in customers if c[0]]),
            "locations": sorted([l[0] for l in locations if l[0]])
        }

        return success_response(result)
    except Exception as e:
        return error_response(f"Error getting filtered options: {str(e)}")





@router.post("/database/view", response_model=DataViewResponse)
async def view_database_data(
    request: DataViewRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):  
    """View database data with filters and pagination"""
    try:
        # Build query with filters
        query = db.query(ForecastData)
        
        if request.product:
            query = query.filter(ForecastData.product == request.product)
        if request.customer:
            query = query.filter(ForecastData.customer == request.customer)
        if request.location:
            query = query.filter(ForecastData.location == request.location)
        from datetime import datetime

        if request.start_date and request.start_date.strip():
            try:
                start_date = datetime.strptime(request.start_date, '%Y-%m-%d').date()
                query = query.filter(ForecastData.date >= start_date)
            except ValueError:
                raise HTTPException(status_code=400, detail="Invalid start_date format. Use YYYY-MM-DD.")

        if request.end_date and request.end_date.strip():
            try:
                end_date = datetime.strptime(request.end_date, '%Y-%m-%d').date()
                query = query.filter(ForecastData.date <= end_date)
            except ValueError:
                raise HTTPException(status_code=400, detail="Invalid end_date format. Use YYYY-MM-DD.")

        
        # Get total count
        total_records = query.count()
        
        # Apply pagination
        offset = (request.page - 1) * request.page_size
        results = query.order_by(ForecastData.date.desc()).offset(offset).limit(request.page_size).all()
        
        # Convert to dict format
        data = []
        for record in results:
            row_data = {
                'id': record.id,
                'product': getattr(record, 'product', None),
                'customer': getattr(record, 'customer', None),
                'location': getattr(record, 'location', None),
                'quantity': float(record.quantity) if getattr(record, 'quantity', None) else 0,
                'date': record.date.strftime('%Y-%m-%d') if getattr(record, 'date', None) else None,
                'uom': getattr(record, 'uom', None),
                'unit_price': float(record.unit_price) if getattr(record, 'unit_price', None) else None,
            }

             # Add optional fields only if they exist on the model
            optional_fields = ['product_group', 'product_hierarchy', 'location_region', 
                            'customer_group', 'customer_region', 'ship_to_party', 
                            'sold_to_party', 'created_at', 'updated_at']
            
            for field in optional_fields:
                value = getattr(record, field, None)
                if value is not None:
                    if field in ['created_at', 'updated_at'] and hasattr(value, 'isoformat'):
                        row_data[field] = value.isoformat()
                    else:
                        row_data[field] = value
            data.append(row_data)
        
        total_pages = (total_records + request.page_size - 1) // request.page_size
        
        response = DataViewResponse(
            data=data,
            total_records=total_records,
            page=request.page,
            page_size=request.page_size,
            total_pages=total_pages
        )
        return response
    except Exception as e:
        return error_response(f"Error viewing database data: {str(e)}")

