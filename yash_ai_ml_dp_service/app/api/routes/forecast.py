import json, io, logging
from datetime import datetime
from fastapi import APIRouter, Depends, HTTPException, File, UploadFile
from sqlalchemy.orm import Session
from sqlalchemy import func
from fastapi.responses import StreamingResponse
import pandas as pd

from app.utils.response import success_response, error_response
from app.core.database import get_db
from app.core.security import get_current_user
from app.model.db_models import SavedForecastResult, ForecastData, DimensionManager, User
from app.schemas.forecast import ForecastConfig, ForecastResult, MultiForecastResult
from app.schemas.forecast import SavedForecastRequest
from app.controller.forecast import ForecastingEngine

router = APIRouter()

# Add a global flag to enable/disable caching
ENABLE_MODEL_CACHE = True  # Enable caching to improve performance with parallel execution

@router.post("/upload")
async def upload_file(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """Upload and store data file in PostgreSQL database with duplicate handling"""
    logger = logging.getLogger(__name__)
    cursor = None
    connection = None
    
    try:
        logger.info(f"Upload request received for file: {file.filename}, content_type: {file.content_type}")

        # Read file content
        content = await file.read()
        await file.seek(0)  # Reset for potential re-reads

        # Determine file type and read accordingly
        logger.info(f"Processing file type detection for: {file.filename}")
        df = None
        
        if file.filename.lower().endswith('.csv'):
            logger.info("Detected CSV file, reading with pandas")
            try:
                df = pd.read_csv(io.StringIO(content.decode('utf-8')))
                logger.info(f"CSV parsed successfully. Shape: {df.shape}")
            except UnicodeDecodeError as e:
                logger.error(f"UTF-8 decode error: {str(e)}")
                raise HTTPException(status_code=400, detail="CSV file encoding not supported. Please ensure the file is UTF-8 encoded.")
            except Exception as e:
                logger.error(f"CSV parsing error: {str(e)}")
                raise HTTPException(status_code=400, detail=f"Error reading CSV file: {str(e)}")
                
        elif file.filename.lower().endswith(('.xlsx', '.xls')):
            logger.info("Detected Excel file, reading with pandas")
            try:
                df = pd.read_excel(io.BytesIO(content))
                logger.info(f"Excel parsed successfully. Shape: {df.shape}")
            except Exception as e:
                logger.error(f"Excel parsing error: {str(e)}")
                raise HTTPException(status_code=400, detail=f"Error reading Excel file: {str(e)}. Please ensure the file is a valid Excel format.")
        else:
            logger.error(f"Unsupported file format: {file.filename}")
            raise HTTPException(status_code=400, detail="Unsupported file format. Please upload CSV or Excel files (.csv, .xlsx, .xls).")

        # Check if DataFrame is empty
        if df is None or df.empty:
            logger.error("DataFrame is empty or None")
            raise HTTPException(status_code=400, detail="The uploaded file is empty. Please upload a file with data.")

        logger.info(f"Original columns: {list(df.columns)}")
        logger.info(f"Original shape: {df.shape}")

        # Normalize column names
        df.columns = df.columns.str.lower().str.strip().str.replace(' ', '_').str.replace('-', '_')

        # Validate required columns
        logger.info(f"DataFrame columns after normalization: {list(df.columns)}")
        required_columns = ['date', 'quantity']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            available_columns = list(df.columns)
            logger.error(f"Missing columns: {missing_columns}, Available: {available_columns}")
            raise HTTPException(
                status_code=400,
                detail=f"Missing required columns: {', '.join(missing_columns)}. Available columns: {', '.join(available_columns)}. Please ensure your file contains 'date' and 'quantity' columns."
            )

        # Parse dates with better error handling
        logger.info("Parsing dates...")
        original_date_count = len(df)
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        invalid_dates = df['date'].isna().sum()
        df = df.dropna(subset=['date'])
        valid_dates_count = len(df)

        logger.info(f"Date parsing: {original_date_count} rows, {invalid_dates} invalid, {valid_dates_count} valid")

        if valid_dates_count == 0:
            logger.error("No valid dates found")
            raise HTTPException(status_code=400, detail="No valid dates found in the 'date' column. Please ensure dates are in a recognizable format (e.g., YYYY-MM-DD, MM/DD/YYYY).")

        if invalid_dates > 0:
            logger.warning(f"Found {invalid_dates} invalid date entries, {valid_dates_count} valid dates remaining")

        # Convert quantity to numeric with better error handling
        logger.info("Converting quantity to numeric...")
        original_quantity_count = len(df)
        df['quantity'] = pd.to_numeric(df['quantity'], errors='coerce')
        invalid_quantities = df['quantity'].isna().sum()
        df = df.dropna(subset=['quantity'])
        valid_quantities_count = len(df)

        logger.info(f"Quantity parsing: {original_quantity_count} rows, {invalid_quantities} invalid, {valid_quantities_count} valid")

        if valid_quantities_count == 0:
            logger.error("No valid quantities found")
            raise HTTPException(status_code=400, detail="No valid numeric values found in the 'quantity' column. Please ensure quantities contain numeric values.")

        if invalid_quantities > 0:
            logger.warning(f"Found {invalid_quantities} invalid quantity entries, {valid_quantities_count} valid quantities remaining")

        logger.info(f"After validation: {len(df)} rows remaining")
        
        # Define string fields
        string_fields = [
            'product', 'product_group', 'product_hierarchy', 
            'location', 'location_region', 
            'customer', 'customer_group', 'customer_region',
            'ship_to_party', 'sold_to_party', 'uom'
        ]
        
        # Convert string fields to strings
        for field in string_fields:
            if field in df.columns:
                df[field] = df[field].fillna('').astype(str)
        
        # Get a direct connection to use psycopg2
        try:
            connection = db.connection().connection
            cursor = connection.cursor()
            logger.info("Database connection established")
        except Exception as e:
            logger.error(f"Database connection error: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Database connection failed: {str(e)}")
        
        # Map columns to database fields - only use columns that exist in the file
        core_columns = ['product', 'quantity', 'location', 'customer', 'date']
        optional_columns = [
            'product_group', 'product_hierarchy', 'location_region', 
            'customer_group', 'customer_region', 'ship_to_party', 
            'sold_to_party', 'uom', 'unit_price'
        ]
        
        # Only include columns that actually exist in the dataframe
        columns = [col for col in core_columns if col in df.columns]
        columns.extend([col for col in optional_columns if col in df.columns])
        
        logger.info(f"Columns to insert: {columns}")
        columns_str = ', '.join(columns)
        columns_str += ', created_at, updated_at'
        
        logger.info(f"Preparing to insert {len(df)} rows with columns: {columns}")
        
        # Handle duplicates by checking each row individually
        inserted_count = 0
        duplicate_count = 0
        error_count = 0
        
        for idx, (_, row) in enumerate(df.iterrows()):
            try:
                # Check if record already exists (only if we have the required fields for uniqueness)
                if all(col in df.columns for col in ['product', 'customer', 'location', 'date']):
                    check_sql = """
                    SELECT COUNT(*) FROM forecast_data 
                    WHERE product = %s AND customer = %s AND location = %s AND date = %s
                    """
                    cursor.execute(check_sql, [
                        str(row.get('product', '')),
                        str(row.get('customer', '')),
                        str(row.get('location', '')),
                        row['date'].date() if hasattr(row['date'], 'date') else row['date']
                    ])
                    
                    exists = cursor.fetchone()[0] > 0
                    
                    if exists:
                        duplicate_count += 1
                        continue
                
                # Prepare values for insertion
                values = []
                row_params = []
                
                for col in columns:
                    if col in df.columns:
                        value = row[col]
                        if pd.isna(value) or value == '':
                            values.append('NULL')
                        elif col == 'date':
                            values.append('%s')
                            row_params.append(value.date() if hasattr(value, 'date') else value)
                        else:
                            values.append('%s')
                            row_params.append(str(value) if col in string_fields else value)
                    else:
                        values.append('NULL')
                
                # Add created_at and updated_at
                now = datetime.utcnow()
                values.append('%s')
                values.append('%s')
                row_params.append(now)
                row_params.append(now)
                
                # Insert the row
                insert_sql = f"INSERT INTO forecast_data ({columns_str}) VALUES ({', '.join(values)})"
                cursor.execute(insert_sql, row_params)
                inserted_count += 1
                
                # Commit every 100 rows for better performance
                if (idx + 1) % 100 == 0:
                    connection.commit()
                    logger.info(f"Processed {idx + 1} rows... (Inserted: {inserted_count}, Duplicates: {duplicate_count})")
                    
            except Exception as e:
                error_count += 1
                logger.error(f"Error inserting row {idx + 1}: {str(e)}")
                # Continue with next row instead of failing entire upload
                continue
        
        # Final commit
        connection.commit()
        logger.info(f"Transaction committed. Inserted: {inserted_count}, Duplicates: {duplicate_count}, Errors: {error_count}")
        
        # Get total records count
        try:
            total_records = db.query(func.count(ForecastData.id)).scalar()
        except Exception as e:
            logger.warning(f"Could not fetch total records count: {str(e)}")
            total_records = inserted_count

        logger.info(f"Upload completed: inserted={inserted_count}, duplicates={duplicate_count}, total_in_db={total_records}")

        return success_response({
            "message": "File processed and stored in database successfully",
            "inserted": inserted_count,
            "duplicates": duplicate_count,
            "errors": error_count,
            "totalRecords": total_records,
            "filename": file.filename
        })

    except HTTPException as http_exc:
        logger.error(f"HTTP Exception: {http_exc.detail}")
        if connection:
            connection.rollback()
        raise http_exc
    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}", exc_info=True)
        if connection:
            connection.rollback()
        return error_response(f"Error processing file: {str(e)}")
    finally:
        if cursor:
            cursor.close()
            
# Add a global flag to enable/disable caching

@router.get("/saved_forecasts")
async def get_saved_forecasts(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """Get all saved forecasts for the current user"""
    try:
        saved_forecasts = db.query(SavedForecastResult).filter(
            SavedForecastResult.user_id == current_user.id
        ).order_by(SavedForecastResult.created_at.desc()).all()

        result = []
        for forecast in saved_forecasts:
            try:
                forecast_config = ForecastConfig(**json.loads(forecast.forecast_config))
                forecast_data = json.loads(forecast.forecast_data)

                result.append({
                    'id': forecast.id,
                    'user_id': forecast.user_id,
                    'name': forecast.name,
                    'description': forecast.description,
                    'forecast_config': forecast_config.dict(),
                    'forecast_data': forecast_data,
                    'created_at': forecast.created_at.isoformat(),
                    'updated_at': forecast.updated_at.isoformat()
                })
            except Exception as e:
                print(f"Error parsing saved forecast {forecast.id}: {e}")
                continue

        return success_response(result)
    except Exception as e:
        return error_response(f"Error getting saved forecasts: {str(e)}")


@router.post("/saved_forecasts")
async def save_forecast(
    request: SavedForecastRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """Save a forecast result"""
    try:
        saved_forecast = SavedForecastResult(
            user_id=current_user.id,
            name=request.name,
            description=request.description,
            forecast_config=json.dumps(request.forecast_config),  # Already a dict, json.dumps handles it
            forecast_data=json.dumps(request.forecast_data)       # Already a dict, json.dumps handles it
        )

        db.add(saved_forecast)
        db.commit()
        db.refresh(saved_forecast)

        return success_response({
            "message": "Forecast saved successfully",
            "id": saved_forecast.id
        })
    except Exception as e:
        db.rollback()
        return error_response(str(e))

@router.delete("/saved_forecasts/{forecast_id}")
async def delete_saved_forecast(
    forecast_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """Delete a saved forecast (only if it belongs to the current user)"""
    try:
        saved_forecast = db.query(SavedForecastResult).filter(
            SavedForecastResult.id == forecast_id,
            SavedForecastResult.user_id == current_user.id
        ).first()

        if not saved_forecast:
            return error_response("Saved forecast not found or you don't have permission to delete it", 404)

        db.delete(saved_forecast)
        db.commit()

        return success_response({"message": "Saved forecast deleted successfully"})
    except Exception as e:
        db.rollback()
        return error_response(f"Error deleting saved forecast: {str(e)}")



ENABLE_MODEL_CACHE = True  # Enable caching to improve performance with parallel execution

@router.post("/forecast")
def generate_forecast(
    config: ForecastConfig,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """Generate forecast using data from database"""
    try:
        print(f"\n=== FORECAST REQUEST DEBUG ===")
        print(f"User: {current_user.username}")
        print(f"Config: {config.dict()}")
        # Initialize process log
        process_log = []
        process_log.append("=== Forecast Request Received ===")
        process_log.append(f"Multi-select mode: {config.multiSelect}")
        process_log.append(f"Advanced mode: {config.advancedMode}")
        process_log.append(f"Selected products: {config.selectedProducts}")
        process_log.append(f"Selected customers: {config.selectedCustomers}")
        process_log.append(f"Selected locations: {config.selectedLocations}")
        process_log.append(f"Selected items: {config.selectedItems}")

        if config.multiSelect or config.forecastBy == 'multi':
            if config.advancedMode:
                # Advanced mode: precise Product-Customer-Location combinations
                process_log.append("Running advanced mode (precise combinations)")
                # Check if all three dimensions are selected for advanced mode
                if not (config.selectedProducts and config.selectedCustomers and config.selectedLocations):
                    process_log.append("ERROR: Advanced mode requires all three dimensions")
                    raise ValueError("Advanced mode requires selection of Products, Customers, and Locations")
                result = ForecastingEngine.generate_forecast_three_dimensions(db, config, 
                    config.selectedProducts, config.selectedCustomers, config.selectedLocations, process_log)

                # Auto-save the forecast result
                try:
                    auto_save_name = f"Auto-saved Multi-Forecast {datetime.now().strftime('%Y-%m-%d %H:%M')}"
                    auto_save_description = "Automatically saved multi-forecast result"

                    # Check if a forecast with this name already exists
                    existing = db.query(SavedForecastResult).filter(
                        SavedForecastResult.user_id == current_user.id,
                        SavedForecastResult.name == auto_save_name
                    ).first()

                    if not existing:
                        saved_forecast = SavedForecastResult(
                            user_id=current_user.id,
                            name=auto_save_name,
                            description=auto_save_description,
                            forecast_config=json.dumps(config.dict()),
                            forecast_data=json.dumps(result.dict())
                        )
                        db.add(saved_forecast)
                        db.commit()
                        process_log.append(f"Multi-forecast automatically saved as '{auto_save_name}'")
                    else:
                        # If exists, append a number to make it unique
                        counter = 1
                        new_name = f"{auto_save_name} ({counter})"
                        while db.query(SavedForecastResult).filter(
                            SavedForecastResult.user_id == current_user.id,
                            SavedForecastResult.name == new_name
                        ).first():
                            counter += 1
                            new_name = f"{auto_save_name} ({counter})"

                        saved_forecast = SavedForecastResult(
                            user_id=current_user.id,
                            name=new_name,
                            description=auto_save_description,
                            forecast_config=json.dumps(config.dict()),
                            forecast_data=json.dumps(result.dict())
                        )
                        db.add(saved_forecast)
                        db.commit()
                        process_log.append(f"Multi-forecast automatically saved as '{new_name}'")
                except Exception as save_error:
                    process_log.append(f"Warning: Could not auto-save multi-forecast: {str(save_error)}")

                return result
            else:
                # Multi-selection mode - check if it's flexible multi-select or simple multi-select
                selected_dimensions = 0
                if config.selectedProducts: selected_dimensions += 1
                if config.selectedCustomers: selected_dimensions += 1
                if config.selectedLocations: selected_dimensions += 1

                process_log.append(f"Multi-select mode: {selected_dimensions} dimensions selected")

                if selected_dimensions >= 2:
                    # Flexible multi-select mode (2 or 3 dimensions with aggregation)
                    result = ForecastingEngine.generate_multi_forecast(db, config, process_log)

                    # Auto-save the forecast result
                    try:
                        auto_save_name = f"Auto-saved Multi-Forecast {datetime.now().strftime('%Y-%m-%d %H:%M')}"
                        auto_save_description = "Automatically saved multi-forecast result"

                        # Check if a forecast with this name already exists
                        existing = db.query(SavedForecastResult).filter(
                            SavedForecastResult.user_id == current_user.id,
                            SavedForecastResult.name == auto_save_name
                        ).first()

                        if not existing:
                            saved_forecast = SavedForecastResult(
                                user_id=current_user.id,
                                name=auto_save_name,
                                description=auto_save_description,
                                forecast_config=json.dumps(config.dict()),
                                forecast_data=json.dumps(result.dict())
                            )
                            db.add(saved_forecast)
                            db.commit()
                            process_log.append(f"Multi-forecast automatically saved as '{auto_save_name}'")
                        else:
                            # If exists, append a number to make it unique
                            counter = 1
                            new_name = f"{auto_save_name} ({counter})"
                            while db.query(SavedForecastResult).filter(
                                SavedForecastResult.user_id == current_user.id,
                                SavedForecastResult.name == new_name
                            ).first():
                                counter += 1
                                new_name = f"{auto_save_name} ({counter})"

                            saved_forecast = SavedForecastResult(
                                user_id=current_user.id,
                                name=new_name,
                                description=auto_save_description,
                                forecast_config=json.dumps(config.dict()),
                                forecast_data=json.dumps(result.dict())
                            )
                            db.add(saved_forecast)
                            db.commit()
                            process_log.append(f"Multi-forecast automatically saved as '{new_name}'")
                    except Exception as save_error:
                        process_log.append(f"Warning: Could not auto-save multi-forecast: {str(save_error)}")

                    return result
                else:
                    # This shouldn't happen with proper frontend validation
                    process_log.append("ERROR: Multi-select mode requires at least 2 dimensions")
                    raise ValueError("Multi-select mode requires at least 2 dimensions")

        elif config.selectedItems and len(config.selectedItems) > 1:
            # Simple mode multi-select
            process_log.append("Running simple multi-select mode")
            result = ForecastingEngine.generate_simple_multi_forecast(db, config, process_log)

            # Auto-save the forecast result
            try:
                auto_save_name = f"Auto-saved Multi-Forecast {datetime.now().strftime('%Y-%m-%d %H:%M')}"
                auto_save_description = "Automatically saved multi-forecast result"

                # Check if a forecast with this name already exists
                existing = db.query(SavedForecastResult).filter(
                    SavedForecastResult.user_id == current_user.id,
                    SavedForecastResult.name == auto_save_name
                ).first()

                if not existing:
                    saved_forecast = SavedForecastResult(
                        user_id=current_user.id,
                        name=auto_save_name,
                        description=auto_save_description,
                        forecast_config=json.dumps(config.dict()),
                        forecast_data=json.dumps(result.dict())
                    )
                    db.add(saved_forecast)
                    db.commit()
                    process_log.append(f"Multi-forecast automatically saved as '{auto_save_name}'")
                else:
                    # If exists, append a number to make it unique
                    counter = 1
                    new_name = f"{auto_save_name} ({counter})"
                    while db.query(SavedForecastResult).filter(
                        SavedForecastResult.user_id == current_user.id,
                        SavedForecastResult.name == new_name
                    ).first():
                        counter += 1
                        new_name = f"{auto_save_name} ({counter})"

                    saved_forecast = SavedForecastResult(
                        user_id=current_user.id,
                        name=new_name,
                        description=auto_save_description,
                        forecast_config=json.dumps(config.dict()),
                        forecast_data=json.dumps(result.dict())
                    )
                    db.add(saved_forecast)
                    db.commit()
                    process_log.append(f"Multi-forecast automatically saved as '{new_name}'")
            except Exception as save_error:
                process_log.append(f"Warning: Could not auto-save multi-forecast: {str(save_error)}")

            return result
        else:
            # Single selection mode (backward compatibility)
            process_log.append("Running single selection mode")
            result = ForecastingEngine.generate_forecast(db, config, process_log)

            # Auto-save the forecast result
            try:
                auto_save_name = f"Auto-saved Forecast {datetime.now().strftime('%Y-%m-%d %H:%M')}"
                auto_save_description = "Automatically saved forecast result"

                # Check if a forecast with this name already exists
                existing = db.query(SavedForecastResult).filter(
                    SavedForecastResult.user_id == current_user.id,
                    SavedForecastResult.name == auto_save_name
                ).first()

                if not existing:
                    saved_forecast = SavedForecastResult(
                        user_id=current_user.id,
                        name=auto_save_name,
                        description=auto_save_description,
                        forecast_config=json.dumps(config.dict()),
                        forecast_data=json.dumps(result.dict())
                    )
                    db.add(saved_forecast)
                    db.commit()
                    process_log.append(f"Forecast automatically saved as '{auto_save_name}'")
                else:
                    # If exists, append a number to make it unique
                    counter = 1
                    new_name = f"{auto_save_name} ({counter})"
                    while db.query(SavedForecastResult).filter(
                        SavedForecastResult.user_id == current_user.id,
                        SavedForecastResult.name == new_name
                    ).first():
                        counter += 1
                        new_name = f"{auto_save_name} ({counter})"

                    saved_forecast = SavedForecastResult(
                        user_id=current_user.id,
                        name=new_name,
                        description=auto_save_description,
                        forecast_config=json.dumps(config.dict()),
                        forecast_data=json.dumps(result.dict())
                    )
                    db.add(saved_forecast)
                    db.commit()
                    process_log.append(f"Forecast automatically saved as '{new_name}'")
            except Exception as save_error:
                process_log.append(f"Warning: Could not auto-save forecast: {str(save_error)}")

            return success_response(result)

    except HTTPException as he:
        # Re-raise HTTP exceptions (like 401)
        raise he
    except ValueError as ve:
        print(f"ValueError in forecast: {str(ve)}")
        return error_response(str(ve))
    except Exception as e:
        print(f"Error generating forecast: {str(e)}")
        import traceback
        traceback.print_exc()
        return error_response(f"Error generating forecast: {str(e)}")

from fastapi.responses import StreamingResponse # type: ignore


 
@router.post("/download_forecast_excel")
async def download_forecast_excel(
    request: dict,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """Download single forecast data as Excel"""
    try:
        result = ForecastResult(**request['forecastResult'])
        forecast_by = request.get('forecastBy', '')
        selected_item = request.get('selectedItem', '')
 
        # Prepare data with selected items
        hist = result.historicData
        fore = result.forecastData
 
        # Initialize all variables
        product = ''
        customer = ''
        location = ''

        product_name = ''
        customer_name = ''
        location_name = ''

        # Handle combination data from result
        if result.combination:
            product = result.combination.get('product', '')
            customer = result.combination.get('customer', '')
            location = result.combination.get('location', '')
        else:
            if forecast_by == 'product':
                product = selected_item
            elif forecast_by == 'customer':
                customer = selected_item
            elif forecast_by == 'location':
                location = selected_item

        # Assign names
        product_name = str(product)
        customer_name = str(customer)
        location_name = str(location)
        
        # Create comprehensive Excel data
        hist_rows = []
        fore_rows = []
 
        for d in hist:
            hist_rows.append({
                "Product": product_name,
                "Customer": customer_name,
                "Location": location_name,
                "Date": d.date,
                "Period": d.period,
                "Quantity": d.quantity,
                "Type": "Historical"
            })
 
        for d in fore:
            fore_rows.append({
                "Product": product_name,
                "Customer": customer_name,
                "Location": location_name,
                "Date": d.date,
                "Period": d.period,
                "Quantity": d.quantity,
                "Type": "Forecast"
            })
 
        all_rows = hist_rows + fore_rows
 
        # Create DataFrame
        df = pd.DataFrame(all_rows)
 
        # Add configuration details
        config_df = pd.DataFrame([{
            "Algorithm": result.selectedAlgorithm,
            "Accuracy": result.accuracy,
            "MAE": result.mae,
            "RMSE": result.rmse,
            "Trend": result.trend,
            "Historic Periods": len(result.historicData),
            "Forecast Periods": len(result.forecastData)
        }])
 
        # Write to Excel in memory
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine="xlsxwriter") as writer:
            # Main forecast data
            df.to_excel(writer, index=False, sheet_name="Forecast Data")
 
            # Configuration details
            config_df.to_excel(writer, index=False, sheet_name="Configuration")
 
            # If multiple algorithms were compared, include them
            if result.allAlgorithms:
                algo_data = []
                for algo in result.allAlgorithms:
                    algo_data.append({
                        "Algorithm": algo.algorithm,
                        "Accuracy": algo.accuracy,
                        "MAE": algo.mae,
                        "RMSE": algo.rmse,
                        "Trend": algo.trend
                    })
                algo_df = pd.DataFrame(algo_data)
                algo_df.to_excel(writer, index=False, sheet_name="All Algorithms")
 
        output.seek(0)
 
        # Create filename with selected items - sanitize for filesystem
        filename_parts = []
        if product:
            # Remove/replace special characters
            safe_product = "".join(c for c in str(product) if c.isalnum() or c in (' ', '-', '_')).strip()
            if safe_product:
                filename_parts.append(safe_product)
        if customer:
            safe_customer = "".join(c for c in str(customer) if c.isalnum() or c in (' ', '-', '_')).strip()
            if safe_customer:
                filename_parts.append(safe_customer)
        if location:
            safe_location = "".join(c for c in str(location) if c.isalnum() or c in (' ', '-', '_')).strip()
            if safe_location:
                filename_parts.append(safe_location)

        filename_base = "_".join(filename_parts) if filename_parts else "forecast"
        filename = f"{filename_base}_forecast_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"

        return StreamingResponse(
            output,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": f"attachment; filename={filename}"}
        )
        

    except Exception as e:
        return error_response(f"Error generating Excel: {str(e)}")
 
@router.post("/download_multi_forecast_excel")
async def download_multi_forecast_excel(
    request: dict,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """Download multi-forecast data as Excel with all combinations"""
    try:
        multi_result = MultiForecastResult(**request['multiForecastResult'])
 
        # Prepare comprehensive data for all combinations
        all_data = []
        summary_data = []
 
        for result in multi_result.results:
            combination = result.combination or {}
            product = combination.get('product', '')
            customer = combination.get('customer', '')
            location = combination.get('location', '')
            
            # Fix: For simple multi-select mode, combination may be a single dimension with multiple items
            # If combination is empty or missing keys, try to get from selectedItems in summary or elsewhere
            if not product and not customer and not location:
                # Try to get dimension name and items from result.combination keys and values
                if result.combination and len(result.combination) == 1:
                    dim_name = list(result.combination.keys())[0]
                    dim_value = result.combination[dim_name]
                    if isinstance(dim_value, list):
                        # Multiple items selected, join them as string
                        dim_value_str = ", ".join(dim_value)
                    else:
                        dim_value_str = str(dim_value)
                    if dim_name == 'product':
                        product = dim_value_str
                    elif dim_name == 'customer':
                        customer = dim_value_str
                    elif dim_name == 'location':
                        location = dim_value_str
 
            # Add summary row for this combination
            summary_data.append({
                "Product": product,
                "Customer": customer,
                "Location": location,
                "Algorithm": result.selectedAlgorithm,
                "Accuracy": result.accuracy,
                "MAE": result.mae,
                "RMSE": result.rmse,
                "Trend": result.trend,
                "Historic_Periods": len(result.historicData),
                "Forecast_Periods": len(result.forecastData)
            })
 
            # Add historical data
            for d in result.historicData:
                all_data.append({
                    "Product": product,
                    "Customer": customer,
                    "Location": location,
                    "Date": d.date,
                    "Period": d.period,
                    "Quantity": d.quantity,
                    "Type": "Historical",
                    "Algorithm": result.selectedAlgorithm,
                    "Accuracy": result.accuracy
                })
 
            # Add forecast data
            for d in result.forecastData:
                all_data.append({
                    "Product": product,
                    "Customer": customer,
                    "Location": location,
                    "Date": d.date,
                    "Period": d.period,
                    "Quantity": d.quantity,
                    "Type": "Forecast",
                    "Algorithm": result.selectedAlgorithm,
                    "Accuracy": result.accuracy
                })
 
        # Create DataFrames
        all_df = pd.DataFrame(all_data)
        summary_df = pd.DataFrame(summary_data)
 
        # Create overall summary
        overall_summary = pd.DataFrame([{
            "Total_Combinations": multi_result.totalCombinations,
            "Successful_Combinations": multi_result.summary['successfulCombinations'],
            "Failed_Combinations": multi_result.summary['failedCombinations'],
            "Average_Accuracy": multi_result.summary['averageAccuracy'],
            "Best_Combination": f"{multi_result.summary['bestCombination']['combination'].get('product', '')} → {multi_result.summary['bestCombination']['combination'].get('customer', '')} → {multi_result.summary['bestCombination']['combination'].get('location', '')}",
            "Best_Accuracy": multi_result.summary['bestCombination']['accuracy'],
            "Worst_Combination": f"{multi_result.summary['worstCombination']['combination'].get('product', '')} → {multi_result.summary['worstCombination']['combination'].get('customer', '')} → {multi_result.summary['worstCombination']['combination'].get('location', '')}",
            "Worst_Accuracy": multi_result.summary['worstCombination']['accuracy']
        }])
 
        # Write to Excel in memory
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine="xlsxwriter") as writer:
            # All forecast data
            all_df.to_excel(writer, index=False, sheet_name="All Forecast Data")
 
            # Summary by combination
            summary_df.to_excel(writer, index=False, sheet_name="Combination Summary")
 
            # Overall summary
            overall_summary.to_excel(writer, index=False, sheet_name="Overall Summary")
 
            # Failed combinations if any
            if multi_result.summary['failedCombinations'] > 0:
                failed_df = pd.DataFrame(multi_result.summary['failedDetails'])
                failed_df.to_excel(writer, index=False, sheet_name="Failed Combinations")
 
        output.seek(0)
 
        # Create filename
        filename = f"multi_forecast_{multi_result.totalCombinations}combinations_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
 
        return StreamingResponse(
            output,
            media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            headers={"Content-Disposition": f"attachment; filename={filename}"}
        )

    except Exception as e:
        return error_response(f"Error generating multi-forecast Excel: {str(e)}")
    