import io, os, requests
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, File, UploadFile
from sqlalchemy.orm import Session
from sqlalchemy import distinct, func
from sqlalchemy.exc import IntegrityError

from app.utils.response import success_response, error_response
from app.core.database import get_db
from app.core.security import get_current_user
from app.model.db_models import ExternalFactorData, User
from app.controller.validation import DateRangeValidator


FRED_API_KEY = os.getenv("FRED_API_KEY")
FRED_API_BASE_URL = "https://api.stlouisfed.org/fred/series/observations"

router = APIRouter()


@router.get("/external_factors")
async def get_external_factors(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """Get unique values for external factors from database"""
    try:
        factors = db.query(distinct(ExternalFactorData.factor_name)).filter(ExternalFactorData.factor_name.isnot(None)).all()

        return success_response({
            "external_factors": sorted([f[0] for f in factors if f[0]])
        })
    except Exception as e:
        return error_response(f"Error getting external factors: {str(e)}")


@router.post("/upload_external_factors")
async def upload_external_factors(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):  
    print("Endpoint hit")
    """Upload and store external factor data file in MySQL database"""
    try:
        # Read file content
        content = await file.read()

        # Determine file type and read accordingly
        if file.filename.endswith('.csv'):
            df = pd.read_csv(io.StringIO(content.decode('utf-8')))
        elif file.filename.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(io.BytesIO(content))
        else:
            raise HTTPException(status_code=400, detail="Unsupported file format. Please upload CSV or Excel files.")

        # Normalize column names
        df.columns = df.columns.str.lower().str.strip().str.replace(' ', '_')

        # Validate required columns
        if 'date' not in df.columns or 'factor_name' not in df.columns or 'factor_value' not in df.columns:
            raise HTTPException(status_code=400, detail="Data must contain 'date', 'factor_name', and 'factor_value' columns")

        # Parse dates
        df['date'] = pd.to_datetime(df['date'], errors='coerce')
        df = df.dropna(subset=['date'])

        # Convert quantity to numeric
        df['factor_value'] = pd.to_numeric(df['factor_value'], errors='coerce')
        df = df.dropna(subset=['factor_value'])

        # Validate date ranges
        validation_result = DateRangeValidator.validate_upload_data(df, db)

        # Prepare records for batch insert
        records_to_insert = []
        existing_records = set()

        # Fetch existing records keys to avoid duplicates
        existing_query = db.query(ExternalFactorData.date, ExternalFactorData.factor_name).all()
        for rec in existing_query:
            existing_records.add((rec.date, rec.factor_name))

        for _, row in df.iterrows():
            # Fix: avoid calling .date() if already datetime.date
            date_value = row['date']
            if hasattr(date_value, 'date'):
                date_value = date_value.date()
            key = (date_value, row['factor_name'])
            if key not in existing_records:
                record_data = {
                    'date': date_value,
                    'factor_name': row['factor_name'],
                    'factor_value': row['factor_value']
                }
                records_to_insert.append(ExternalFactorData(**record_data))
            else:
                # Count duplicates
                pass

        # Bulk save all new records
        db.bulk_save_objects(records_to_insert)
        db.commit()

        inserted_count = len(records_to_insert)
        duplicate_count = len(df) - inserted_count

        # Get updated statistics
        total_records = db.query(func.count(ExternalFactorData.id)).scalar()


        response = {
            "message": "File processed and stored in database successfully",
            "inserted": inserted_count,
            "duplicates": duplicate_count,
            "totalRecords": total_records,
            "filename": file.filename,
            "validation": validation_result
        }

        return success_response(response)

    except Exception as e:
        return error_response(f"Error processing file: {str(e)}")


