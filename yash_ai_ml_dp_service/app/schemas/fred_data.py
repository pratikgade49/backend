from pydantic import BaseModel
from typing import List, Dict, Any, Optional
from datetime import date


class FredDataRequest(BaseModel):
    series_ids: List[str]
    start_date: Optional[date] = None
    end_date: Optional[date] = None


class FredDataResponse(BaseModel):
    message: str
    inserted: int
    duplicates: int
    series_processed: int
    series_details: List[Dict[str, Any]]
