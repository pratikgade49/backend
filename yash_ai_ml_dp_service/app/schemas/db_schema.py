from pydantic import BaseModel
from typing import List, Optional, Dict, Any
from datetime import date

class FilterOptionsRequest(BaseModel):
    selectedProducts: Optional[List[str]] = []
    selectedCustomers: Optional[List[str]] = []
    selectedLocations: Optional[List[str]] = []

class DatabaseStats(BaseModel):
    totalRecords: int
    dateRange: Dict[str, str]
    uniqueProducts: int
    uniqueCustomers: int
    uniqueLocations: int

class DataViewRequest(BaseModel):
    product: Optional[str] = ""
    customer: Optional[str] = ""
    location: Optional[str] = ""
    start_date: Optional[str] = ""
    end_date: Optional[str] = ""
    page: int = 1
    page_size: int = 50
    
    class Config:
        # This allows Pydantic to coerce values properly
        str_strip_whitespace = True

class DataViewResponse(BaseModel):
    data: List[Dict[str, Any]]
    total_records: int
    page: int
    page_size: int
    total_pages: int
