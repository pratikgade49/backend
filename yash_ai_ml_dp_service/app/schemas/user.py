from pydantic import BaseModel
from typing import List, Dict, Any, Optional, Union


class UserCreate(BaseModel):
    username: str
    email: str
    password: str
    full_name: Optional[str] = None

class UserLogin(BaseModel):
    username: str
    password: str

class UserResponse(BaseModel):
    id: int
    username: str
    email: str
    full_name: Optional[str] = None
    is_active: bool
    is_approved: Optional[bool] = None
    is_admin: Optional[bool] = None
    created_at: str

class AdminSetActiveRequest(BaseModel):
    is_active: bool
