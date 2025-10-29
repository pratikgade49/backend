from pydantic import BaseModel
from .user import UserResponse, UserCreate, UserLogin, AdminSetActiveRequest

class Token(BaseModel):
    access_token: str
    token_type: str
    user: dict
