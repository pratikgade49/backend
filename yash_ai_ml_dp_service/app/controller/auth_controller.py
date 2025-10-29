from sqlalchemy.orm import Session
from sqlalchemy import or_
from app.model.db_models import User
from app.schemas.auth import UserCreate, UserLogin, UserResponse, Token
from app.core.security import create_access_token, decode_access_token
from passlib.context import CryptContext
from typing import Optional
from datetime import timedelta
from app.core.config import get_settings

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")

class AuthController:
    @staticmethod
    def authenticate_user(db: Session, username: str, password: str) -> Optional[User]:
        user = db.query(User).filter(User.username == username).first()
        if not user:
            return None
        if not pwd_context.verify(password, user.hashed_password):
            return None
        return user

    @staticmethod
    def create_user(db: Session, user: UserCreate) -> User:
        hashed_password = pwd_context.hash(user.password)
        db_user = User(username=user.username, email=user.email, hashed_password=hashed_password)
        db.add(db_user)
        db.commit()
        db.refresh(db_user)
        return db_user

    @staticmethod
    def get_user_by_username(db: Session, username: str) -> Optional[User]:
        return db.query(User).filter(User.username == username).first()

    @staticmethod
    def get_user_by_email(db: Session, email: str) -> Optional[User]:
        return db.query(User).filter(User.email == email).first()

    @staticmethod
    def create_access_token_for_user(user: User) -> str:
        settings = get_settings()
        access_token_expires = timedelta(minutes=settings.access_token_expire_minutes)
        return create_access_token(data={"sub": user.username}, expires_delta=access_token_expires)
