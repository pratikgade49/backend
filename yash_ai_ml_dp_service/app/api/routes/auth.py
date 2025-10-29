from typing import List
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from sqlalchemy import or_
from datetime import timedelta

from app.utils.response import success_response, error_response
from app.core.database import get_db
from app.core.security import get_current_user, require_admin
from app.model.db_models import User
from app.schemas.user import UserCreate, UserLogin, UserResponse, AdminSetActiveRequest
from app.schemas.auth import Token
from app.core.security import create_access_token

router = APIRouter()

@router.get("/admin/users", response_model=List[UserResponse])
async def list_users(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """List all users (admin only)"""
    try:
        require_admin(current_user)
        users = db.query(User).order_by(User.created_at.desc()).all()
        return success_response([
            UserResponse(
                id=u.id,
                username=u.username,
                email=u.email,
                full_name=u.full_name,
                is_active=bool(u.is_active),
                is_approved=bool(u.is_approved),
                is_admin=bool(u.is_admin),
                created_at=u.created_at.isoformat()
            ).model_dump() for u in users
        ])
    except Exception as e:
        return error_response(f"Error listing users: {str(e)}")

@router.post("/admin/users/{user_id}/approve", response_model=UserResponse)
async def approve_user(user_id: int, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Approve a pending user (admin only)"""
    try:
        require_admin(current_user)
        user = db.query(User).filter(User.id == user_id).first()
        if not user:
            return error_response("User not found", 404)
        user.is_approved = True
        db.commit()
        db.refresh(user)
        return success_response(UserResponse(
            id=user.id,
            username=user.username,
            email=user.email,
            full_name=user.full_name,
            is_active=bool(user.is_active),
            is_approved=bool(user.is_approved),
            is_admin=bool(user.is_admin),
            created_at=user.created_at.isoformat()
        ).model_dump())
    except Exception as e:
        return error_response(f"Error approving user: {str(e)}")




@router.post("/admin/users/{user_id}/active", response_model=UserResponse)
async def set_user_active(user_id: int, payload: AdminSetActiveRequest, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Activate/Deactivate a user (admin only)"""
    try:
        require_admin(current_user)
        user = db.query(User).filter(User.id == user_id).first()
        if not user:
            return error_response("User not found", 404)
        user.is_active = bool(payload.is_active)
        db.commit()
        db.refresh(user)

        return success_response(UserResponse(
            id=user.id,
            username=user.username,
            email=user.email,
            full_name=user.full_name,
            is_active=bool(user.is_active),
            is_approved=bool(user.is_approved),
            is_admin=bool(user.is_admin),
            created_at=user.created_at.isoformat()
        ).model_dump())
    except Exception as e:
        return error_response(f"Error setting user active status: {str(e)}")


@router.post("/auth/register", response_model=UserResponse)
async def register(user_data: UserCreate, db: Session = Depends(get_db)):
    """Register a new user"""
    try:
        # Check if username already exists
        existing_user = db.query(User).filter(
            or_(User.username == user_data.username, User.email == user_data.email)
        ).first()

        if existing_user:
            return error_response("Username or email already registered", 400)

        # Create new user
        hashed_password = User.hash_password(user_data.password)
        new_user = User(
            username=user_data.username,
            email=user_data.email,
            hashed_password=hashed_password,
            full_name=user_data.full_name,
            is_active=1,
            is_approved=1  # Auto-approve new users
        )

        db.add(new_user)
        db.commit()
        db.refresh(new_user)

        user_response = UserResponse(
            id=new_user.id,
            username=new_user.username,
            email=new_user.email,
            full_name=new_user.full_name,
            is_active=bool(new_user.is_active),
            is_approved=bool(new_user.is_approved),
            is_admin=bool(new_user.is_admin),
            created_at=new_user.created_at.isoformat()
        )
        return success_response(user_response.model_dump())
    except Exception as e:
        return error_response(f"Error registering user: {str(e)}")


@router.post("/auth/login", response_model=Token)
async def login(user_credentials: UserLogin, db: Session = Depends(get_db)):
    """Login user and return access token"""
    try:
        user = db.query(User).filter(User.username == user_credentials.username).first()

        if not user or not user.verify_password(user_credentials.password):
            return error_response("Incorrect username or password", 401, headers={"WWW-Authenticate": "Bearer"})

        if not user.is_active:
            return error_response("Inactive user", 400)

        if not user.is_approved:
            return error_response("Account not approved yet. Please contact administrator.", 403)


        access_token_expires = timedelta(minutes=30)
        access_token = create_access_token(
            subject=user.username, expires_delta=access_token_expires
        )

        token_data = Token(
            access_token=access_token,
            token_type="bearer",
            user=UserResponse(
                id=user.id,
                username=user.username,
                email=user.email,
                full_name=user.full_name,
                is_active=bool(user.is_active),
                is_approved=bool(user.is_approved),
                is_admin=bool(user.is_admin),
                created_at=user.created_at.isoformat()
            ).model_dump()
        )
        return success_response(token_data.model_dump())
    except Exception as e:
        return error_response(f"Error during login: {str(e)}")


@router.get("/auth/me", response_model=UserResponse)
async def get_current_user_info(current_user: User = Depends(get_current_user)):
    """Get current user information"""
    try:
        return success_response(UserResponse(
            id=current_user.id,
            username=current_user.username,
            email=current_user.email,
            full_name=current_user.full_name,
            is_active=bool(current_user.is_active),
            is_approved=bool(current_user.is_approved),
            is_admin=bool(current_user.is_admin),
            created_at=current_user.created_at.isoformat()
        ).model_dump())
    except Exception as e:
        return error_response(f"Error getting user info: {str(e)}")
