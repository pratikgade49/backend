from sqlalchemy.orm import Session
from app.model.db_models import User
from app.schemas.user import UserResponse
from typing import List

class UserController:
    def __init__(self, service):
        self.service = service

    def get_users(self, db: Session) -> List[UserResponse]:
        users = db.query(User).all()
        return [
            UserResponse(
                id=u.id,
                username=u.username,
                email=u.email,
                full_name=u.full_name,
                is_active=bool(u.is_active),
                is_approved=bool(u.is_approved),
                is_admin=bool(u.is_admin),
                created_at=u.created_at.isoformat()
            ) for u in users
        ]

    def get_user(self, username: str) -> User:
        return self.service.get_user_by_username(username)
