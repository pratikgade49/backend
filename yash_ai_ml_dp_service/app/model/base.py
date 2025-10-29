"""Base SQLAlchemy model."""

from sqlalchemy.orm import declarative_base
from sqlalchemy import create_engine
import os

Base = declarative_base()

# Database configuration
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_USER = os.getenv("DB_USER", "postgres")
DB_PASSWORD = os.getenv("DB_PASSWORD", "root")
DB_NAME = os.getenv("DB_NAME", "forecasting_db")

DATABASE_URL = f"postgresql+psycopg2://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

# Create engine
try:
    engine = create_engine(DATABASE_URL, echo=False)
except Exception as e:
    print(f"❌ Error connecting to database: {e}")
    print("Please ensure:")
    print("1. PostgreSQL server is running")
    print("2. Database exists")
    print("3. Connection credentials are correct")
    raise
