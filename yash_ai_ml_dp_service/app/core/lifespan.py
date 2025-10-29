from contextlib import asynccontextmanager
from fastapi import FastAPI

from app.core.database import setup_tables
from app.model.db import init_database

@asynccontextmanager
async def application_lifespan(app: FastAPI):
    # Startup
    print("🚀 Starting Multi-variant Forecasting API...")
    init_database()
    setup_tables()
    yield
    # Shutdown
    pass
