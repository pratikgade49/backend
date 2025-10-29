"""Application entrypoint and ASGI factory."""

from typing import Union

from fastapi import FastAPI

from app.api.errors import register_exception_handlers
from app.api.routes import register_routes
from app.core.config import Settings, get_settings
from app.core.database import init_database, setup_tables
from app.core.lifespan import application_lifespan
from app.model.db_models import SavedModel, ModelAccuracyHistory
from app.model.db import engine
from sqlalchemy import inspect

from app.middleware.logging import register_middleware
from app.middleware.cors import register_cors_middleware

def create_app(settings: Union[Settings, None] = None) -> FastAPI:
    """Create and configure a FastAPI application instance."""

    app_settings = settings or get_settings()
    app = FastAPI(
        title=app_settings.app_name,
        version=app_settings.version,
        debug=app_settings.debug,
        openapi_url=app_settings.openapi_url,
        lifespan=application_lifespan,
    )

    register_cors_middleware(app, app_settings)
    register_middleware(app, app_settings)
    register_exception_handlers(app)
    register_routes(app)

    return app





if __name__ == "__main__":
    import uvicorn  # type: ignore
    print("🚀 Advanced Multi-variant Forecasting API with MySQL")
    print("📊 23 Algorithms + Best Fit Available")
    print("🗄️  PostgreSQL Database Integration")
    print("🌐 Server starting on http://localhost:8000")
    print("📈 Frontend should be available on http://localhost:5173")
    print("⏹️  Press Ctrl+C to stop the server\n")


    # Initialize database and create tables
    print("🚀 Starting Multi-variant Forecasting API...")
    if init_database():
        print("✅ Database initialization successful!")

        # List all tables your app needs
        required_tables = [
            'users',
            'forecast_data',
            'external_factor_data',
            'forecast_configurations',
            'product_dimension',
            'customer_dimension',
            'location_dimension',
            'product_customer_combination',
            'product_location_combination',
            'customer_location_combination',
            'product_customer_location_combination',
            'product_group',
            'product_hierarchy',
            'customer_group',
            'customer_region',
            'ship_to_party',
            'sold_to_party',
        ]

        inspector = inspect(engine)
        tables_exist = all(inspector.has_table(table) for table in required_tables)

        if tables_exist:
            print("🗄️  All required tables are already created")
        else:
            print("🗄️  Setting up database tables...")
            setup_tables()
            print("✅ Database tables setup complete!")
        app = create_app()
        uvicorn.run(app, host="0.0.0.0", port=8000)

    
       

   


