import pandas as pd
from sqlalchemy.orm import Session
from app.model.db_models import ForecastData, DimensionManager
from app.schemas.forecast import ForecastConfig
from app.controller.external_factor import externalFactor

class data_Forecast:
    @staticmethod
    def load_data_from_db(db: Session, config: ForecastConfig) -> pd.DataFrame:
        """Load data from MySQL database based on forecast configuration"""
        query = db.query(ForecastData)

        # Filter by forecastBy and selected items
        if config.forecastBy == 'product':
            if config.multiSelect and config.selectedProducts:
                query = query.filter(ForecastData.product.in_(config.selectedProducts))
            elif config.selectedProduct:
                query = query.filter(ForecastData.product == config.selectedProduct)
            elif config.selectedItem:
                query = query.filter(ForecastData.product == config.selectedItem)
        elif config.forecastBy == 'customer':
            if config.multiSelect and config.selectedCustomers:
                query = query.filter(ForecastData.customer.in_(config.selectedCustomers))
            elif config.selectedCustomer:
                query = query.filter(ForecastData.customer == config.selectedCustomer)
            elif config.selectedItem:
                query = query.filter(ForecastData.customer == config.selectedItem)
        elif config.forecastBy == 'location':
            if config.multiSelect and config.selectedLocations:
                query = query.filter(ForecastData.location.in_(config.selectedLocations))
            elif config.selectedLocation:
                query = query.filter(ForecastData.location == config.selectedLocation)
            elif config.selectedItem:
                query = query.filter(ForecastData.location == config.selectedItem)

        results = query.all()

        if not results:
            raise ValueError("No data found for the selected configuration")

        # Convert to DataFrame
        data = []
        for record in results:
            data.append({
                'date': record.date,
                'quantity': float(record.quantity),
                'product': record.product,
                'customer': record.customer,
                'location': record.location
            })

        df = pd.DataFrame(data)

        # Load and merge external factors if specified
        if config.externalFactors and len(config.externalFactors) > 0:
            df = externalFactor.merge_external_factors(db, df, config.externalFactors)

        return df
