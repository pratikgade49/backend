import pandas as pd
import numpy as np
from datetime import timedelta
from typing import List, Optional, Dict
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
import logging
from app.model.model_persistence import ModelPersistenceManager
from app.core.database import SessionLocal
from sklearn.linear_model import LinearRegression
from sqlalchemy.orm import Session
from app.schemas.forecast import ForecastConfig, AlgorithmResult, DataPoint, ForecastResult, MultiForecastResult
from sklearn.metrics import mean_absolute_error, mean_squared_error
from scipy import stats
from app.model.db_models import ForecastData, DimensionManager
from app.controller.algorithms import Algorithms
from app.controller.CalculateTrend import method_ForecastingEngine
from app.controller.database import data_Forecast



# Enable model caching
ENABLE_MODEL_CACHE = True

class ForecastingEngine:
   
    
    ALGORITHMS = {
        "linear_regression": "Linear Regression",
        "polynomial_regression": "Polynomial Regression",
        "exponential_smoothing": "Exponential Smoothing",
        "holt_winters": "Holt-Winters",
        "arima": "ARIMA (Simple)",
        "random_forest": "Random Forest",
        "seasonal_decomposition": "Seasonal Decomposition",
        "moving_average": "Moving Average",
        "sarima": "SARIMA (Seasonal ARIMA)",
        "prophet_like": "Prophet-like Forecasting",
        "lstm_like": "Simple LSTM-like",
        "xgboost": "XGBoost Regression",
        "svr": "Support Vector Regression",
        "knn": "K-Nearest Neighbors",
        "gaussian_process": "Gaussian Process",
        "neural_network": "Neural Network (MLP)",
        "theta_method": "Theta Method",
        "croston": "Croston's Method",
        "ses": "Simple Exponential Smoothing",
        "damped_trend": "Damped Trend Method",
        "naive_seasonal": "Naive Seasonal",
        "drift_method": "Drift Method",
        "best_fit": "Best Fit (Auto-Select)",
        "best_statistical": "Best Statistical Method",
        "best_ml": "Best Machine Learning Method",
        "best_specialized": "Best Specialized Method"
    }
    @staticmethod
    def generate_forecast_dates(last_date: pd.Timestamp, periods: int, interval: str) -> List[pd.Timestamp]:
        """Generate future dates for forecast"""
        dates = []
        current_date = last_date

        for i in range(periods):
            if interval == 'week':
                current_date = current_date + timedelta(weeks=1)
            elif interval == 'month':
                current_date = current_date + pd.DateOffset(months=1)
            elif interval == 'year':
                current_date = current_date + pd.DateOffset(years=1)
            else:
                current_date = current_date + pd.DateOffset(months=1)

            dates.append(current_date)

        return dates
    # Fixed run_algorithm method - Key changes:
    # 1. Extract train values as array BEFORE using in loops
    # 2. Remove invalid exc_info parameter from print()

    @staticmethod
    def run_algorithm(algorithm: str, data: pd.DataFrame, config: ForecastConfig, save_model: bool = True) -> AlgorithmResult:
        """Run a specific forecasting algorithm with proper train/test validation"""
        db = SessionLocal()
        try:
            print(f"\nData fed to algorithm '{algorithm}':")
            print(data.head(5))

            training_data = data['quantity'].values
            
            # Check cache (optional)
            model_hash = None
            if training_data is not None and len(training_data) > 0:
                try:
                    model_hash = ModelPersistenceManager.find_cached_model(db, algorithm, config.dict(), training_data)
                except Exception as e:
                    print(f"Cache lookup failed: {e}")

            # ===== STEP 1: Time-based split for validation =====
            train, test = method_ForecastingEngine.time_based_split(data, test_ratio=0.2)

            # Validate we have data to work with
            if train is None or len(train) < 2:
                raise ValueError(f"Insufficient training data for {algorithm}")

            test_length = len(test) if test is not None and len(test) > 0 else 0
            
            forecast = None
            metrics = None
            final_forecast = None

            # ===== STEP 2: Train and validate =====
            try:
                if test_length > 0:
                    print(f"Training on {len(train)} records, validating on {test_length} records")
                    
                    # Train on training data and forecast for test period
                    if algorithm == "linear_regression":
                        validation_forecast, _ = Algorithms.linear_regression_forecast(train, test_length)
                    elif algorithm == "polynomial_regression":
                        validation_forecast, _ = Algorithms.polynomial_regression_forecast(train, test_length)
                    elif algorithm == "exponential_smoothing":
                        validation_forecast, _ = Algorithms.exponential_smoothing_forecast(train, test_length)
                    elif algorithm == "holt_winters":
                        validation_forecast, _ = Algorithms.holt_winters_forecast(train, test_length)
                    elif algorithm == "arima":
                        validation_forecast, _ = Algorithms.arima_forecast(train, test_length)
                    elif algorithm == "random_forest":
                        validation_forecast, _ = Algorithms.random_forest_forecast(train, test_length)
                    elif algorithm == "seasonal_decomposition":
                        validation_forecast, _ = Algorithms.seasonal_decomposition_forecast(train, test_length)
                    elif algorithm == "moving_average":
                        validation_forecast, _ = Algorithms.moving_average_forecast(train, test_length)
                    elif algorithm == "sarima":
                        validation_forecast, _ = Algorithms.sarima_forecast(train, test_length)
                    elif algorithm == "prophet_like":
                        validation_forecast, _ = Algorithms.prophet_like_forecast(train, test_length)
                    elif algorithm == "lstm_like":
                        validation_forecast, _ = Algorithms.lstm_simple_forecast(train, test_length)
                    elif algorithm == "xgboost":
                        validation_forecast, _ = Algorithms.xgboost_forecast(train, test_length)
                    elif algorithm == "svr":
                        validation_forecast, _ = Algorithms.svr_forecast(train, test_length)
                    elif algorithm == "gaussian_process":
                        validation_forecast, _ = Algorithms.gaussian_process_forecast(train, test_length)
                    elif algorithm == "neural_network":
                        validation_forecast, _ = Algorithms.neural_network_forecast(train, test_length)
                    elif algorithm == "theta_method":
                        validation_forecast, _ = Algorithms.theta_method_forecast(train, test_length)
                    elif algorithm == "croston":
                        validation_forecast, _ = Algorithms.croston_forecast(train, test_length)
                    elif algorithm == "ses":
                        validation_forecast, _ = Algorithms.ses_forecast(train, test_length)
                    elif algorithm == "damped_trend":
                        validation_forecast, _ = Algorithms.damped_trend_forecast(train, test_length)
                    elif algorithm == "naive_seasonal":
                        validation_forecast, _ = Algorithms.naive_seasonal_forecast(train, test_length)
                    elif algorithm == "drift_method":
                        validation_forecast, _ = Algorithms.drift_method_forecast(train, test_length)
                    elif algorithm == "knn":
                        validation_forecast, _ = Algorithms.knn_forecast(train, test_length)
                    else:
                        raise ValueError(f"Unknown algorithm: {algorithm}")

                    # ===== CRITICAL FIX: Compare forecast against ACTUAL test values =====
                    test_actual = test['quantity'].values
                    
                    # Ensure forecast and test have same length
                    min_length = min(len(validation_forecast), len(test_actual))
                    validation_forecast = validation_forecast[:min_length]
                    test_actual = test_actual[:min_length]
                    
                    # Calculate TRUE validation metrics
                    metrics = method_ForecastingEngine.calculate_metrics(test_actual, validation_forecast)
                    
                    print(f"Validation: Predicted {validation_forecast[:3]} vs Actual {test_actual[:3]}")
                    print(f"Validation Metrics: Accuracy={metrics['accuracy']:.2f}%, MAE={metrics['mae']:.2f}, RMSE={metrics['rmse']:.2f}")
                    
                else:
                    print(f"Warning: No test data available, using training metrics (less reliable)")
                    # Fallback: train on all available data
                    if algorithm == "linear_regression":
                        forecast, metrics = Algorithms.linear_regression_forecast(train, config.forecastPeriod)
                    elif algorithm == "polynomial_regression":
                        forecast, metrics = Algorithms.polynomial_regression_forecast(train, config.forecastPeriod)
                    elif algorithm == "exponential_smoothing":
                        forecast, metrics = Algorithms.exponential_smoothing_forecast(train, config.forecastPeriod)
                    elif algorithm == "holt_winters":
                        forecast, metrics = Algorithms.holt_winters_forecast(train, config.forecastPeriod)
                    elif algorithm == "arima":
                        forecast, metrics = Algorithms.arima_forecast(train, config.forecastPeriod)
                    elif algorithm == "random_forest":
                        forecast, metrics = Algorithms.random_forest_forecast(train, config.forecastPeriod)
                    elif algorithm == "seasonal_decomposition":
                        forecast, metrics = Algorithms.seasonal_decomposition_forecast(train, config.forecastPeriod)
                    elif algorithm == "moving_average":
                        forecast, metrics = Algorithms.moving_average_forecast(train, config.forecastPeriod)
                    elif algorithm == "sarima":
                        forecast, metrics = Algorithms.sarima_forecast(train, config.forecastPeriod)
                    elif algorithm == "prophet_like":
                        forecast, metrics = Algorithms.prophet_like_forecast(train, config.forecastPeriod)
                    elif algorithm == "lstm_like":
                        forecast, metrics = Algorithms.lstm_simple_forecast(train, config.forecastPeriod)
                    elif algorithm == "xgboost":
                        forecast, metrics = Algorithms.xgboost_forecast(train, config.forecastPeriod)
                    elif algorithm == "svr":
                        forecast, metrics = Algorithms.svr_forecast(train, config.forecastPeriod)
                    elif algorithm == "gaussian_process":
                        forecast, metrics = Algorithms.gaussian_process_forecast(train, config.forecastPeriod)
                    elif algorithm == "neural_network":
                        forecast, metrics = Algorithms.neural_network_forecast(train, config.forecastPeriod)
                    elif algorithm == "theta_method":
                        forecast, metrics = Algorithms.theta_method_forecast(train, config.forecastPeriod)
                    elif algorithm == "croston":
                        forecast, metrics = Algorithms.croston_forecast(train, config.forecastPeriod)
                    elif algorithm == "ses":
                        forecast, metrics = Algorithms.ses_forecast(train, config.forecastPeriod)
                    elif algorithm == "damped_trend":
                        forecast, metrics = Algorithms.damped_trend_forecast(train, config.forecastPeriod)
                    elif algorithm == "naive_seasonal":
                        forecast, metrics = Algorithms.naive_seasonal_forecast(train, config.forecastPeriod)
                    elif algorithm == "drift_method":
                        forecast, metrics = Algorithms.drift_method_forecast(train, config.forecastPeriod)
                    elif algorithm == "knn":
                        forecast, metrics = Algorithms.knn_forecast(train, config.forecastPeriod)
                    else:
                        raise ValueError(f"Unknown algorithm: {algorithm}")
                    
                    # Penalize metrics since we don't have true validation
                    if isinstance(metrics, dict):
                        metrics['accuracy'] = metrics.get('accuracy', 0) * 0.7
                        print(f"Warning: Metrics penalized due to lack of test data")

                # Validate metrics results
                if metrics is None:
                    raise ValueError(f"{algorithm} returned None metrics")

                # ===== STEP 3: Train on FULL dataset for final forecast =====
                print(f"Training on full dataset ({len(data)} records) for production forecast")
                
                if algorithm == "linear_regression":
                    final_forecast, _ = Algorithms.linear_regression_forecast(data, config.forecastPeriod)
                elif algorithm == "polynomial_regression":
                    final_forecast, _ = Algorithms.polynomial_regression_forecast(data, config.forecastPeriod)
                elif algorithm == "exponential_smoothing":
                    final_forecast, _ = Algorithms.exponential_smoothing_forecast(data, config.forecastPeriod)
                elif algorithm == "holt_winters":
                    final_forecast, _ = Algorithms.holt_winters_forecast(data, config.forecastPeriod)
                elif algorithm == "arima":
                    final_forecast, _ = Algorithms.arima_forecast(data, config.forecastPeriod)
                elif algorithm == "random_forest":
                    final_forecast, _ = Algorithms.random_forest_forecast(data, config.forecastPeriod)
                elif algorithm == "seasonal_decomposition":
                    final_forecast, _ = Algorithms.seasonal_decomposition_forecast(data, config.forecastPeriod)
                elif algorithm == "moving_average":
                    final_forecast, _ = Algorithms.moving_average_forecast(data, config.forecastPeriod)
                elif algorithm == "sarima":
                    final_forecast, _ = Algorithms.sarima_forecast(data, config.forecastPeriod)
                elif algorithm == "prophet_like":
                    final_forecast, _ = Algorithms.prophet_like_forecast(data, config.forecastPeriod)
                elif algorithm == "lstm_like":
                    final_forecast, _ = Algorithms.lstm_simple_forecast(data, config.forecastPeriod)
                elif algorithm == "xgboost":
                    final_forecast, _ = Algorithms.xgboost_forecast(data, config.forecastPeriod)
                elif algorithm == "svr":
                    final_forecast, _ = Algorithms.svr_forecast(data, config.forecastPeriod)
                elif algorithm == "gaussian_process":
                    final_forecast, _ = Algorithms.gaussian_process_forecast(data, config.forecastPeriod)
                elif algorithm == "neural_network":
                    final_forecast, _ = Algorithms.neural_network_forecast(data, config.forecastPeriod)
                elif algorithm == "theta_method":
                    final_forecast, _ = Algorithms.theta_method_forecast(data, config.forecastPeriod)
                elif algorithm == "croston":
                    final_forecast, _ = Algorithms.croston_forecast(data, config.forecastPeriod)
                elif algorithm == "ses":
                    final_forecast, _ = Algorithms.ses_forecast(data, config.forecastPeriod)
                elif algorithm == "damped_trend":
                    final_forecast, _ = Algorithms.damped_trend_forecast(data, config.forecastPeriod)
                elif algorithm == "naive_seasonal":
                    final_forecast, _ = Algorithms.naive_seasonal_forecast(data, config.forecastPeriod)
                elif algorithm == "drift_method":
                    final_forecast, _ = Algorithms.drift_method_forecast(data, config.forecastPeriod)
                elif algorithm == "knn":
                    final_forecast, _ = Algorithms.knn_forecast(data, config.forecastPeriod)
                else:
                    raise ValueError(f"Unknown algorithm: {algorithm}")

                # Validate final forecast
                if final_forecast is None or len(final_forecast) == 0:
                    raise ValueError(f"{algorithm} returned empty final forecast")

            except Exception as e:
                print(f"Error running algorithm {algorithm}: {str(e)}")
                raise

            # Extract metrics
            accuracy = metrics.get('accuracy', 0.0) if isinstance(metrics, dict) else 0.0
            mae = metrics.get('mae', 999.0) if isinstance(metrics, dict) else 999.0
            rmse = metrics.get('rmse', 999.0) if isinstance(metrics, dict) else 999.0

            # Validate metrics
            if accuracy is None or accuracy < 0:
                accuracy = 0.0
            if mae is None or mae < 0:
                mae = 999.0
            if rmse is None or rmse < 0:
                rmse = 999.0

            # Determine trend from final forecast
            if len(final_forecast) > 1:
                trend_change = final_forecast[-1] - final_forecast[0]
                if trend_change > (final_forecast[0] * 0.05):
                    trend = 'upward'
                elif trend_change < -(final_forecast[0] * 0.05):
                    trend = 'downward'
                else:
                    trend = 'stable'
            else:
                trend = 'stable'

            # Build historic data from the FULL dataset limited by historicPeriod
            historic_subset = data.tail(config.historicPeriod)
            historic_data = [
                DataPoint(
                    date=str(row['date']) if 'date' in data.columns else f"Period {idx}",
                    quantity=float(row['quantity']),
                    period=str(row['period']) if 'period' in data.columns else f"P{idx}"
                )
                for idx, row in historic_subset.iterrows()
            ]

            # Build forecast data using future dates
            last_date = pd.to_datetime(data['date'].max()) if 'date' in data.columns else pd.Timestamp.now()
            forecast_dates = ForecastingEngine.generate_forecast_dates(last_date, len(final_forecast), config.interval)

            forecast_data = [
                DataPoint(
                    date=str(forecast_dates[i]),
                    quantity=float(final_forecast[i]),
                    period=method_ForecastingEngine.format_period(forecast_dates[i], config.interval)
                )
                for i in range(len(final_forecast))
            ]

            # Save model if requested
            if save_model:
                try:
                    ModelPersistenceManager.save_model(
                        db, None, algorithm, config.dict(),
                        training_data,
                        {'accuracy': accuracy, 'mae': mae, 'rmse': rmse},
                        {}
                    )
                except Exception as e:
                    print(f"Warning: Failed to save model for {algorithm}: {e}")

            # Create result
            result = AlgorithmResult(
                algorithm=ForecastingEngine.ALGORITHMS.get(algorithm, algorithm),
                accuracy=accuracy,
                mae=mae,
                rmse=rmse,
                historicData=historic_data,
                forecastData=forecast_data,
                trend=trend
            )

            print(f"✅ Algorithm {algorithm} completed successfully")
            print(f"   Validation Accuracy: {accuracy:.2f}%, MAE: {mae:.2f}, RMSE: {rmse:.2f}")
            
            return result
                
        except Exception as e:
            print(f"❌ Error in {algorithm}: {str(e)}")
            import traceback
            traceback.print_exc()
            
            return AlgorithmResult(
                algorithm=ForecastingEngine.ALGORITHMS.get(algorithm, algorithm),
                accuracy=0.0,
                mae=999.0,
                rmse=999.0,
                historicData=[],
                forecastData=[],
                trend='stable'
            )
        finally:
            db.close()


    @staticmethod
    def generate_simple_multi_forecast(db: Session, config: ForecastConfig, process_log: List[str] = None) -> MultiForecastResult:
        """Generate forecasts for multiple items in simple mode"""
        if process_log is not None:
            process_log.append("Generating simple multi-forecast...")
            process_log.append(f"Selected items: {config.selectedItems}")

        if not config.selectedItems or len(config.selectedItems) == 0:
            raise ValueError(f"Please select at least one {config.forecastBy} for multi-selection forecasting")

        results = []
        successful_combinations = 0
        failed_combinations = []

        for item in config.selectedItems:
            try:
                if process_log is not None:
                    process_log.append(f"Processing item: {item}")

                # Create a single-item config
                single_config = ForecastConfig(
                    forecastBy=config.forecastBy,
                    selectedItem=item,
                    algorithm=config.algorithm,
                    interval=config.interval,
                    historicPeriod=config.historicPeriod,
                    forecastPeriod=config.forecastPeriod,
                    externalFactors=config.externalFactors
                )

                # Load and aggregate data for this item
                if process_log is not None:
                    process_log.append("Loading data from database...")

                df = data_Forecast.load_data_from_db(db, single_config)

                if process_log is not None:
                    process_log.append(f"Data loaded: {len(df)} records")
                    process_log.append("Aggregating data by period...")

                aggregated_df = method_ForecastingEngine.aggregate_by_period(df, config.interval, single_config)

                if process_log is not None:
                    process_log.append(f"Data aggregated: {len(aggregated_df)} records")

                if len(aggregated_df) < 2:
                    if process_log is not None:
                        process_log.append("Insufficient data for forecasting")

                    failed_combinations.append({
                        'combination': item,
                        'error': 'Insufficient data'
                    })
                    continue

                if config.algorithm in ["best_fit", "best_statistical", "best_ml", "best_specialized"]:
                    if process_log is not None:
                        process_log.append(f"Running {config.algorithm} algorithm selection...")

                    # Define algorithm categories
                    statistical_algorithms = [
                        "linear_regression", "polynomial_regression", "exponential_smoothing", 
                        "holt_winters", "arima", "sarima", "ses", "damped_trend", 
                        "theta_method", "drift_method", "naive_seasonal", "prophet_like"
                    ]

                    ml_algorithms = [
                        "random_forest", "xgboost", "svr", "knn", "gaussian_process", 
                        "neural_network", "lstm_like"
                    ]

                    specialized_algorithms = [
                        "seasonal_decomposition", "moving_average", "croston"
                    ]

                    # Select algorithms based on category
                    if config.algorithm == "best_statistical":
                        algorithms = statistical_algorithms
                    elif config.algorithm == "best_ml":
                        algorithms = ml_algorithms
                    elif config.algorithm == "best_specialized":
                        algorithms = specialized_algorithms
                    else:  # best_fit
                        algorithms = [alg for alg in ForecastingEngine.ALGORITHMS.keys() 
                                    if alg not in ["best_fit", "best_statistical", "best_ml", "best_specialized"]]

                    algorithm_results = []  # Initialize before parallel execution

                    # Use parallel execution for algorithm evaluation
                    max_workers = min(len(algorithms), os.cpu_count() or 4)
                    if process_log is not None:
                        process_log.append(f"Running parallel evaluation with {max_workers} workers...")

                    with ThreadPoolExecutor(max_workers=max_workers) as executor:
                        future_to_algorithm = {
                            executor.submit(ForecastingEngine.run_algorithm, algorithm, aggregated_df, single_config, save_model=False): algorithm
                            for algorithm in algorithms
                        }

                        for future in as_completed(future_to_algorithm):
                            algorithm_name = future_to_algorithm[future]
                            try:
                                result = future.result()
                                if result:  # Check if result is not None
                                    algorithm_results.append(result)
                                    if process_log is not None:
                                        process_log.append(f"✅ Algorithm {algorithm_name} completed for {item}")
                            except Exception as exc:
                                if process_log is not None:
                                    process_log.append(f"❌ Algorithm {algorithm_name} failed for {item}: {str(exc)}")
                                continue

                    if not algorithm_results:
                        if process_log is not None:
                            process_log.append(f"No algorithms produced valid results for {item}")

                        failed_combinations.append({
                            'combination': item,
                            'error': 'No algorithms produced valid results'
                        })
                        continue

                    best_result = max(algorithm_results, key=lambda x: x.accuracy)
                    combination_dict = {config.forecastBy: item}
                    
                    forecast_result = ForecastResult(
                        combination=combination_dict,
                        selectedAlgorithm=f"{best_result.algorithm} (Best {config.algorithm.split('_')[1].capitalize()})",
                        accuracy=best_result.accuracy,
                        mae=best_result.mae,
                        rmse=best_result.rmse,
                        historicData=best_result.historicData,
                        forecastData=best_result.forecastData,
                        trend=best_result.trend,
                        allAlgorithms=algorithm_results,
                        processLog=process_log.copy() if process_log is not None else None
                    )
                else:
                    if process_log is not None:
                        process_log.append(f"Running algorithm: {config.algorithm}")

                    result = ForecastingEngine.run_algorithm(config.algorithm, aggregated_df, single_config)
                    combination_dict = {config.forecastBy: item}
                    
                    forecast_result = ForecastResult(
                        combination=combination_dict,
                        selectedAlgorithm=result.algorithm,
                        accuracy=result.accuracy,
                        mae=result.mae,
                        rmse=result.rmse,
                        historicData=result.historicData,
                        forecastData=result.forecastData,
                        trend=result.trend,
                        processLog=process_log.copy() if process_log is not None else None
                    )

                results.append(forecast_result)
                successful_combinations += 1

                if process_log is not None:
                    process_log.append(f"Item {item} processed successfully")

            except Exception as e:
                if process_log is not None:
                    process_log.append(f"Error processing item {item}: {str(e)}")

                failed_combinations.append({
                    'combination': item,
                    'error': str(e)
                })

        if not results:
            raise ValueError("No valid forecasts could be generated for any item")

        # Calculate summary statistics
        avg_accuracy = np.mean([r.accuracy for r in results])
        best_combination = max(results, key=lambda x: x.accuracy)
        worst_combination = min(results, key=lambda x: x.accuracy)

        summary = {
            'averageAccuracy': round(avg_accuracy, 2),
            'bestCombination': {
                'combination': best_combination.combination,
                'accuracy': best_combination.accuracy
            },
            'worstCombination': {
                'combination': worst_combination.combination,
                'accuracy': worst_combination.accuracy
            },
            'successfulCombinations': successful_combinations,
            'failedCombinations': len(failed_combinations),
            'failedDetails': failed_combinations
        }

        if process_log is not None:
            process_log.append(f"Multi-forecast completed. Successful: {successful_combinations}, Failed: {len(failed_combinations)}")

        return MultiForecastResult(
            results=results,
            totalCombinations=len(config.selectedItems),
            summary=summary,
            processLog=process_log
        )
    
    @staticmethod
    def generate_forecast(db: Session, config: ForecastConfig, process_log: List[str] = None) -> ForecastResult:
        """Generate forecast using data from database"""
        if process_log is not None:
            process_log.append("Loading data from database...")

        df = data_Forecast.load_data_from_db(db, config)

        if process_log is not None:
            process_log.append(f"Data loaded: {len(df)} records")
            process_log.append("Aggregating data by period...")

        aggregated_df = method_ForecastingEngine.aggregate_by_period(df, config.interval, config)

        if process_log is not None:
            process_log.append(f"Data aggregated: {len(aggregated_df)} records")

        if len(aggregated_df) < 2:
            raise ValueError("Insufficient data for forecasting")

        if config.algorithm in ["best_fit", "best_statistical", "best_ml", "best_specialized"]:
            if process_log is not None:
                if config.algorithm == "best_fit":
                    process_log.append("Running best fit algorithm selection...")
                elif config.algorithm == "best_statistical":
                    process_log.append("Running best statistical method selection...")
                elif config.algorithm == "best_ml":
                    process_log.append("Running best machine learning method selection...")
                elif config.algorithm == "best_specialized":
                    process_log.append("Running best specialized method selection...")

            # Define algorithm categories (only use implemented ones)
            statistical_algorithms = [
                "linear_regression", "polynomial_regression", "exponential_smoothing", 
                "holt_winters", "arima", "sarima", "ses", "damped_trend", 
                "theta_method", "drift_method", "naive_seasonal", "prophet_like"
            ]

            ml_algorithms = [
                "random_forest", "xgboost", "svr", "knn", "gaussian_process", 
                "neural_network", "lstm_like"
            ]

            specialized_algorithms = [
                "seasonal_decomposition", "moving_average", "croston"
            ]

            # Select algorithms based on category
            if config.algorithm == "best_statistical":
                algorithms = statistical_algorithms
            elif config.algorithm == "best_ml":
                algorithms = ml_algorithms
            elif config.algorithm == "best_specialized":
                algorithms = specialized_algorithms
            else:  # best_fit - use all implemented algorithms
                algorithms = [alg for alg in ForecastingEngine.ALGORITHMS.keys() 
                            if alg not in ["best_fit", "best_statistical", "best_ml", "best_specialized"]]

            if process_log is not None:
                process_log.append(f"Running {len(algorithms)} implemented algorithms: {', '.join(algorithms)}")

            algorithm_results = []
            best_model = None
            best_algorithm = None
            best_metrics = None

            # Use ThreadPoolExecutor for parallel execution
            max_workers = min(len(algorithms), os.cpu_count() or 4)
            if process_log is not None:
                process_log.append(f"Starting parallel execution with {max_workers} workers for {len(algorithms)} algorithms...")

            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                # Submit all algorithm tasks
                future_to_algorithm = {
                    executor.submit(ForecastingEngine.run_algorithm, algorithm, aggregated_df, config, save_model=False): algorithm
                    for algorithm in algorithms
                }

                # Collect results as they complete
                for future in as_completed(future_to_algorithm):
                    algorithm_name = future_to_algorithm[future]
                    try:
                        result = future.result()
                        
                        # Check if result is None or invalid
                        if result is None:
                            if process_log is not None:
                                process_log.append(f"❌ Algorithm {algorithm_name} returned None")
                            failed_result = AlgorithmResult(
                                algorithm=ForecastingEngine.ALGORITHMS.get(algorithm_name, algorithm_name),
                                accuracy=0.0,
                                mae=999.0,
                                rmse=999.0,
                                historicData=[],
                                forecastData=[],
                                trend='stable'
                            )
                            algorithm_results.append(failed_result)
                            continue
                        
                        # Validate result has required fields
                        if not hasattr(result, 'accuracy') or result.accuracy is None:
                            if process_log is not None:
                                process_log.append(f"❌ Algorithm {algorithm_name} returned invalid result (no accuracy)")
                            failed_result = AlgorithmResult(
                                algorithm=ForecastingEngine.ALGORITHMS.get(algorithm_name, algorithm_name),
                                accuracy=0.0,
                                mae=999.0,
                                rmse=999.0,
                                historicData=[],
                                forecastData=[],
                                trend='stable'
                            )
                            algorithm_results.append(failed_result)
                            continue
                        
                        algorithm_results.append(result)
                        if process_log is not None:
                            process_log.append(f"✅ Algorithm {algorithm_name} completed with accuracy: {result.accuracy:.2f}%")

                        # Track best performing algorithm (only if accuracy > 0)
                        if result.accuracy > 0:
                            if best_metrics is None or result.accuracy > best_metrics['accuracy']:
                                best_metrics = {
                                    'accuracy': result.accuracy,
                                    'mae': result.mae,
                                    'rmse': result.rmse
                                }
                                best_model = result
                                best_algorithm = algorithm_name

                    except Exception as exc:
                        if process_log is not None:
                            process_log.append(f"❌ Algorithm {algorithm_name} failed: {str(exc)}")
                        
                        # Create a dummy result for failed algorithms
                        failed_result = AlgorithmResult(
                            algorithm=ForecastingEngine.ALGORITHMS.get(algorithm_name, algorithm_name),
                            accuracy=0.0,
                            mae=999.0,
                            rmse=999.0,
                            historicData=[],
                            forecastData=[],
                            trend='stable'
                        )
                        algorithm_results.append(failed_result)

            # Filter out failed results (accuracy = 0) for further processing
            successful_results = [res for res in algorithm_results if res is not None and res.accuracy > 0]
            
            if not successful_results:
                if process_log is not None:
                    process_log.append("❌ No algorithms produced valid results")
                raise ValueError("All algorithms failed to produce valid results")

            if process_log is not None:
                process_log.append(f"Parallel execution completed. {len(successful_results)} algorithms succeeded, {len(algorithm_results) - len(successful_results)} failed.")

            # Ensemble: average forecast of top 3 algorithms by accuracy
            top3 = sorted(successful_results, key=lambda x: -x.accuracy)[:3]
            
            ensemble_result = None
            if len(top3) >= 2:
                if process_log is not None:
                    process_log.append(f"Creating ensemble from top {len(top3)} algorithms...")

                n_forecast = len(top3[0].forecastData) if top3[0].forecastData else 0
                avg_forecast = []
                for i in range(n_forecast):
                    quantities = [algo.forecastData[i].quantity for algo in top3 if algo.forecastData and i < len(algo.forecastData)]
                    if quantities:
                        avg_qty = np.mean(quantities)
                    else:
                        avg_qty = 0
                    avg_forecast.append(DataPoint(
                        date=top3[0].forecastData[i].date if top3[0].forecastData and i < len(top3[0].forecastData) else "",
                        quantity=avg_qty,
                        period=top3[0].forecastData[i].period if top3[0].forecastData and i < len(top3[0].forecastData) else ""
                    ))

                ensemble_result = AlgorithmResult(
                    algorithm="Ensemble (Top 3 Avg)",
                    accuracy=np.mean([algo.accuracy for algo in top3]),
                    mae=np.mean([algo.mae for algo in top3]),
                    rmse=np.mean([algo.rmse for algo in top3]),
                    historicData=top3[0].historicData,
                    forecastData=avg_forecast,
                    trend=top3[0].trend
                )
                algorithm_results.append(ensemble_result)

            # Use best model from successful results
            if best_model is None and successful_results:
                best_model = successful_results[0]
            
            if best_model is None:
                raise ValueError("No valid forecast model available")

            # Save the best_fit model configuration
            try:
                if process_log is not None:
                    process_log.append(f"Saving best fit model (algorithm: {best_algorithm})...")

                config_hash = ModelPersistenceManager.generate_config_hash(config.dict())
                
                if ensemble_result:
                    # Save using the best algorithm name, not "best_fit"
                    ModelPersistenceManager.save_model(
                        db, 
                        None, 
                        best_algorithm,  # ← CHANGED: Use actual best algorithm name instead of "best_fit"
                        config.dict(),
                        aggregated_df['quantity'].values, 
                        {
                            'accuracy': best_model.accuracy,  # ← CHANGED: Use best_model metrics
                            'mae': best_model.mae, 
                            'rmse': best_model.rmse
                        },
                        {
                            'data_shape': aggregated_df.shape, 
                            'best_algorithm': best_algorithm,
                            'ensemble_accuracy': ensemble_result.accuracy,
                            'ensemble_mae': ensemble_result.mae,
                            'ensemble_rmse': ensemble_result.rmse,
                            'selection_method': config.algorithm  # Track if best_fit/best_ml/etc
                        }
                    )
                    
                    if process_log is not None:
                        process_log.append(f"✅ Best fit model saved as '{best_algorithm}' with accuracy: {best_model.accuracy:.2f}%")
                        
            except Exception as e:
                print(f"Failed to save best_fit model: {e}")
                if process_log is not None:
                    process_log.append(f"Warning: Failed to save best_fit model: {e}")

            config_hash = ModelPersistenceManager.generate_config_hash(config.dict())

            return ForecastResult(
                selectedAlgorithm=f"{best_model.algorithm} (Best Fit)",
                accuracy=best_model.accuracy,
                mae=best_model.mae,
                rmse=best_model.rmse,
                historicData=best_model.historicData,
                forecastData=best_model.forecastData,
                trend=best_model.trend,
                allAlgorithms=algorithm_results,
                configHash=config_hash,
                processLog=process_log
            )
        else:
            if process_log is not None:
                process_log.append(f"Running single algorithm: {config.algorithm}")

            result = ForecastingEngine.run_algorithm(config.algorithm, aggregated_df, config, save_model=True)
            
            if result is None:
                if process_log is not None:
                    process_log.append(f"❌ Algorithm {config.algorithm} returned None")
                raise ValueError(f"Algorithm {config.algorithm} failed to produce a result")
            
            config_hash = ModelPersistenceManager.generate_config_hash(config.dict())
            return ForecastResult(
                selectedAlgorithm=result.algorithm,
                combination=None,
                accuracy=result.accuracy,
                mae=result.mae,
                rmse=result.rmse,
                historicData=result.historicData,
                forecastData=result.forecastData,
                trend=result.trend,
                configHash=config_hash,
                processLog=process_log
            )
            

    @staticmethod
    def generate_forecast_three_dimensions(db: Session, config: ForecastConfig, products: list, customers: list, locations: list, process_log: List[str] = None) -> MultiForecastResult:
        """Generate forecasts for all three dimensions selected"""
        from itertools import product as itertools_product
        combinations = [(p, c, l) for p, c, l in itertools_product(products, customers, locations)]

        if process_log is not None:
            process_log.append(f"Generated {len(combinations)} combinations for three dimensions")

        results = []
        successful_combinations = 0
        failed_combinations = []

        for product, customer, location in combinations:
            try:
                if process_log is not None:
                    process_log.append(f"Processing combination: {product} + {customer} + {location}")

                # Load data for this specific combination
                df = method_ForecastingEngine.load_data_for_combination(db, product, customer, location)
                aggregated_df = method_ForecastingEngine.aggregate_by_period(df, config.interval, config)

                if len(aggregated_df) < 2:
                    if process_log is not None:
                        process_log.append("Insufficient data for forecasting")

                    failed_combinations.append({
                        'combination': f"{product} + {customer} + {location}",
                        'error': 'Insufficient data'
                    })
                    continue

                if config.algorithm in ["best_fit", "best_statistical", "best_ml", "best_specialized"]:
                    if process_log is not None:
                        process_log.append(f"Running {config.algorithm} algorithm selection...")
                    
                    # Define algorithm categories
                    statistical_algorithms = [
                        "linear_regression", "polynomial_regression", "exponential_smoothing", 
                        "holt_winters", "arima", "sarima", "ses", "damped_trend", 
                        "theta_method", "drift_method", "naive_seasonal", "prophet_like"
                    ]

                    ml_algorithms = [
                        "random_forest", "xgboost", "svr", "knn", "gaussian_process", 
                        "neural_network", "lstm_like"
                    ]

                    specialized_algorithms = [
                        "seasonal_decomposition", "moving_average", "croston"
                    ]

                    # Select algorithms based on category
                    if config.algorithm == "best_statistical":
                        algorithms = statistical_algorithms
                    elif config.algorithm == "best_ml":
                        algorithms = ml_algorithms
                    elif config.algorithm == "best_specialized":
                        algorithms = specialized_algorithms
                    else:  # best_fit
                        algorithms = [alg for alg in ForecastingEngine.ALGORITHMS.keys() 
                                    if alg not in ["best_fit", "best_statistical", "best_ml", "best_specialized"]]
                    algorithm_results = []

                    # Use parallel execution for three-dimension best fit
                    max_workers = min(len(algorithms), os.cpu_count() or 4)
                    if process_log is not None:
                        process_log.append(f"Running parallel best fit with {max_workers} workers...")

                    # Create a copy of config for each algorithm
                    single_config = ForecastConfig(
                        forecastBy=config.forecastBy,
                        selectedProducts=[product],
                        selectedCustomers=[customer],
                        selectedLocations=[location],
                        algorithm=config.algorithm,
                        interval=config.interval,
                        historicPeriod=config.historicPeriod,
                        forecastPeriod=config.forecastPeriod,
                        multiSelect=False,
                        externalFactors=config.externalFactors
                    )

                    with ThreadPoolExecutor(max_workers=max_workers) as executor:
                        future_to_algorithm = {
                            executor.submit(ForecastingEngine.run_algorithm, algorithm, aggregated_df, single_config, save_model=False): algorithm
                            for algorithm in algorithms
                        }

                        for future in as_completed(future_to_algorithm):
                            algorithm_name = future_to_algorithm[future]
                            try:
                                result = future.result()
                                algorithm_results.append(result)
                                if process_log is not None:
                                    process_log.append(f"✅ Algorithm {algorithm_name} completed for {product}+{customer}+{location}")
                            except Exception as exc:
                                if process_log is not None:
                                    process_log.append(f"❌ Algorithm {algorithm_name} failed for {product}+{customer}+{location}: {str(exc)}")
                                continue

                    if not algorithm_results:
                        if process_log is not None:
                            process_log.append("No algorithms produced valid results")

                        failed_combinations.append({
                            'combination': f"{product} + {customer} + {location}",
                            'error': 'No algorithms produced valid results'
                        })
                        continue
                    best_result = max(algorithm_results, key=lambda x: x.accuracy)
                    forecast_result = ForecastResult(
                    combination={"product": product, "customer": customer, "location": location},
                    selectedAlgorithm=f"{best_result.algorithm} (Best Fit)",
                    accuracy=best_result.accuracy,
                    mae=best_result.mae,
                    rmse=best_result.rmse,
                    historicData=best_result.historicData,
                    forecastData=best_result.forecastData,
                    trend=best_result.trend,
                    allAlgorithms=algorithm_results,
                    processLog=process_log if process_log is not None else []
                )
                else:
                    if process_log is not None:
                        process_log.append(f"Running algorithm: {config.algorithm}")

                    result = ForecastingEngine.run_algorithm(config.algorithm, aggregated_df, config)
                    forecast_result = ForecastResult(
                        combination={"product": product, "customer": customer, "location": location},
                        selectedAlgorithm=result.algorithm,
                        accuracy=result.accuracy,
                        mae=result.mae,
                        rmse=result.rmse,
                        historicData=result.historicData,
                        forecastData=result.forecastData,
                        trend=result.trend,
                        processLog=process_log if process_log is not None else []
                    )
                results.append(forecast_result)
                successful_combinations += 1

                if process_log is not None:
                    process_log.append(f"Combination {product} + {customer} + {location} processed successfully")

            except Exception as e:
                if process_log is not None:
                    process_log.append(f"Error processing combination {product} + {customer} + {location}: {str(e)}")

                failed_combinations.append({
                    'combination': f"{product} + {customer} + {location}",
                    'error': str(e)
                })

        if not results:
            raise ValueError("No valid forecasts could be generated for any combination")

        avg_accuracy = np.mean([r.accuracy for r in results])
        best_combination = max(results, key=lambda x: x.accuracy)
        worst_combination = min(results, key=lambda x: x.accuracy)

        summary = {
            'averageAccuracy': round(avg_accuracy, 2),
            'bestCombination': {
                'combination': best_combination.combination,
                'accuracy': best_combination.accuracy
            },
            'worstCombination': {
                'combination': worst_combination.combination,
                'accuracy': worst_combination.accuracy
            },
            'successfulCombinations': successful_combinations,
            'failedCombinations': len(failed_combinations),
            'failedDetails': failed_combinations
        }

        if process_log is not None:
            process_log.append(f"Three-dimension forecast completed. Successful: {successful_combinations}, Failed: {len(failed_combinations)}")

        return MultiForecastResult(
            results=results,
            totalCombinations=len(combinations),
            summary=summary,
            processLog=process_log if process_log is not None else []
        )


    @staticmethod
    def aggregate_two_dimensions(df: pd.DataFrame, interval: str, combination_type: str, dim1_value: str, dim2_value: str) -> pd.DataFrame:
        """
        Aggregate data specifically for two-dimensional combinations
        """
        df = df.copy()
        df['date'] = pd.to_datetime(df['date'])

        # Filter data for the specific combination
        if combination_type == 'product_customer':
            # Filter for specific product and customer, aggregate across all locations
            filtered_df = df[(df['product'] == dim1_value) & (df['customer'] == dim2_value)]
            group_cols = ['product', 'customer']
        elif combination_type == 'product_location':
            # Filter for specific product and location, aggregate across all customers
            filtered_df = df[(df['product'] == dim1_value) & (df['location'] == dim2_value)]
            group_cols = ['product', 'location']
        elif combination_type == 'customer_location':
            # Filter for specific customer and location, aggregate across all products
            filtered_df = df[(df['customer'] == dim1_value) & (df['location'] == dim2_value)]
            group_cols = ['customer', 'location']
        else:
            raise ValueError(f"Unknown combination type: {combination_type}")

        if len(filtered_df) == 0:
            raise ValueError(f"No data found for combination: {dim1_value} + {dim2_value}")

        print(f"Filtered data shape: {filtered_df.shape}")
        print(f"Sample filtered data:\n{filtered_df.head()}")

        # Create period groupings
        if interval == 'week':
            filtered_df['period_group'] = filtered_df['date'].dt.to_period('W-MON')
        elif interval == 'month':
            filtered_df['period_group'] = filtered_df['date'].dt.to_period('M')
        elif interval == 'year':
            filtered_df['period_group'] = filtered_df['date'].dt.to_period('Y')
        else:
            filtered_df['period_group'] = filtered_df['date'].dt.to_period('M')

        # Group by the two dimensions and period, then sum quantities
        group_cols_with_period = group_cols + ['period_group']
        aggregated = filtered_df.groupby(group_cols_with_period)['quantity'].sum().reset_index()

        # Convert period back to timestamp
        aggregated['date'] = aggregated['period_group'].dt.start_time

        # Add period labels
        aggregated['period'] = aggregated['date'].apply(
            lambda x: method_ForecastingEngine.format_period(pd.Timestamp(x), interval)
        )

        # Keep essential columns plus external factors for forecasting
        external_factor_cols = [col for col in aggregated.columns if col not in ['product', 'customer', 'location', 'date', 'period', 'quantity', 'period_group']]
        result_cols = group_cols + ['date', 'period', 'quantity'] + external_factor_cols
        aggregated = aggregated[result_cols]

        print(f"Aggregated data shape: {aggregated.shape}")
        print(f"Sample aggregated data:\n{aggregated.head()}")

        return aggregated.reset_index(drop=True)


    @staticmethod
    def generate_forecast_two_dimensions(db: Session, config: ForecastConfig, products: list, customers: list, locations: list, process_log: List[str] = None) -> MultiForecastResult:
        """Generate forecasts for two dimension combinations with dedicated aggregation"""
        if process_log is not None:
            process_log.append("Generating two-dimension forecast...")

        combinations = []

        # Determine which two dimensions are selected and create combinations accordingly
        if products and customers:
            # Product + Customer selected, aggregate across all locations
            for p in products:
                for c in customers:
                    combinations.append(('product_customer', p, c))
        elif products and locations:
            # Product + Location selected, aggregate across all customers
            for p in products:
                for l in locations:
                    combinations.append(('product_location', p, l))
        elif customers and locations:
            # Customer + Location selected, aggregate across all products
            for c in customers:
                for l in locations:
                    combinations.append(('customer_location', c, l))

        if process_log is not None:
            process_log.append(f"Generated {len(combinations)} two-dimension combinations")

        # Load all data once (without filtering by specific combinations)
        base_config = ForecastConfig(
            forecastBy=config.forecastBy,
            selectedProducts=products,
            selectedCustomers=customers,
            selectedLocations=locations,
            algorithm=config.algorithm,
            interval=config.interval,
            historicPeriod=config.historicPeriod,
            forecastPeriod=config.forecastPeriod,
            multiSelect=False,  # Load all data
            externalFactors=config.externalFactors
        )

        # Load the full dataset once
        if process_log is not None:
            process_log.append("Loading full dataset...")

        full_df = data_Forecast.load_data_from_db(db, base_config)

        if process_log is not None:
            process_log.append(f"Full dataset loaded: {full_df.shape}")

        results = []
        successful_combinations = 0
        failed_combinations = []

        for combination_type, dim1_value, dim2_value in combinations:
            try:
                if process_log is not None:
                    process_log.append(f"\nProcessing combination: {combination_type} - {dim1_value} + {dim2_value}")

                # Use dedicated two-dimensional aggregation
                aggregated_df = ForecastingEngine.aggregate_two_dimensions(
                    full_df, config.interval, combination_type, dim1_value, dim2_value
                )

                if len(aggregated_df) < 2:
                    if process_log is not None:
                        process_log.append("Insufficient data after aggregation")

                    failed_combinations.append({
                        'combination': f"{combination_type}: {dim1_value} + {dim2_value}",
                        'error': 'Insufficient data after aggregation'
                    })
                    continue

                # Create combination dictionary for result
                if combination_type == 'product_customer':
                    combination_dict = {"product": dim1_value, "customer": dim2_value}
                elif combination_type == 'product_location':
                    combination_dict = {"product": dim1_value, "location": dim2_value}
                elif combination_type == 'customer_location':
                    combination_dict = {"customer": dim1_value, "location": dim2_value}

                # Create a simplified config for the algorithm (it doesn't need the multi-select complexity)
                algo_config = ForecastConfig(
                    forecastBy=config.forecastBy,
                    selectedProducts=None,
                    selectedCustomers=None,
                    selectedLocations=None,
                    algorithm=config.algorithm,
                    interval=config.interval,
                    historicPeriod=config.historicPeriod,
                    forecastPeriod=config.forecastPeriod,
                    multiSelect=False,
                    externalFactors=config.externalFactors
                )

                # Run forecasting algorithm
                if config.algorithm in ["best_fit", "best_statistical", "best_ml", "best_specialized"]:
                    if process_log is not None:
                        if config.algorithm == "best_fit":
                            process_log.append("Running best fit algorithm selection...")
                        elif config.algorithm == "best_statistical":
                            process_log.append("Running best statistical method selection...")
                        elif config.algorithm == "best_ml":
                            process_log.append("Running best machine learning method selection...")
                        elif config.algorithm == "best_specialized":
                            process_log.append("Running best specialized method selection...")

                    # Define algorithm categories
                    statistical_algorithms = [
                        "linear_regression", "polynomial_regression", "exponential_smoothing", 
                        "holt_winters", "arima", "sarima", "ses", "damped_trend", 
                        "theta_method", "drift_method", "naive_seasonal", "prophet_like"
                    ]

                    ml_algorithms = [
                        "random_forest", "xgboost", "svr", "knn", "gaussian_process", 
                        "neural_network", "lstm_like"
                    ]

                    specialized_algorithms = [
                        "seasonal_decomposition", "moving_average", "croston"
                    ]

                    # Select algorithms based on category
                    if config.algorithm == "best_statistical":
                        algorithms = statistical_algorithms
                    elif config.algorithm == "best_ml":
                        algorithms = ml_algorithms
                    elif config.algorithm == "best_specialized":
                        algorithms = specialized_algorithms
                    else:  # best_fit
                        algorithms = [alg for alg in ForecastingEngine.ALGORITHMS.keys() 
                                    if alg not in ["best_fit", "best_statistical", "best_ml", "best_specialized"]]

                    algorithm_results = []
                    # Use parallel execution for two-dimension best fit
                    max_workers = min(len(algorithms), os.cpu_count() or 4)
                    if process_log is not None:
                        process_log.append(f"Running parallel best fit with {max_workers} workers...")

                    with ThreadPoolExecutor(max_workers=max_workers) as executor:
                        future_to_algorithm = {
                            executor.submit(ForecastingEngine.run_algorithm, algorithm, aggregated_df, algo_config, save_model=False): algorithm
                            for algorithm in algorithms
                        }

                        for future in as_completed(future_to_algorithm):
                            algorithm_name = future_to_algorithm[future]
                            try:
                                result = future.result()
                                algorithm_results.append(result)
                                if process_log is not None:
                                    process_log.append(f"✅ Algorithm {algorithm_name} completed for {combination_type}: {dim1_value}+{dim2_value}")
                            except Exception as exc:
                                if process_log is not None:
                                    process_log.append(f"❌ Algorithm {algorithm_name} failed for {combination_type}: {dim1_value}+{dim2_value}: {str(exc)}")
                                continue

                    if not algorithm_results:
                        if process_log is not None:
                            process_log.append("No algorithms produced valid results")

                        failed_combinations.append({
                            'combination': f"{combination_type}: {dim1_value} + {dim2_value}",
                            'error': 'No algorithms produced valid results'
                        })
                        continue
                    best_result = max(algorithm_results, key=lambda x: x.accuracy)
                    forecast_result = ForecastResult(
                        combination=combination_dict,
                        selectedAlgorithm=f"{best_result.algorithm} (Best Fit)",
                        accuracy=best_result.accuracy,
                        mae=best_result.mae,
                        rmse=best_result.rmse,
                        historicData=best_result.historicData,
                        forecastData=best_result.forecastData,
                        trend=best_result.trend,
                        allAlgorithms=algorithm_results,
                        processLog=process_log if process_log is not None else []
                    )
                else:
                    if process_log is not None:
                        process_log.append(f"Running algorithm: {config.algorithm}")

                    result = ForecastingEngine.run_algorithm(config.algorithm, aggregated_df, algo_config)
                    forecast_result = ForecastResult(
                        combination=combination_dict,
                        selectedAlgorithm=result.algorithm,
                        accuracy=result.accuracy,
                        mae=result.mae,
                        rmse=result.rmse,
                        historicData=result.historicData,
                        forecastData=result.forecastData,
                        trend=result.trend,
                        processLog=process_log if process_log is not None else []
                    )

                results.append(forecast_result)
                successful_combinations += 1

                if process_log is not None:
                    process_log.append(f"Successfully processed: {combination_type} - {dim1_value} + {dim2_value}")

            except Exception as e:
                if process_log is not None:
                    process_log.append(f"Error processing combination {dim1_value} + {dim2_value}: {e}")

                failed_combinations.append({
                    'combination': f"{combination_type}: {dim1_value} + {dim2_value}",
                    'error': str(e)
                })

        if not results:
            raise ValueError("No valid forecasts could be generated for any combination")

        avg_accuracy = np.mean([r.accuracy for r in results])
        best_combination = max(results, key=lambda x: x.accuracy)
        worst_combination = min(results, key=lambda x: x.accuracy)

        summary = {
            'averageAccuracy': round(avg_accuracy, 2),
            'bestCombination': {
                'combination': best_combination.combination,
                'accuracy': best_combination.accuracy
            },
            'worstCombination': {
                'combination': worst_combination.combination,
                'accuracy': worst_combination.accuracy
            },
            'successfulCombinations': successful_combinations,
            'failedCombinations': len(failed_combinations),
            'failedDetails': failed_combinations
        }

        if process_log is not None:
            process_log.append(f"Two-dimension forecast completed. Successful: {successful_combinations}, Failed: {len(failed_combinations)}")

        return MultiForecastResult(
            results=results,
            totalCombinations=len(combinations),
            summary=summary,
            processLog=process_log if process_log is not None else []
        )

    @staticmethod
    def generate_multi_forecast(db: Session, config: ForecastConfig, process_log: List[str] = None) -> MultiForecastResult:
        """Generate forecasts for multiple combinations"""
        if process_log is not None:
            process_log.append("Generating multi-forecast...")

        products = config.selectedProducts or []
        customers = config.selectedCustomers or []
        locations = config.selectedLocations or []

        if process_log is not None:
            process_log.append(f"Multi-forecast: products={len(products)}, customers={len(customers)}, locations={len(locations)}")

        selected_dimensions = 0
        if products: selected_dimensions += 1
        if customers: selected_dimensions += 1
        if locations: selected_dimensions += 1

        if selected_dimensions < 2:
            raise ValueError("Please select at least two dimensions (Product, Customer, or Location) for multi-selection forecasting")

        if selected_dimensions == 3:
            if process_log is not None:
                process_log.append("Running three-dimension forecast")
                # Check if all three dimensions are selected for advanced mode
                if not (config.selectedProducts and config.selectedCustomers and config.selectedLocations):
                    process_log.append("ERROR: Advanced mode requires all three dimensions to be selected")
                    raise ValueError("Advanced mode requires selection of Products, Customers, and Locations")
                
            return ForecastingEngine.generate_forecast_three_dimensions(db, config, 
                config.selectedProducts, config.selectedCustomers, config.selectedLocations, process_log)
        else:
            if process_log is not None:
                process_log.append("Running two-dimension forecast")
            return ForecastingEngine.generate_forecast_two_dimensions(db, config, products, customers, locations, process_log)

    