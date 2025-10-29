
import pandas as pd
import numpy as np
from scipy import stats
from datetime import timedelta
import warnings

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from statsmodels.tsa.holtwinters import ExponentialSmoothing # type: ignore
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GridSearchCV

from app.model.db import SessionLocal
from app.model.model_persistence import ModelPersistenceManager
from app.schemas.forecast import  DataPoint, ForecastConfig
from app.controller.database import data_Forecast
from app.controller.external_factor import externalFactor
from app.controller.CalculateTrend import method_ForecastingEngine





    # Algorithm implementations (keeping all existing algorithms)
class Algorithms:

    @staticmethod
    def linear_regression_forecast(data: pd.DataFrame, periods: int) -> tuple:
        """Linear regression forecasting with feature engineering"""
        y = data['quantity'].values
        n = len(y)

        # Feature engineering: create lag features and time index
        window = min(5, n - 1)

        # Get external factor columns
        external_factor_cols = [col for col in data.columns if col not in ['date', 'quantity', 'period', 'product', 'customer', 'location']]
        print(f"External factor columns: {external_factor_cols}")
        if window < 1:
            # Not enough data for feature engineering, fallback
            x = np.arange(n).reshape(-1, 1)
            if external_factor_cols:
                x = np.hstack([x, data[external_factor_cols].values])
            model = LinearRegression()
            model.fit(x, y)
            future_x = np.arange(n, n + periods).reshape(-1, 1)

            if external_factor_cols:
                # For simplicity, assume external factors remain at their last known value
                last_factors = data[external_factor_cols].iloc[-1].values
                future_factors = np.tile(last_factors, (periods, 1))
                future_x = np.hstack([future_x, future_factors])
            forecast = model.predict(future_x)
            forecast = np.maximum(forecast, 0)
            predicted = model.predict(x)
            metrics = method_ForecastingEngine.calculate_metrics(y, predicted)
            return forecast, metrics

        X = []
        y_target = []
        for i in range(window, n):
            lags = y[i-window:i]
            time_idx = i
            features = list(lags) + [time_idx]
            if external_factor_cols:
                features.extend(data[external_factor_cols].iloc[i].values)
            X.append(features)
            y_target.append(y[i])

        X = np.array(X)
        y_target = np.array(y_target)

        # Debug print feature engineered data
        print(f"\nFeature engineered data for linear_regression:")
        print("Features (X) first 5 rows:")
        print(X[:5])
        print("Targets (y) first 5 values:")
        print(y_target[:5])

        model = LinearRegression()
        model.fit(X, y_target)

        # Forecast
        forecast = []
        recent_lags = list(y[-window:])
        for i in range(periods):
            features = recent_lags + [n + i]
            if external_factor_cols:
                # For simplicity, assume external factors remain at their last known value
                last_factors = data[external_factor_cols].iloc[-1].values
                features.extend(last_factors)

            pred = model.predict([features])[0]
            pred = max(0, pred)
            forecast.append(pred)
            recent_lags = recent_lags[1:] + [pred]

        forecast = np.array(forecast)

        # Calculate metrics on training data
        predicted = model.predict(X)
        metrics = method_ForecastingEngine.calculate_metrics(y_target, predicted)

        return forecast, metrics

    @staticmethod
    def polynomial_regression_forecast(data: pd.DataFrame, periods: int, degree: int = 2) -> tuple:
        """Polynomial regression forecasting with feature engineering and external factors"""
        y = data['quantity'].values
        n = len(y)
        window = min(5, n - 1)
        # Get external factor columns
        external_factor_cols = [col for col in data.columns if col not in ['date', 'quantity', 'period', 'product', 'customer', 'location']]
        if window < 1:
            x = np.arange(n).reshape(-1, 1)
            if external_factor_cols:
                x = np.hstack([x, data[external_factor_cols].values])
            best_metrics = None
            best_forecast = None
            for d in [2, 3]:
                coeffs = np.polyfit(np.arange(n), y, d)
                poly_func = np.poly1d(coeffs)
                future_x = np.arange(n, n + periods).reshape(-1, 1)
                if external_factor_cols:
                    last_factors = data[external_factor_cols].iloc[-1].values
                    future_factors = np.tile(last_factors, (periods, 1))
                    future_x = np.hstack([future_x, future_factors])
                forecast = poly_func(np.arange(n, n + periods))
                forecast = np.maximum(forecast, 0)
                predicted = poly_func(np.arange(n))
                metrics = method_ForecastingEngine.calculate_metrics(y, predicted)
                if best_metrics is None or metrics['rmse'] < best_metrics['rmse']:
                    best_metrics = metrics
                    best_forecast = forecast
            return best_forecast, best_metrics
        X = []
        y_target = []
        for i in range(window, n):
            lags = y[i-window:i]
            time_idx = i
            features = list(lags) + [time_idx]
            if external_factor_cols:
                features.extend(data[external_factor_cols].iloc[i].values)
            X.append(features)
            y_target.append(y[i])
        X = np.array(X)
        y_target = np.array(y_target)
        best_metrics = None
        best_forecast = None
        for d in [2, 3]:
            coeffs = np.polyfit(np.arange(len(y_target)), y_target, d)
            poly_func = np.poly1d(coeffs)
            future_x = np.arange(len(y_target), len(y_target) + periods)
            forecast = poly_func(future_x)
            forecast = np.maximum(forecast, 0)
            predicted = poly_func(np.arange(len(y_target)))
            metrics = method_ForecastingEngine.calculate_metrics(y_target, predicted)
            if best_metrics is None or metrics['rmse'] < best_metrics['rmse']:
                best_metrics = metrics
                best_forecast = forecast
        return best_forecast, best_metrics


    @staticmethod
    def exponential_smoothing_forecast(data: pd.DataFrame, periods: int, alphas: list = [0.1,0.3,0.5]) -> tuple:
        """Enhanced exponential smoothing with external factors integration"""
        y = data['quantity'].values
        n = len(y)
        external_factor_cols = [col for col in data.columns if col not in ['date', 'quantity', 'period', 'product', 'customer', 'location']]
    
        if n < 3:
            return np.full(periods, y[-1] if len(y) > 0 else 0), {'accuracy': 50.0, 'mae': np.std(y), 'rmse': np.std(y)}
    
        best_metrics = None
        best_forecast = None
    
        for alpha in alphas:
            print(f"Running Exponential Smoothing with alpha={alpha}")
    
            if external_factor_cols:
                window = min(5, n - 1)
                # ===== FIX 1: Create proper train/test split WITHIN the algorithm =====
                # Use 80% for training, 20% for validation
                split_idx = int(n * 0.8)
                train_size = max(window + 1, split_idx)  # Ensure enough data for window
                X_train, y_train = [], []
                X_test, y_test = [], []
                # Build training set
                for i in range(window, train_size):
                    weights = np.array([alpha * (1 - alpha) ** j for j in range(window)])
                    weights = weights / weights.sum()
                    weighted_history = np.sum(weights * y[i-window:i])
                    features = [weighted_history, i]
                    # ===== FIX 2: Use LAGGED external factors =====
                    if external_factor_cols:
                        features.extend(data[external_factor_cols].iloc[i-1].values)  # LAG by 1 period
                    X_train.append(features)
                    y_train.append(y[i])
                # Build test set (if we have enough data)
                if train_size < n:
                    for i in range(train_size, n):
                        weights = np.array([alpha * (1 - alpha) ** j for j in range(window)])
                        weights = weights / weights.sum()
                        weighted_history = np.sum(weights * y[i-window:i])
                        features = [weighted_history, i]
                        if external_factor_cols:
                            features.extend(data[external_factor_cols].iloc[i-1].values)  # LAG by 1 period
                        X_test.append(features)
                        y_test.append(y[i])
                if len(X_train) > 1:
                    X_train = np.array(X_train)
                    y_train = np.array(y_train)
                    # Train model on training data
                    model = LinearRegression()
                    model.fit(X_train, y_train)
                    # ===== FIX 3: Evaluate on TEST data, not training data =====
                    if len(X_test) > 0:
                        X_test = np.array(X_test)
                        y_test = np.array(y_test)
                        predicted = model.predict(X_test)
                        metrics = method_ForecastingEngine.calculate_metrics(y_test, predicted)
                    else:
                        # Fallback: If no test data, use training metrics (but mark it)
                        predicted = model.predict(X_train)
                        metrics = method_ForecastingEngine.calculate_metrics(y_train, predicted)
                        metrics['accuracy'] = metrics['accuracy'] * 0.8  # Penalize for no validation
                    # Generate forecast using FULL dataset
                    forecast = []
                    last_values = y[-window:]
                    for i in range(periods):
                        weights = np.array([alpha * (1 - alpha) ** j for j in range(len(last_values))])
                        weights = weights / weights.sum()
                        weighted_history = np.sum(weights * last_values)
                        features = [weighted_history, n + i]
                        if external_factor_cols:
                            # Use last known external factor values
                            features.extend(data[external_factor_cols].iloc[-1].values)
                        pred = model.predict([features])[0]
                        pred = max(0, pred)
                        forecast.append(pred)
                        last_values = np.append(last_values[1:], pred)
                else:
                    # Fallback to simple smoothing
                    smoothed = pd.Series(y).ewm(alpha=alpha).mean().values
                    forecast = np.full(periods, smoothed[-1])
                    metrics = method_ForecastingEngine.calculate_metrics(y[1:], smoothed[1:])
            else:
                # Traditional exponential smoothing without external factors
                smoothed = pd.Series(y).ewm(alpha=alpha).mean().values
                forecast = np.full(periods, smoothed[-1])
                metrics = method_ForecastingEngine.calculate_metrics(y[1:], smoothed[1:])
    
            print(f"Alpha={alpha}, RMSE={metrics['rmse']:.2f}, MAE={metrics['mae']:.2f}, Accuracy={metrics['accuracy']:.2f}")
    
            if best_metrics is None or metrics['rmse'] < best_metrics['rmse']:
                best_metrics = metrics
                best_forecast = forecast
    
        return np.array(best_forecast), best_metrics

    @staticmethod

    def holt_winters_forecast(data: pd.DataFrame, periods: int, season_length: int = 12) -> tuple:

        """Enhanced Holt-Winters with external factors integration"""

        y = data['quantity'].values

        n = len(y)

        external_factor_cols = [col for col in data.columns if col not in ['date', 'quantity', 'period', 'product', 'customer', 'location']]
    
        if n < 2 * season_length:

            return Algorithms.exponential_smoothing_forecast(data, periods)
    
        if external_factor_cols:

            # Enhanced Holt-Winters with external factor regression

            # First decompose the series using traditional Holt-Winters

            alpha, beta, gamma = 0.3, 0.1, 0.1
    
            level = np.mean(y[:season_length])

            trend = (np.mean(y[season_length:2*season_length]) - np.mean(y[:season_length])) / season_length

            seasonal = y[:season_length] - level
    
            levels = [level]

            trends = [trend]

            seasonals = list(seasonal)

            fitted = []

            residuals = []
    
            # Apply Holt-Winters to get base forecast

            for i in range(len(y)):

                if i == 0:

                    forecast_val = level + trend + seasonal[i % season_length]

                    fitted.append(forecast_val)

                    residuals.append(y[i] - forecast_val)

                else:

                    level = alpha * (y[i] - seasonals[i % season_length]) + (1 - alpha) * (levels[-1] + trends[-1])

                    trend = beta * (level - levels[-1]) + (1 - beta) * trends[-1]

                    if len(seasonals) > i:

                        seasonals[i % season_length] = gamma * (y[i] - level) + (1 - gamma) * seasonals[i % season_length]
    
                    levels.append(level)

                    trends.append(trend)

                    forecast_val = level + trend + seasonals[i % season_length]

                    fitted.append(forecast_val)

                    residuals.append(y[i] - forecast_val)
    
            # Use external factors to model residuals

            window = min(3, len(residuals) - 1)

            if window > 0 and len(residuals) > window:

                X, y_residual = [], []

                for i in range(window, len(residuals)):

                    features = list(residuals[i-window:i])  # Lag residuals

                    features.extend(data[external_factor_cols].iloc[i].values)

                    X.append(features)

                    y_residual.append(residuals[i])
    
                if len(X) > 1:

                    X = np.array(X)

                    y_residual = np.array(y_residual)
    
                    # Model residuals with external factors

                    residual_model = LinearRegression()

                    residual_model.fit(X, y_residual)
    
                    # Forecast with external factors

                    forecast = []

                    recent_residuals = residuals[-window:]
    
                    for i in range(periods):

                        # Base Holt-Winters forecast

                        hw_forecast = level + (i + 1) * trend + seasonals[(len(y) + i) % season_length]
    
                        # Residual correction using external factors

                        features = list(recent_residuals)

                        features.extend(data[external_factor_cols].iloc[-1].values)
    
                        residual_correction = residual_model.predict([features])[0]

                        final_forecast = hw_forecast + residual_correction

                        final_forecast = max(0, final_forecast)
    
                        forecast.append(final_forecast)

                        recent_residuals = recent_residuals[1:] + [residual_correction]
    
                    # FIX: Calculate metrics on matching-length arrays

                    # Only use the portion of data that corresponds to X

                    y_subset = y[window:]  # Match the length of X

                    fitted_subset = np.array(fitted[window:])  # Match the length of X

                    residual_predictions = residual_model.predict(X)

                    fitted_corrected = fitted_subset + residual_predictions

                    metrics = method_ForecastingEngine.calculate_metrics(y_subset, fitted_corrected)
    
                    return np.array(forecast), metrics
    
        # Traditional Holt-Winters without external factors

        alpha, beta, gamma = 0.3, 0.1, 0.1
    
        level = np.mean(y[:season_length])

        trend = (np.mean(y[season_length:2*season_length]) - np.mean(y[:season_length])) / season_length

        seasonal = y[:season_length] - level
    
        levels = [level]

        trends = [trend]

        seasonals = list(seasonal)

        fitted = []
    
        for i in range(len(y)):

            if i == 0:

                fitted.append(level + trend + seasonal[i % season_length])

            else:

                level = alpha * (y[i] - seasonals[i % season_length]) + (1 - alpha) * (levels[-1] + trends[-1])

                trend = beta * (level - levels[-1]) + (1 - beta) * trends[-1]

                if len(seasonals) > i:

                    seasonals[i % season_length] = gamma * (y[i] - level) + (1 - gamma) * seasonals[i % season_length]
    
                levels.append(level)

                trends.append(trend)

                fitted.append(level + trend + seasonals[i % season_length])
    
        forecast = []

        for i in range(periods):

            forecast_value = level + (i + 1) * trend + seasonals[(len(y) + i) % season_length]

            forecast.append(max(0, forecast_value))
    
        metrics = method_ForecastingEngine.calculate_metrics(y, fitted)
    
        return np.array(forecast), metrics
 

    @staticmethod
    def arima_forecast(data: pd.DataFrame, periods: int) -> tuple:
        """Actual ARIMA/ARIMAX forecasting using statsmodels"""
        from statsmodels.tsa.arima.model import ARIMA
        from pmdarima import auto_arima # type: ignore
        import warnings

        y = data['quantity'].values
        external_factor_cols = [col for col in data.columns if col not in ['date', 'quantity', 'period', 'product', 'customer', 'location']]

        if len(y) < 10:  # Need sufficient data for ARIMA
            return Algorithms.exponential_smoothing_forecast(data, periods)

        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore")

                if external_factor_cols:
                    # ARIMAX: ARIMA with external regressors
                    print(f"Running ARIMAX with external factors: {external_factor_cols}")

                    # Prepare external regressors
                    exog = data[external_factor_cols].values

                    # Auto-select ARIMA parameters with external regressors
                    try:
                        auto_model = auto_arima(
                            y, 
                            exogenous=exog,
                            start_p=0, start_q=0, max_p=3, max_q=3, max_d=2,
                            seasonal=False,
                            stepwise=True,
                            suppress_warnings=True,
                            error_action='ignore',
                            trace=False
                        )

                        # Forecast external factors properly
                        external_factor_cols = [col for col in data.columns if col not in ['date', 'quantity', 'period', 'product', 'customer', 'location']]
                        future_factors = ForecastingEngine.forecast_external_factors(data, external_factor_cols, periods)

                        # Create future exogenous matrix
                        future_exog = np.column_stack([future_factors[col] for col in external_factor_cols])
                        forecast = auto_model.predict(n_periods=periods, exogenous=future_exog)
                        forecast = np.maximum(forecast, 0)

                        # Calculate metrics
                        fitted = auto_model.fittedvalues()
                        if len(fitted) == len(y):
                            metrics = method_ForecastingEngine.calculate_metrics(y, fitted)
                        else:
                            # Handle case where fitted values might be shorter due to differencing
                            start_idx = len(y) - len(fitted)
                            metrics = method_ForecastingEngine.calculate_metrics(y[start_idx:], fitted)

                        print(f"ARIMAX model: {auto_model.order}, AIC: {auto_model.aic():.2f}")
                        return forecast, metrics

                    except Exception as e:
                        print(f"Auto ARIMAX failed: {e}, trying manual ARIMAX")

                        # Fallback to manual ARIMAX
                        for order in [(1,1,1), (2,1,1), (1,1,2), (0,1,1)]:
                            try:
                                model = ARIMA(y, exog=exog, order=order)
                                fitted_model = model.fit()

                                # Use forecasted external factors
                                future_exog = np.column_stack([future_factors[col] for col in external_factor_cols])
                                forecast = fitted_model.forecast(steps=periods, exog=future_exog)
                                forecast = np.maximum(forecast, 0)

                                fitted = fitted_model.fittedvalues
                                if len(fitted) == len(y):
                                    metrics = method_ForecastingEngine.calculate_metrics(y, fitted)
                                else:
                                    start_idx = len(y) - len(fitted)
                                    metrics = method_ForecastingEngine.calculate_metrics(y[start_idx:], fitted)

                                print(f"Manual ARIMAX model: {order}, AIC: {fitted_model.aic:.2f}")
                                return forecast, metrics

                            except:
                                continue

                else:
                    # Traditional ARIMA without external factors
                    print("Running ARIMA without external factors")

                    try:
                        # Auto-select ARIMA parameters
                        auto_model = auto_arima(
                            y,
                            start_p=0, start_q=0, max_p=3, max_q=3, max_d=2,
                            seasonal=False,
                            stepwise=True,
                            suppress_warnings=True,
                            error_action='ignore',
                            trace=False
                        )

                        forecast = auto_model.predict(n_periods=periods)
                        forecast = np.maximum(forecast, 0)

                        # Calculate metrics
                        fitted = auto_model.fittedvalues()
                        if len(fitted) == len(y):
                            metrics = method_ForecastingEngine.calculate_metrics(y, fitted)
                        else:
                            start_idx = len(y) - len(fitted)
                            metrics = method_ForecastingEngine.calculate_metrics(y[start_idx:], fitted)

                        print(f"ARIMA model: {auto_model.order}, AIC: {auto_model.aic():.2f}")
                        return forecast, metrics

                    except Exception as e:
                        print(f"Auto ARIMA failed: {e}, trying manual ARIMA")

                        # Fallback to manual ARIMA
                        for order in [(1,1,1), (2,1,1), (1,1,2), (0,1,1), (1,0,1)]:
                            try:
                                model = ARIMA(y, order=order)
                                fitted_model = model.fit()

                                forecast = fitted_model.forecast(steps=periods)
                                forecast = np.maximum(forecast, 0)

                                fitted = fitted_model.fittedvalues
                                if len(fitted) == len(y):
                                    metrics = method_ForecastingEngine.calculate_metrics(y, fitted)
                                else:
                                    start_idx = len(y) - len(fitted)
                                    metrics = method_ForecastingEngine.calculate_metrics(y[start_idx:], fitted)

                                print(f"Manual ARIMA model: {order}, AIC: {fitted_model.aic:.2f}")
                                return forecast, metrics

                            except:
                                continue

        except Exception as e:
            print(f"ARIMA forecasting failed: {e}")

        # Final fallback to exponential smoothing
        print("ARIMA failed, falling back to exponential smoothing")
        return Algorithms.exponential_smoothing_forecast(data, periods)

    @staticmethod

    def random_forest_forecast(data: pd.DataFrame, periods: int, n_estimators_list: list = [50, 100, 200], max_depth_list: list = [3, 5, None]) -> tuple:

        """Random Forest regression forecasting with hyperparameter tuning and proper train/test split"""

        y = data['quantity'].values

        dates = pd.to_datetime(data['date'])

        n = len(y)
    
        # Get external factor columns

        external_factor_cols = [col for col in data.columns if col not in ['date', 'quantity', 'period', 'product', 'customer', 'location']]
    
        if n < 6:

            return Algorithms.linear_regression_forecast(data, periods)
    
        # Create features

        features = []

        targets = []

        window = min(5, n - 1)
    
        for i in range(window, n):

            lags = y[i-window:i]

            # FIXED: Remove sequential trend, use normalized cyclic features

            seasonal = (i % 12) / 12.0  # Normalized seasonal

            month = dates.iloc[i].month / 12.0  # Normalized month

            quarter = dates.iloc[i].quarter / 4.0  # Normalized quarter

            feature_vector = list(lags) + [seasonal, month, quarter]

            if external_factor_cols:

                feature_vector.extend(data[external_factor_cols].iloc[i].values)

            features.append(feature_vector)

            targets.append(y[i])
    
        if len(features) < 3:

            return Algorithms.linear_regression_forecast(data, periods)
    
        features = np.array(features)

        targets = np.array(targets)
    
        # FIXED: Proper train/test split (80/20)

        split_idx = int(len(features) * 0.8)

        if split_idx < 1 or len(features) - split_idx < 1:

            split_idx = len(features) - 1
    
        X_train = features[:split_idx]

        X_test = features[split_idx:]

        y_train = targets[:split_idx]

        y_test = targets[split_idx:]
    
        best_metrics = None

        best_forecast = None

        best_model = None

        best_params = None
    
        # Hyperparameter tuning

        for n_estimators in n_estimators_list:

            for max_depth in max_depth_list:

                print(f"Running Random Forest with n_estimators={n_estimators}, max_depth={max_depth}")

                try:

                    model = RandomForestRegressor(

                        n_estimators=n_estimators, 

                        max_depth=max_depth, 

                        random_state=42,

                        n_jobs=-1  # Use all CPU cores

                    )

                    # FIXED: Train only on training data

                    model.fit(X_train, y_train)
    
                    # FIXED: Evaluate on TEST data (unseen)

                    if len(X_test) > 0:

                        test_predicted = model.predict(X_test)

                        metrics = method_ForecastingEngine.calculate_metrics(y_test, test_predicted)

                    else:

                        # Fallback if test set too small

                        train_predicted = model.predict(X_train)

                        metrics = method_ForecastingEngine.calculate_metrics(y_train, train_predicted)

                        metrics['accuracy'] = max(0, metrics['accuracy'] - 10)  # Penalty
    
                    print(f"n_estimators={n_estimators}, max_depth={max_depth}, RMSE={metrics['rmse']:.2f}, MAE={metrics['mae']:.2f}, Accuracy={metrics['accuracy']:.2f}")
    
                    if best_metrics is None or metrics['rmse'] < best_metrics['rmse']:

                        best_metrics = metrics

                        best_model = model

                        best_params = (n_estimators, max_depth)

                except Exception as e:

                    print(f"Error with n_estimators={n_estimators}, max_depth={max_depth}: {e}")

                    continue
    
        if best_model is None:

            return Algorithms.linear_regression_forecast(data, periods)
    
        # FIXED: Retrain best model on ALL data for final forecast

        print(f"Retraining best model (n_estimators={best_params[0]}, max_depth={best_params[1]}) on full dataset")

        best_model.fit(features, targets)
    
        # Generate future forecast

        forecast = []

        recent_values = list(y[-window:])

        last_date = dates.iloc[-1]
    
        for i in range(periods):

            # FIXED: Use normalized cyclic features (no sequential trend)

            seasonal_val = ((n + i) % 12) / 12.0

            next_date = last_date + pd.DateOffset(months=i+1)

            month_val = next_date.month / 12.0

            quarter_val = next_date.quarter / 4.0

            feature_vector = recent_values + [seasonal_val, month_val, quarter_val]

            if external_factor_cols:

                # Use last known external factors (or forecast them if available)

                last_factors = data[external_factor_cols].iloc[-1].values

                feature_vector.extend(last_factors)
    
            next_value = best_model.predict([feature_vector])[0]

            next_value = max(0, next_value)

            forecast.append(next_value)

            recent_values = recent_values[1:] + [next_value]
    
        return np.array(forecast), best_metrics
    

    @staticmethod
    def seasonal_decomposition_forecast(data: pd.DataFrame, periods: int, season_length: int = 12) -> tuple:
        """Enhanced seasonal decomposition with external factors"""
        y = data['quantity'].values
        external_factor_cols = [col for col in data.columns if col not in ['date', 'quantity', 'period', 'product', 'customer', 'location']]

        if len(y) < 2 * season_length:
            return Algorithms.linear_regression_forecast(data, periods)

        # Simple seasonal decomposition
        trend = np.convolve(y, np.ones(season_length)/season_length, mode='same')

        # Calculate seasonal component
        detrended = y - trend
        seasonal_pattern = []
        for i in range(season_length):
            seasonal_values = [detrended[j] for j in range(i, len(detrended), season_length)]
            seasonal_pattern.append(np.mean(seasonal_values))

        if external_factor_cols:
            # Use external factors to enhance trend forecasting
            x = np.arange(len(trend))
            valid_trend = ~np.isnan(trend)

            if np.sum(valid_trend) > season_length:
                # Prepare features for trend modeling
                X_trend, y_trend = [], []
                for i in range(season_length, len(y)):
                    if not np.isnan(trend[i]):
                        features = [i]  # Time index
                        features.extend(data[external_factor_cols].iloc[i].values)
                        X_trend.append(features)
                        y_trend.append(trend[i])

                if len(X_trend) > 1:
                    X_trend = np.array(X_trend)
                    y_trend = np.array(y_trend)

                    # Model trend with external factors
                    trend_model = LinearRegression()
                    trend_model.fit(X_trend, y_trend)

                    # Forecast trend with external factors
                    future_trend = []
                    for i in range(periods):
                        features = [len(y) + i]
                        features.extend(data[external_factor_cols].iloc[-1].values)
                        trend_forecast = trend_model.predict([features])[0]
                        future_trend.append(trend_forecast)

                    # Forecast seasonal (repeat pattern)
                    future_seasonal = [seasonal_pattern[(len(y) + i) % season_length] for i in range(periods)]

                    # Combine forecast
                    forecast = np.array(future_trend) + np.array(future_seasonal)
                    forecast = np.maximum(forecast, 0)

                    # Calculate metrics using model predictions
                    trend_predicted = trend_model.predict(X_trend)
                    seasonal_full = np.tile(seasonal_pattern, len(y) // season_length + 1)[:len(y)]
                    fitted = np.full(len(y), np.nan)

                    for i, idx in enumerate(range(season_length, len(y))):
                        if not np.isnan(trend[idx]):
                            fitted[idx] = trend_predicted[X_trend[:, 0] == idx][0] if np.any(X_trend[:, 0] == idx) else trend[idx]
                            fitted[idx] += seasonal_full[idx]

                    valid_fitted = ~np.isnan(fitted)
                    if np.sum(valid_fitted) > 0:
                        metrics = method_ForecastingEngine.calculate_metrics(y[valid_fitted], fitted[valid_fitted])
                    else:
                        metrics = {'accuracy': 50.0, 'mae': np.std(y), 'rmse': np.std(y)}

                    return forecast, metrics

        # Traditional seasonal decomposition without external factors
        x = np.arange(len(trend))
        valid_trend = ~np.isnan(trend)
        if np.sum(valid_trend) > 1:
            slope, intercept, _, _, _ = stats.linregress(x[valid_trend], trend[valid_trend])
            future_trend = [slope * (len(y) + i) + intercept for i in range(periods)]
        else:
            future_trend = [np.nanmean(trend)] * periods

        future_seasonal = [seasonal_pattern[(len(y) + i) % season_length] for i in range(periods)]

        forecast = np.array(future_trend) + np.array(future_seasonal)
        forecast = np.maximum(forecast, 0)

        seasonal_full = np.tile(seasonal_pattern, len(y) // season_length + 1)[:len(y)]
        fitted = trend + seasonal_full
        valid_fitted = ~np.isnan(fitted)
        if np.sum(valid_fitted) > 0:
            metrics = method_ForecastingEngine.calculate_metrics(y[valid_fitted], fitted[valid_fitted])
        else:
            metrics = {'accuracy': 50.0, 'mae': np.std(y), 'rmse': np.std(y)}

        return forecast, metrics

    @staticmethod
    def moving_average_forecast(data: pd.DataFrame, periods: int, window: int = 3) -> tuple:
        """Enhanced moving average forecasting with external factors"""
        y = data['quantity'].values
        external_factor_cols = [col for col in data.columns if col not in ['date', 'quantity', 'period', 'product', 'customer', 'location']]
        window = min(window, len(y))

        if external_factor_cols and len(y) > window + 2:
            # Moving average with external factor regression
            ma_values = []
            for i in range(len(y)):
                start_idx = max(0, i - window + 1)
                ma_values.append(np.mean(y[start_idx:i+1]))

            # Use external factors to adjust moving average
            X, y_target = [], []
            for i in range(window, len(y)):
                features = [ma_values[i]]  # Moving average as base feature
                features.extend(data[external_factor_cols].iloc[i].values)  # External factors
                X.append(features)
                y_target.append(y[i])

            if len(X) > 1:
                X = np.array(X)
                y_target = np.array(y_target)

                # Fit model to adjust moving average with external factors
                model = LinearRegression()
                model.fit(X, y_target)

                # Forecast
                forecast = []
                for i in range(periods):
                    # Calculate moving average based on recent values
                    if i == 0:
                        recent_avg = np.mean(y[-window:])
                    else:
                        # Use forecasted values for moving average
                        recent_values = list(y[-window+i:]) + forecast[:i]
                        recent_avg = np.mean(recent_values[-window:])

                    # Apply external factors
                    features = [recent_avg]
                    features.extend(data[external_factor_cols].iloc[-1].values)

                    adjusted_forecast = model.predict([features])[0]
                    adjusted_forecast = max(0, adjusted_forecast)
                    forecast.append(adjusted_forecast)

                # Calculate metrics
                predicted = model.predict(X)
                metrics = method_ForecastingEngine.calculate_metrics(y_target, predicted)

                return np.array(forecast), metrics

        # Traditional moving average without external factors
        moving_avg = []
        for i in range(len(y)):
            start_idx = max(0, i - window + 1)
            moving_avg.append(np.mean(y[start_idx:i+1]))

        last_avg = np.mean(y[-window:])
        forecast = np.full(periods, last_avg)

        metrics = method_ForecastingEngine.calculate_metrics(y[window-1:], moving_avg[window-1:])

        return forecast, metrics

    @staticmethod
    def sarima_forecast(data: pd.DataFrame, periods: int) -> tuple:
        """Actual SARIMA/SARIMAX forecasting using statsmodels"""
        from statsmodels.tsa.arima.model import ARIMA
        from pmdarima import auto_arima # type: ignore
        import warnings

        y = data['quantity'].values
        external_factor_cols = [col for col in data.columns if col not in ['date', 'quantity', 'period', 'product', 'customer', 'location']]

        if len(y) < 24:  # Need at least 2 seasons for SARIMA
            return Algorithms.arima_forecast(data, periods)

        # Determine seasonal period based on data frequency
        # Assume monthly data, so seasonal period = 12
        seasonal_period = 12
        if len(y) < 2 * seasonal_period:
            seasonal_period = max(4, len(y) // 3)  # Quarterly or adaptive

        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore")

                if external_factor_cols:
                    # SARIMAX: SARIMA with external regressors
                    print(f"Running SARIMAX with external factors: {external_factor_cols}, seasonal_period: {seasonal_period}")

                    # Prepare external regressors
                    exog = data[external_factor_cols].values

                    # Auto-select SARIMA parameters with external regressors
                    try:
                        auto_model = auto_arima(
                            y, 
                            exogenous=exog,
                            start_p=0, start_q=0, max_p=2, max_q=2, max_d=1,
                            start_P=0, start_Q=0, max_P=2, max_Q=2, max_D=1,
                            seasonal=True, m=seasonal_period,
                            stepwise=True,
                            suppress_warnings=True,
                            error_action='ignore',
                            trace=False
                        )

                        # Forecast external factors properly
                        future_factors = externalFactor.forecast_external_factors(data, external_factor_cols, periods)

                        # Create future exogenous matrix
                        future_exog = np.column_stack([future_factors[col] for col in external_factor_cols])
                        forecast = auto_model.predict(n_periods=periods, exogenous=future_exog)
                        forecast = np.maximum(forecast, 0)

                        # Calculate metrics
                        fitted = auto_model.fittedvalues()
                        if len(fitted) == len(y):
                            metrics = method_ForecastingEngine.calculate_metrics(y, fitted)
                        else:
                            start_idx = len(y) - len(fitted)
                            metrics = method_ForecastingEngine.calculate_metrics(y[start_idx:], fitted)

                        print(f"SARIMAX model: {auto_model.order}x{auto_model.seasonal_order}, AIC: {auto_model.aic():.2f}")
                        return forecast, metrics

                    except Exception as e:
                        print(f"Auto SARIMAX failed: {e}, trying manual SARIMAX")

                        # Fallback to manual SARIMAX
                        seasonal_orders = [
                            (1, 1, 1, seasonal_period),
                            (0, 1, 1, seasonal_period),
                            (1, 1, 0, seasonal_period),
                            (2, 1, 1, seasonal_period)
                        ]

                        for seasonal_order in seasonal_orders:
                            for order in [(1,1,1), (0,1,1), (1,1,0)]:
                                try:
                                    model = ARIMA(y, exog=exog, order=order, seasonal_order=seasonal_order)
                                    fitted_model = model.fit()

                                    # Use forecasted external factors
                                    future_exog = np.column_stack([future_factors[col] for col in external_factor_cols])
                                    forecast = fitted_model.forecast(steps=periods, exog=future_exog)
                                    forecast = np.maximum(forecast, 0)

                                    fitted = fitted_model.fittedvalues
                                    if len(fitted) == len(y):
                                        metrics = method_ForecastingEngine.calculate_metrics(y, fitted)
                                    else:
                                        start_idx = len(y) - len(fitted)
                                        metrics = method_ForecastingEngine.calculate_metrics(y[start_idx:], fitted)

                                    print(f"Manual SARIMAX model: {order}x{seasonal_order}, AIC: {fitted_model.aic:.2f}")
                                    return forecast, metrics

                                except:
                                    continue

                else:
                    # Traditional SARIMA without external factors
                    print(f"Running SARIMA without external factors, seasonal_period: {seasonal_period}")

                    try:
                        # Auto-select SARIMA parameters
                        auto_model = auto_arima(
                            y,
                            start_p=0, start_q=0, max_p=2, max_q=2, max_d=1,
                            start_P=0, start_Q=0, max_P=2, max_Q=2, max_D=1,
                            seasonal=True, m=seasonal_period,
                            stepwise=True,
                            suppress_warnings=True,
                            error_action='ignore',
                            trace=False
                        )

                        forecast = auto_model.predict(n_periods=periods)
                        forecast = np.maximum(forecast, 0)

                        # Calculate metrics
                        fitted = auto_model.fittedvalues()
                        if len(fitted) == len(y):
                            metrics = method_ForecastingEngine.calculate_metrics(y, fitted)
                        else:
                            start_idx = len(y) - len(fitted)
                            metrics = method_ForecastingEngine.calculate_metrics(y[start_idx:], fitted)

                        print(f"SARIMA model: {auto_model.order}x{auto_model.seasonal_order}, AIC: {auto_model.aic():.2f}")
                        return forecast, metrics

                    except Exception as e:
                        print(f"Auto SARIMA failed: {e}, trying manual SARIMA")

                        # Fallback to manual SARIMA
                        seasonal_orders = [
                            (1, 1, 1, seasonal_period),
                            (0, 1, 1, seasonal_period),
                            (1, 1, 0, seasonal_period),
                            (2, 1, 1, seasonal_period)
                        ]

                        for seasonal_order in seasonal_orders:
                            for order in [(1,1,1), (0,1,1), (1,1,0)]:
                                try:
                                    model = ARIMA(y, order=order, seasonal_order=seasonal_order)
                                    fitted_model = model.fit()

                                    forecast = fitted_model.forecast(steps=periods)
                                    forecast = np.maximum(forecast, 0)

                                    fitted = fitted_model.fittedvalues
                                    if len(fitted) == len(y):
                                        metrics = method_ForecastingEngine.calculate_metrics(y, fitted)
                                    else:
                                        start_idx = len(y) - len(fitted)
                                        metrics = method_ForecastingEngine.calculate_metrics(y[start_idx:], fitted)

                                    print(f"Manual SARIMA model: {order}x{seasonal_order}, AIC: {fitted_model.aic:.2f}")
                                    return forecast, metrics

                                except:
                                    continue

        except Exception as e:
            print(f"SARIMA forecasting failed: {e}")

        # Final fallback to ARIMA
        print("SARIMA failed, falling back to ARIMA")
        return Algorithms.arima_forecast(data, periods)

    @staticmethod
    def prophet_like_forecast(data: pd.DataFrame, periods: int) -> tuple:
        """Actual Facebook Prophet forecasting with external regressors support"""
        from prophet import Prophet # type: ignore
        import warnings

        y = data['quantity'].values
        dates = pd.to_datetime(data['date'])
        external_factor_cols = [col for col in data.columns if col not in ['date', 'quantity', 'period', 'product', 'customer', 'location']]

        if len(y) < 10:  # Need sufficient data for Prophet
            return Algorithms.linear_regression_forecast(data, periods)

        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore")

                # Prepare data for Prophet (requires 'ds' and 'y' columns)
                prophet_data = pd.DataFrame({
                    'ds': dates,
                    'y': y
                })

                # Add external regressors if available
                if external_factor_cols:
                    print(f"Running Prophet with external regressors: {external_factor_cols}")
                    for col in external_factor_cols:
                        prophet_data[col] = data[col].values

                # Initialize Prophet model
                model = Prophet(
                    yearly_seasonality=True if len(y) >= 24 else False,
                    weekly_seasonality=False,  # Assuming monthly data
                    daily_seasonality=False,
                    seasonality_mode='multiplicative',
                    changepoint_prior_scale=0.05,
                    seasonality_prior_scale=10.0,
                    interval_width=0.8
                )

                # Add external regressors to the model
                if external_factor_cols:
                    for col in external_factor_cols:
                        model.add_regressor(col)

                # Fit the model
                model.fit(prophet_data)

                # Create future dataframe
                future = model.make_future_dataframe(periods=periods, freq='MS')  # Monthly start

                # Add external regressor values for future periods
                if external_factor_cols:
                    # Forecast external factors properly
                    future_factors = externalFactor.forecast_external_factors(data, external_factor_cols, periods)

                    for col in external_factor_cols:
                        # Fill historical values
                        future[col] = np.nan
                        future.loc[:len(prophet_data)-1, col] = prophet_data[col].values
                        # Use forecasted values for future periods
                        future.loc[len(prophet_data):, col] = future_factors[col]

                # Make predictions
                forecast_df = model.predict(future)

                # Extract forecast values
                forecast = forecast_df['yhat'].iloc[-periods:].values
                forecast = np.maximum(forecast, 0)

                # Calculate metrics using fitted values
                fitted = forecast_df['yhat'].iloc[:len(y)].values
                metrics = method_ForecastingEngine.calculate_metrics(y, fitted)

                print(f"Prophet model fitted successfully with {len(external_factor_cols)} external regressors")
                return forecast, metrics

        except Exception as e:
            print(f"Prophet forecasting failed: {e}")

            # Fallback to simplified Prophet without external regressors
            try:
                print("Trying Prophet without external regressors...")

                prophet_data = pd.DataFrame({
                    'ds': dates,
                    'y': y
                })

                model = Prophet(
                    yearly_seasonality=True if len(y) >= 24 else False,
                    weekly_seasonality=False,
                    daily_seasonality=False,
                    seasonality_mode='additive',
                    changepoint_prior_scale=0.05
                )

                model.fit(prophet_data)
                future = model.make_future_dataframe(periods=periods, freq='MS')
                forecast_df = model.predict(future)

                forecast = forecast_df['yhat'].iloc[-periods:].values
                forecast = np.maximum(forecast, 0)

                fitted = forecast_df['yhat'].iloc[:len(y)].values
                metrics = method_ForecastingEngine.calculate_metrics(y, fitted)

                print("Prophet model fitted successfully without external regressors")
                return forecast, metrics

            except Exception as e2:
                print(f"Prophet fallback also failed: {e2}")

        # Final fallback to linear regression
        print("Prophet failed, falling back to linear regression")
        return Algorithms.linear_regression_forecast(data, periods)

    @staticmethod
    def lstm_simple_forecast(data: pd.DataFrame, periods: int) -> tuple:
        """Actual LSTM forecasting using TensorFlow/Keras with external factors support"""
        import tensorflow as tf
        from tensorflow.keras.models import Sequential # type: ignore
        from tensorflow.keras.layers import LSTM, Dense, Dropout # type: ignore
        from tensorflow.keras.optimizers import Adam # type: ignore
        from sklearn.preprocessing import MinMaxScaler
        import warnings

        y = data['quantity'].values
        external_factor_cols = [col for col in data.columns if col not in ['date', 'quantity', 'period', 'product', 'customer', 'location']]
        n = len(y)

        if n < 20:  # Need sufficient data for LSTM
            return Algorithms.linear_regression_forecast(data, periods)

        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore")

                # Set random seeds for reproducibility
                tf.random.set_seed(42)
                np.random.seed(42)

                # Prepare data
                window_size = min(10, n // 3)  # Use larger window for LSTM

                # Scale the data
                scaler_y = MinMaxScaler()
                y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).flatten()

                # Handle external factors
                external_data = None
                scaler_external = None
                if external_factor_cols:
                    print(f"Running LSTM with external factors: {external_factor_cols}")
                    external_data = data[external_factor_cols].values
                    scaler_external = MinMaxScaler()
                    external_data = scaler_external.fit_transform(external_data)

                # Create sequences
                X, y_target = [], []
                for i in range(window_size, n):
                    # Time series features
                    sequence = y_scaled[i-window_size:i]

                    if external_factor_cols:
                        # Add external factors to each time step
                        external_seq = external_data[i-window_size:i]
                        # Combine time series with external factors
                        combined_seq = np.column_stack([sequence.reshape(-1, 1), external_seq])
                        X.append(combined_seq)
                    else:
                        X.append(sequence.reshape(-1, 1))

                    y_target.append(y_scaled[i])

                X = np.array(X)
                y_target = np.array(y_target)

                if len(X) < 10:  # Need minimum samples for LSTM
                    return Algorithms.linear_regression_forecast(data, periods)

                # Determine input shape
                if external_factor_cols:
                    input_shape = (window_size, 1 + len(external_factor_cols))
                else:
                    input_shape = (window_size, 1)

                print(f"LSTM input shape: {input_shape}, samples: {len(X)}")

                # Build LSTM model
                model = Sequential([
                    LSTM(50, return_sequences=True, input_shape=input_shape),
                    Dropout(0.2),
                    LSTM(50, return_sequences=False),
                    Dropout(0.2),
                    Dense(25),
                    Dense(1)
                ])

                model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')

                # Train the model
                history = model.fit(
                    X, y_target,
                    epochs=50,
                    batch_size=min(32, len(X) // 2),
                    verbose=0,
                    validation_split=0.2 if len(X) > 20 else 0
                )

                # Make predictions for training data (for metrics)
                predicted_scaled = model.predict(X, verbose=0).flatten()
                predicted = scaler_y.inverse_transform(predicted_scaled.reshape(-1, 1)).flatten()
                actual_for_metrics = scaler_y.inverse_transform(y_target.reshape(-1, 1)).flatten()

                # Generate forecasts
                forecast = []
                current_sequence = X[-1].copy()  # Last sequence from training data

                for i in range(periods):
                    # Predict next value
                    next_pred_scaled = model.predict(current_sequence.reshape(1, window_size, -1), verbose=0)[0, 0]
                    next_pred = scaler_y.inverse_transform([[next_pred_scaled]])[0, 0]
                    next_pred = max(0, next_pred)
                    forecast.append(next_pred)

                    # Update sequence for next prediction
                    if external_factor_cols:
                        # Use last known external factor values
                        last_external = external_data[-1]
                        next_scaled = scaler_y.transform([[next_pred]])[0, 0]
                        next_combined = np.array([next_scaled] + list(last_external))

                        # Shift sequence and add new prediction
                        current_sequence = np.roll(current_sequence, -1, axis=0)
                        current_sequence[-1] = next_combined
                    else:
                        next_scaled = scaler_y.transform([[next_pred]])[0, 0]
                        current_sequence = np.roll(current_sequence, -1, axis=0)
                        current_sequence[-1, 0] = next_scaled

                # Calculate metrics
                metrics = method_ForecastingEngine.calculate_metrics(actual_for_metrics, predicted)

                print(f"LSTM model trained successfully. Final loss: {history.history['loss'][-1]:.4f}")
                return np.array(forecast), metrics

        except Exception as e:
            print(f"LSTM forecasting failed: {e}")

            # Fallback to neural network (MLP)
            try:
                print("Trying MLP as LSTM fallback...")

                window_size = min(5, n - 1)
                X, y_target = [], []

                for i in range(window_size, n):
                    features = list(y[i-window_size:i])
                    if external_factor_cols:
                        features.extend(data[external_factor_cols].iloc[i].values)
                    X.append(features)
                    y_target.append(y[i])

                X = np.array(X)
                y_target = np.array(y_target)

                if len(X) >= 3:
                    model = MLPRegressor(
                        hidden_layer_sizes=(50, 25), 
                        max_iter=500, 
                        random_state=42, 
                        alpha=0.01
                    )
                    model.fit(X, y_target)

                    # Forecast
                    forecast = []
                    recent_values = list(y[-window_size:])

                    for _ in range(periods):
                        features = list(recent_values)
                        if external_factor_cols:
                            features.extend(data[external_factor_cols].iloc[-1].values)

                        next_pred = model.predict([features])[0]
                        next_pred = max(0, next_pred)
                        forecast.append(next_pred)
                        recent_values = recent_values[1:] + [next_pred]

                    predicted = model.predict(X)
                    metrics = method_ForecastingEngine.calculate_metrics(y_target, predicted)

                    print("MLP fallback successful")
                    return np.array(forecast), metrics

            except Exception as e2:
                print(f"MLP fallback also failed: {e2}")

        # Final fallback to linear regression
        print("LSTM and MLP failed, falling back to linear regression")
        return Algorithms.linear_regression_forecast(data, periods)

    @staticmethod

    def xgboost_forecast(data: pd.DataFrame, periods: int, n_estimators_list: list = [50, 100], learning_rate_list: list = [0.05, 0.1, 0.2], max_depth_list: list = [3, 4, 5]) -> tuple:

        """XGBoost-like forecasting with hyperparameter tuning and external factors"""

        y = data['quantity'].values

        dates = pd.to_datetime(data['date'])

        n = len(y)

        external_factor_cols = [col for col in data.columns if col not in ['date', 'quantity', 'period', 'product', 'customer', 'location']]

        if n < 6:

            return Algorithms.linear_regression_forecast(data, periods)

        # Create features and targets

        features = []

        targets = []

        window = min(4, n - 1)

        for i in range(window, n):

            lags = list(y[i-window:i])

            date = dates.iloc[i]

            # FIXED: Remove sequential index, use only cyclic time features

            time_features = [

                date.month / 12.0,  # Normalized month

                date.quarter / 4.0,  # Normalized quarter

                (date.dayofyear % 7) / 7.0,  # Normalized day of week

                (i % 12) / 12.0,  # Cyclic seasonal component

            ]

            recent_mean = np.mean(y[max(0, i-3):i])

            recent_std = np.std(y[max(0, i-3):i]) if i > 3 else 0

            feature_vector = lags + time_features + [recent_mean, recent_std]

            if external_factor_cols:

                feature_vector.extend(data[external_factor_cols].iloc[i].values)

            features.append(feature_vector)

            targets.append(y[i])

        if len(features) < 3:

            return Algorithms.random_forest_forecast(data, periods)

        features = np.array(features)

        targets = np.array(targets)

        # FIXED: Proper train/test split for evaluation

        # Use 80/20 split, respecting time order

        split_idx = int(len(features) * 0.8)

        if split_idx < 1 or len(features) - split_idx < 1:

            # Not enough data for proper split

            split_idx = len(features) - 1

        X_train = features[:split_idx]

        y_train = targets[:split_idx]

        X_test = features[split_idx:]

        y_test = targets[split_idx:]

        best_metrics = None

        best_forecast = None

        best_model = None

        # Hyperparameter tuning

        for n_estimators in n_estimators_list:

            for learning_rate in learning_rate_list:

                for max_depth in max_depth_list:

                    print(f"Running XGBoost with n_estimators={n_estimators}, learning_rate={learning_rate}, max_depth={max_depth}")

                    try:

                        model = GradientBoostingRegressor(

                            n_estimators=n_estimators, 

                            learning_rate=learning_rate, 

                            max_depth=max_depth, 

                            random_state=42

                        )

                        # FIXED: Train only on training data

                        model.fit(X_train, y_train)

                        # FIXED: Evaluate on TEST data (unseen)

                        if len(X_test) > 0:

                            test_predicted = model.predict(X_test)

                            metrics = method_ForecastingEngine.calculate_metrics(y_test, test_predicted)

                        else:

                            # Fallback if test set too small

                            train_predicted = model.predict(X_train)

                            metrics = method_ForecastingEngine.calculate_metrics(y_train, train_predicted)

                            # Penalize for not having proper validation

                            metrics['accuracy'] = max(0, metrics['accuracy'] - 10)

                        print(f"n_estimators={n_estimators}, learning_rate={learning_rate}, max_depth={max_depth}, RMSE={metrics['rmse']:.2f}, MAE={metrics['mae']:.2f}, Accuracy={metrics['accuracy']:.2f}")

                        if best_metrics is None or metrics['rmse'] < best_metrics['rmse']:

                            best_metrics = metrics

                            best_model = model

                    except Exception as e:

                        print(f"Error running XGBoost with params: {e}")

                        continue

        if best_model is None:

            return Algorithms.linear_regression_forecast(data, periods)

        # FIXED: Retrain on ALL data for final forecast (standard practice)

        best_model.fit(features, targets)

        # Generate future forecast

        forecast = []

        recent_values = list(y[-window:])

        last_date = dates.iloc[-1]

        for i in range(periods):

            next_date = last_date + pd.DateOffset(months=i+1)

            # FIXED: Use same normalized time features

            time_features = [

                next_date.month / 12.0,

                next_date.quarter / 4.0,

                (next_date.dayofyear % 7) / 7.0,

                ((n + i) % 12) / 12.0,

            ]

            recent_mean = np.mean(recent_values[-3:])

            recent_std = np.std(recent_values[-3:]) if len(recent_values) > 1 else 0

            feature_vector = recent_values + time_features + [recent_mean, recent_std]

            if external_factor_cols:

                last_factors = data[external_factor_cols].iloc[-1].values

                feature_vector = list(feature_vector) + list(last_factors)

            next_pred = best_model.predict([feature_vector])[0]

            next_pred = max(0, next_pred)

            forecast.append(next_pred)

            recent_values = recent_values[1:] + [next_pred]

        return np.array(forecast), best_metrics
    

    @staticmethod
    def svr_forecast(data: pd.DataFrame, periods: int, C_list: list = [1, 10, 100], epsilon_list: list = [0.1, 0.2]) -> tuple:
        """Support Vector Regression forecasting with hyperparameter tuning and external factors"""
        y = data['quantity'].values
        n = len(y)
        external_factor_cols = [col for col in data.columns if col not in ['date', 'quantity', 'period', 'product', 'customer', 'location']]
        if n < 4:
            return Algorithms.linear_regression_forecast(data, periods)
        window = min(3, n - 1)
        X, y_target = [], []
        for i in range(window, n):
            features = [i] + list(y[i-window:i])
            if external_factor_cols:
                features.extend(data[external_factor_cols].iloc[i].values)
            X.append(features)
            y_target.append(y[i])
        if len(X) < 2:
            return Algorithms.linear_regression_forecast(data, periods)
        X = np.array(X)
        y_target = np.array(y_target)
        X_mean, X_std = np.mean(X, axis=0), np.std(X, axis=0)
        X_std[X_std == 0] = 1
        X_norm = (X - X_mean) / X_std
        param_grid = {'C': C_list, 'epsilon': epsilon_list}
        model = SVR(kernel='rbf', gamma='scale')
        grid_search = GridSearchCV(model, param_grid, cv=3, scoring='neg_mean_squared_error')
        grid_search.fit(X_norm, y_target)
        best_model = grid_search.best_estimator_
        print(f"Best SVR params: {grid_search.best_params_}")
        forecast = []
        recent_values = list(y[-window:])
        # Forecast external factors if needed
        if external_factor_cols:
            future_factors = externalFactor.forecast_external_factors(data, external_factor_cols, periods)

        for i in range(periods):
            features = [n + i] + recent_values
            if external_factor_cols:
                forecasted_factors = [future_factors[col][i] for col in external_factor_cols]
                features.extend(forecasted_factors)
            features_norm = (np.array(features) - X_mean) / X_std
            next_pred = best_model.predict([features_norm])[0]
            next_pred = max(0, next_pred)
            forecast.append(next_pred)
            recent_values = recent_values[1:] + [next_pred]
        predicted = best_model.predict(X_norm)
        metrics = method_ForecastingEngine.calculate_metrics(y_target, predicted)
        return np.array(forecast), metrics

    @staticmethod
    def knn_forecast(data: pd.DataFrame, periods: int, n_neighbors_list: list = [7, 10]) -> tuple:
        """K-Nearest Neighbors forecasting with hyperparameter tuning and external factors"""
        y = data['quantity'].values
        n = len(y)
        external_factor_cols = [col for col in data.columns if col not in ['date', 'quantity', 'period', 'product', 'customer', 'location']]
        if n < 6:
            return Algorithms.linear_regression_forecast(data, periods)
        window = min(4, n - 1)
        X, y_target = [], []
        for i in range(window, n):
            features = list(y[i-window:i])
            if external_factor_cols:
                features.extend(data[external_factor_cols].iloc[i].values)
            X.append(features)
            y_target.append(y[i])
        if len(X) < 3:
            return Algorithms.linear_regression_forecast(data, periods)
        X = np.array(X)
        y_target = np.array(y_target)
        param_grid = {'n_neighbors': n_neighbors_list}
        model = KNeighborsRegressor(weights='distance')
        grid_search = GridSearchCV(model, param_grid, cv=3, scoring='neg_mean_squared_error')
        grid_search.fit(X, y_target)
        best_model = grid_search.best_estimator_
        print(f"Best KNN params: {grid_search.best_params_}")
        forecast = []
        current_window = list(y[-window:])

        # Forecast external factors if needed
        if external_factor_cols:
            future_factors = externalFactor.forecast_external_factors(data, external_factor_cols, periods)

        for i in range(periods):
            features = list(current_window)
            if external_factor_cols:
                forecasted_factors = [future_factors[col][i] for col in external_factor_cols]
                features.extend(forecasted_factors)
            next_pred = best_model.predict([features])[0]
            next_pred = max(0, next_pred)
            forecast.append(next_pred)
            current_window = current_window[1:] + [next_pred]
        predicted = best_model.predict(X)
        metrics = method_ForecastingEngine.calculate_metrics(y_target, predicted)
        return np.array(forecast), metrics

    @staticmethod

    def gaussian_process_forecast(data: pd.DataFrame, periods: int) -> tuple:

        """Improved Gaussian Process Regression forecasting with hyperparameter tuning and scaling"""

        from sklearn.preprocessing import StandardScaler

        from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

        y = data['quantity'].values

        n = len(y)

        if n < 4:

            return Algorithms.linear_regression_forecast(data, periods)

        # Create time features

        X = np.arange(n).reshape(-1, 1)

        # FIXED: Proper train/test split (80/20)

        split_idx = int(n * 0.8)

        if split_idx < 2 or n - split_idx < 1:

            split_idx = n - 1

        X_train = X[:split_idx]

        X_test = X[split_idx:]

        y_train = y[:split_idx]

        y_test = y[split_idx:]

        # Scale features based on training data only

        scaler = StandardScaler()

        X_train_scaled = scaler.fit_transform(X_train)

        X_test_scaled = scaler.transform(X_test)

        try:

            # Define kernel with initial parameters

            kernel = C(1.0, (1e-3, 1e3)) * RBF(1.0, (1e-2, 1e2))

            # Create GP model

            gp = GaussianProcessRegressor(

                kernel=kernel, 

                alpha=1e-6, 

                random_state=42, 

                normalize_y=True

            )

            # FIXED: Use TimeSeriesSplit for cross-validation (respects temporal order)

            tscv = TimeSeriesSplit(n_splits=min(3, len(X_train) // 2))

            # Hyperparameter tuning for kernel parameters

            param_grid = {

                "kernel__k1__constant_value": [0.1, 1, 10],

                "kernel__k2__length_scale": [0.1, 1, 10]

            }

            grid_search = GridSearchCV(

                gp, 

                param_grid, 

                cv=tscv,  # Use time series CV instead of regular CV

                scoring='neg_mean_squared_error'

            )

            # FIXED: Fit only on training data

            grid_search.fit(X_train_scaled, y_train)

            best_model = grid_search.best_estimator_

            # FIXED: Evaluate on TEST data (unseen)

            if len(X_test_scaled) > 0:

                test_predicted, _ = best_model.predict(X_test_scaled, return_std=True)

                metrics = method_ForecastingEngine.calculate_metrics(y_test, test_predicted)

            else:

                # Fallback if test set too small - use training but penalize

                train_predicted, _ = best_model.predict(X_train_scaled, return_std=True)

                metrics = method_ForecastingEngine.calculate_metrics(y_train, train_predicted)

                metrics['accuracy'] = max(0, metrics['accuracy'] - 15)  # Penalty for no proper test

            # FIXED: Retrain on ALL data for final forecast (standard practice)

            X_full_scaled = scaler.fit_transform(X)

            best_model.fit(X_full_scaled, y)

            # Generate future forecast

            future_X = np.arange(n, n + periods).reshape(-1, 1)

            future_X_scaled = scaler.transform(future_X)

            forecast, _ = best_model.predict(future_X_scaled, return_std=True)

            forecast = np.maximum(forecast, 0)

        except Exception as e:

            print(f"Error in Gaussian Process forecasting: {e}")

            return Algorithms.linear_regression_forecast(data, periods)

        return forecast, metrics
 
    @staticmethod
    def neural_network_forecast(data: pd.DataFrame, periods: int, hidden_layer_sizes_list: list = [(10,), (20, 10)], alpha_list: list = [0.001, 0.01]) -> tuple:
        """Multi-layer Perceptron Neural Network forecasting with hyperparameter tuning and external factors"""
        y = data['quantity'].values
        n = len(y)
        external_factor_cols = [col for col in data.columns if col not in ['date', 'quantity', 'period', 'product', 'customer', 'location']]
        if n < 6:
            return Algorithms.linear_regression_forecast(data, periods)
        window = min(5, n - 1)
        X, y_target = [], []
        for i in range(window, n):
            lags = list(y[i-window:i])
            trend = i / n
            seasonal = np.sin(2 * np.pi * i / 12)
            features = lags + [trend, seasonal]
            if external_factor_cols:
                features.extend(data[external_factor_cols].iloc[i].values)
            X.append(features)
            y_target.append(y[i])
        if len(X) < 3:
            return Algorithms.linear_regression_forecast(data, periods)
        X = np.array(X)
        y_target = np.array(y_target)
        param_grid = {'hidden_layer_sizes': hidden_layer_sizes_list, 'alpha': alpha_list}
        model = MLPRegressor(activation='relu', solver='adam', max_iter=1000, random_state=42)
        grid_search = GridSearchCV(model, param_grid, cv=3, scoring='neg_mean_squared_error')
        grid_search.fit(X, y_target)
        best_model = grid_search.best_estimator_
        print(f"Best MLP params: {grid_search.best_params_}")
        forecast = []
        recent_values = list(y[-window:])
        for i in range(periods):
            trend = (n + i) / n
            seasonal = np.sin(2 * np.pi * (n + i) / 12)
            features = recent_values + [trend, seasonal]
            if external_factor_cols:
                features.extend(data[external_factor_cols].iloc[-1].values)
            next_pred = best_model.predict([features])[0]
            next_pred = max(0, next_pred)
            forecast.append(next_pred)
            recent_values = recent_values[1:] + [next_pred]
        predicted = best_model.predict(X)
        metrics = method_ForecastingEngine.calculate_metrics(y_target, predicted)
        return np.array(forecast), metrics

    @staticmethod
    def theta_method_forecast(data: pd.DataFrame, periods: int) -> tuple:
        """Enhanced Theta method with external factors integration"""
        y = data['quantity'].values
        n = len(y)
        external_factor_cols = [col for col in data.columns if col not in ['date', 'quantity', 'period', 'product', 'customer', 'location']]

        if n < 3:
            return Algorithms.linear_regression_forecast(data, periods)

        # Decompose series into two theta lines
        theta1 = 0
        theta2 = 2

        t = np.arange(n)
        mean_y = np.mean(y)
        theta_line1 = mean_y + (y - mean_y) * theta1
        theta_line2 = mean_y + (y - mean_y) * theta2

        if external_factor_cols:
            # Enhanced theta method with external factors
            # Forecast theta_line1 with external factors
            X1 = np.column_stack([t, data[external_factor_cols].values])
            model1 = LinearRegression()
            model1.fit(X1, theta_line1)

            future_external = np.tile(data[external_factor_cols].iloc[-1].values, (periods, 1))
            future_t = np.arange(n, n + periods)
            future_X1 = np.column_stack([future_t, future_external])
            forecast1 = model1.predict(future_X1)

            # Forecast theta_line2 with external factor-adjusted smoothing
            window = min(3, n - 1)
            if window > 0:
                X2, y2_target = [], []
                for i in range(window, n):
                    features = list(theta_line2[i-window:i])  # Historical smoothed values
                    features.extend(data[external_factor_cols].iloc[i].values)
                    X2.append(features)
                    y2_target.append(theta_line2[i])

                if len(X2) > 1:
                    X2 = np.array(X2)
                    y2_target = np.array(y2_target)

                    model2 = LinearRegression()
                    model2.fit(X2, y2_target)

                    # Forecast theta_line2
                    forecast2 = []
                    recent_smoothed = list(theta_line2[-window:])

                    for i in range(periods):
                        features = list(recent_smoothed)
                        features.extend(data[external_factor_cols].iloc[-1].values)

                        next_smoothed = model2.predict([features])[0]
                        forecast2.append(next_smoothed)
                        recent_smoothed = recent_smoothed[1:] + [next_smoothed]

                    forecast2 = np.array(forecast2)
                else:
                    # Fallback to simple smoothing
                    alpha = 0.3
                    smoothed = [theta_line2[0]]
                    for i in range(1, n):
                        smoothed.append(alpha * theta_line2[i] + (1 - alpha) * smoothed[i-1])
                    forecast2 = np.full(periods, smoothed[-1])
            else:
                # Simple smoothing fallback
                alpha = 0.3
                smoothed = [theta_line2[0]]
                for i in range(1, n):
                    smoothed.append(alpha * theta_line2[i] + (1 - alpha) * smoothed[i-1])
                forecast2 = np.full(periods, smoothed[-1])

            # Combine forecasts
            forecast = (forecast1 + forecast2) / 2
            forecast = np.maximum(forecast, 0)

            # Calculate metrics
            fitted1 = model1.predict(X1)
            if len(X2) > 1:
                fitted2_partial = model2.predict(X2)
                fitted2 = np.full(n, np.mean(theta_line2))
                fitted2[window:] = fitted2_partial
            else:
                fitted2 = theta_line2

            fitted = (fitted1 + fitted2) / 2
            metrics = method_ForecastingEngine.calculate_metrics(y, fitted)

            return forecast, metrics

        # Traditional theta method without external factors
        X = t.reshape(-1, 1)
        model = LinearRegression()
        model.fit(X, theta_line1)
        future_t = np.arange(n, n + periods).reshape(-1, 1)
        forecast1 = model.predict(future_t)

        alpha = 0.3
        smoothed = [theta_line2[0]]
        for i in range(1, n):
            smoothed.append(alpha * theta_line2[i] + (1 - alpha) * smoothed[i-1])
        last_smoothed = smoothed[-1]
        forecast2 = np.full(periods, last_smoothed)

        forecast = (forecast1 + forecast2) / 2
        forecast = np.maximum(forecast, 0)

        fitted = (model.predict(X) + smoothed) / 2
        metrics = method_ForecastingEngine.calculate_metrics(y, fitted)

        return forecast, metrics

    @staticmethod
    def croston_forecast(data: pd.DataFrame, periods: int) -> tuple:

        """Enhanced Croston's method with external factors for intermittent demand"""

        y = data['quantity'].values

        n = len(y)

        external_factor_cols = [col for col in data.columns if col not in ['date', 'quantity', 'period', 'product', 'customer', 'location']]
    
        if n < 3:

            return Algorithms.exponential_smoothing_forecast(data, periods)
    
        # Identify non-zero demands

        non_zero_indices = np.where(y > 0)[0]
    
        if len(non_zero_indices) < 2:

            return Algorithms.exponential_smoothing_forecast(data, periods)
    
        if external_factor_cols and len(non_zero_indices) > 3:

            # Enhanced Croston with external factors

            demand_sizes = y[non_zero_indices]

            intervals = np.diff(non_zero_indices)
    
            # Model demand sizes with external factors

            if len(demand_sizes) > 1:

                X_demand, y_demand = [], []

                for i, idx in enumerate(non_zero_indices[1:], 1):

                    features = [demand_sizes[i-1]]  # Previous demand size

                    features.extend(data[external_factor_cols].iloc[idx].values)

                    X_demand.append(features)

                    y_demand.append(demand_sizes[i])
    
                if len(X_demand) > 1:

                    X_demand = np.array(X_demand)

                    y_demand = np.array(y_demand)
    
                    demand_model = LinearRegression()

                    demand_model.fit(X_demand, y_demand)
    
                    # Model intervals with external factors

                    # KEY FIX: Align interval model data with demand model data

                    if len(intervals) > 1:

                        X_interval, y_interval = [], []

                        # Use same indexing as demand model to ensure equal lengths

                        for i in range(len(intervals) - 1):

                            idx = non_zero_indices[i+2]  # Align with demand model indices

                            features = [intervals[i]]  # Previous interval

                            features.extend(data[external_factor_cols].iloc[idx].values)

                            X_interval.append(features)

                            y_interval.append(intervals[i+1])
    
                        if len(X_interval) > 1:

                            X_interval = np.array(X_interval)

                            y_interval = np.array(y_interval)
    
                            interval_model = LinearRegression()

                            interval_model.fit(X_interval, y_interval)
    
                            # Forecast with external factors

                            last_demand = demand_sizes[-1]

                            last_interval = intervals[-1] if len(intervals) > 0 else 1
    
                            forecast = []

                            for i in range(periods):

                                # Predict demand size

                                demand_features = [last_demand]

                                demand_features.extend(data[external_factor_cols].iloc[-1].values)

                                predicted_demand = demand_model.predict([demand_features])[0]

                                predicted_demand = max(0, predicted_demand)
    
                                # Predict interval

                                interval_features = [last_interval]

                                interval_features.extend(data[external_factor_cols].iloc[-1].values)

                                predicted_interval = interval_model.predict([interval_features])[0]

                                predicted_interval = max(1, predicted_interval)
    
                                # Calculate forecast

                                forecast_value = predicted_demand / predicted_interval

                                forecast.append(max(0, forecast_value))
    
                                # Update for next iteration

                                last_demand = predicted_demand

                                last_interval = predicted_interval
    
                            # Calculate metrics

                            predicted_demands = demand_model.predict(X_demand)

                            predicted_intervals = interval_model.predict(X_interval)
    
                            # FIX: Use minimum length to avoid shape mismatch

                            min_len = min(len(predicted_demands), len(predicted_intervals))

                            avg_predicted = np.mean(predicted_demands[:min_len] / predicted_intervals[:min_len])

                            predicted_full = np.full(n, avg_predicted)

                            metrics = method_ForecastingEngine.calculate_metrics(y, predicted_full)
    
                            return np.array(forecast), metrics
    
        # Traditional Croston method without external factors

        intervals = np.diff(non_zero_indices)

        if len(intervals) == 0:

            intervals = [1]
    
        alpha = 0.3
    
        demand_sizes = y[non_zero_indices]

        smoothed_demand = demand_sizes[0]

        for demand in demand_sizes[1:]:

            smoothed_demand = alpha * demand + (1 - alpha) * smoothed_demand
    
        smoothed_interval = intervals[0]

        for interval in intervals[1:]:

            smoothed_interval = alpha * interval + (1 - alpha) * smoothed_interval
    
        forecast_demand = smoothed_demand / smoothed_interval

        forecast = np.full(periods, max(0, forecast_demand))
    
        avg_demand = np.mean(y[y > 0]) if np.any(y > 0) else 0

        predicted = np.full(n, avg_demand / max(1, np.mean(intervals)))

        metrics = method_ForecastingEngine.calculate_metrics(y, predicted)
    
        return forecast, metrics
 


    @staticmethod
    def ses_forecast(data: pd.DataFrame, periods: int) -> tuple:
        """Enhanced Simple Exponential Smoothing with advanced external factors integration"""
        y = data['quantity'].values
        n = len(y)
        external_factor_cols = [col for col in data.columns if col not in ['date', 'quantity', 'period', 'product', 'customer', 'location']]

        if n < 2:
            return np.full(periods, y[0] if len(y) > 0 else 0), {'accuracy': 50.0, 'mae': 0, 'rmse': 0}

        if external_factor_cols and n > 8:
            from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
            from sklearn.preprocessing import StandardScaler
            from sklearn.linear_model import Ridge, Lasso
            
            # Try multiple algorithms and select best
            alphas = [0.1, 0.2, 0.3, 0.5]
            models_to_try = [
                ('gradient_boost', GradientBoostingRegressor(n_estimators=100, max_depth=3, learning_rate=0.1, random_state=42)),
                ('random_forest', RandomForestRegressor(n_estimators=50, max_depth=5, random_state=42)),
                ('ridge', Ridge(alpha=1.0)),
                ('lasso', Lasso(alpha=0.5))
            ]
            
            best_metrics = None
            best_forecast = None
            best_config = None

            for alpha in alphas:
                # Traditional SES for base smoothing
                smoothed = [y[0]]
                for i in range(1, n):
                    smoothed.append(alpha * y[i] + (1 - alpha) * smoothed[i-1])

                # Advanced feature engineering
                window = min(5, n - 4)  # Use more historical data
                if window < 3:
                    continue
                    
                X, y_target = [], []

                for i in range(window, n):
                    features = []
                    
                    # Lag features from smoothed values (multiple lags)
                    for lag in range(1, min(4, i+1)):
                        features.append(smoothed[i-lag])
                    
                    # Lag features from actual values
                    for lag in range(1, min(4, i+1)):
                        features.append(y[i-lag])
                    
                    # Rolling statistics
                    if i >= 3:
                        features.append(np.mean(y[max(0, i-3):i]))  # 3-period moving average
                        features.append(np.std(y[max(0, i-3):i]))   # 3-period std dev
                    else:
                        features.extend([y[i-1], 0])
                    
                    # External factor current values
                    ext_current = data[external_factor_cols].iloc[i].values
                    features.extend(ext_current)
                    
                    # External factor lags
                    if i > 0:
                        ext_lag1 = data[external_factor_cols].iloc[i-1].values
                        features.extend(ext_lag1)
                    else:
                        features.extend(ext_current)
                    
                    # External factor changes (momentum)
                    if i > 0:
                        ext_prev = data[external_factor_cols].iloc[i-1].values
                        ext_change = ext_current - ext_prev
                        features.extend(ext_change)
                    else:
                        features.extend([0] * len(external_factor_cols))
                    
                    # External factor rolling averages
                    if i >= 3:
                        ext_ma = data[external_factor_cols].iloc[max(0, i-3):i].mean().values
                        features.extend(ext_ma)
                    else:
                        features.extend(ext_current)
                    
                    # Interaction features (smoothed * external factors)
                    for ext_val in ext_current:
                        features.append(smoothed[i-1] * ext_val)
                    
                    # Seasonal indicators (if applicable)
                    features.append(np.sin(2 * np.pi * (i % 12) / 12))  # Monthly seasonality
                    features.append(np.cos(2 * np.pi * (i % 12) / 12))
                    
                    X.append(features)
                    y_target.append(y[i])

                if len(X) > max(10, len(features) + 2):  # Need sufficient samples
                    X = np.array(X)
                    y_target = np.array(y_target)
                    
                    # Normalize features for better performance
                    scaler = StandardScaler()
                    X_scaled = scaler.fit_transform(X)

                    # Try different models
                    for model_name, model in models_to_try:
                        try:
                            model.fit(X_scaled, y_target)

                            # Generate forecast
                            forecast = []
                            
                            # Initialize prediction context
                            recent_smoothed = list(smoothed[-3:])
                            recent_actual = list(y[-3:])
                            recent_ext = [data[external_factor_cols].iloc[-i].values for i in range(3, 0, -1)]

                            for step in range(periods):
                                features = []
                                
                                # Lag features from smoothed values
                                for lag in range(min(3, len(recent_smoothed))):
                                    features.append(recent_smoothed[-(lag+1)])
                                while len(features) < 3:
                                    features.append(recent_smoothed[-1])
                                
                                # Lag features from actual values
                                for lag in range(min(3, len(recent_actual))):
                                    features.append(recent_actual[-(lag+1)])
                                while len(features) < 6:
                                    features.append(recent_actual[-1])
                                
                                # Rolling statistics
                                features.append(np.mean(recent_actual[-3:]))
                                features.append(np.std(recent_actual[-3:]))
                                
                                # External factors (use last known values)
                                ext_current = data[external_factor_cols].iloc[-1].values
                                features.extend(ext_current)
                                features.extend(ext_current)  # Lag
                                features.extend([0] * len(external_factor_cols))  # No change assumed
                                
                                # External factor rolling average
                                if len(recent_ext) >= 3:
                                    ext_ma = np.mean([e for e in recent_ext[-3:]], axis=0)
                                    features.extend(ext_ma)
                                else:
                                    features.extend(ext_current)
                                
                                # Interaction features
                                for ext_val in ext_current:
                                    features.append(recent_smoothed[-1] * ext_val)
                                
                                # Seasonal indicators
                                current_period = (n + step) % 12
                                features.append(np.sin(2 * np.pi * current_period / 12))
                                features.append(np.cos(2 * np.pi * current_period / 12))

                                # Scale and predict
                                features_scaled = scaler.transform([features])
                                adjusted_forecast = model.predict(features_scaled)[0]
                                adjusted_forecast = max(0, adjusted_forecast)
                                forecast.append(adjusted_forecast)

                                # Update context for next prediction
                                new_smoothed = alpha * adjusted_forecast + (1 - alpha) * recent_smoothed[-1]
                                recent_smoothed.append(new_smoothed)
                                recent_smoothed = recent_smoothed[-3:]
                                
                                recent_actual.append(adjusted_forecast)
                                recent_actual = recent_actual[-3:]

                            # Calculate metrics
                            predicted = model.predict(X_scaled)
                            predicted = np.maximum(predicted, 0)
                            metrics = method_ForecastingEngine.calculate_metrics(y_target, predicted)

                            if best_metrics is None or metrics['rmse'] < best_metrics['rmse']:
                                best_metrics = metrics
                                best_forecast = forecast
                                best_config = (alpha, model_name)
                        
                        except Exception as e:
                            continue

            if best_forecast is not None:
                return np.array(best_forecast), best_metrics

        # Traditional SES without external factors using statsmodels
        try:
            import warnings
            best_model = None
            best_aic = float('inf')
            best_forecast = None

            configs = [
                {'trend': None, 'seasonal': None, 'seasonal_periods': None},
                {'trend': 'add', 'seasonal': None, 'seasonal_periods': None},
                {'trend': None, 'seasonal': 'add', 'seasonal_periods': 12},
                {'trend': 'add', 'seasonal': 'add', 'seasonal_periods': 12},
                {'trend': None, 'seasonal': 'add', 'seasonal_periods': 4},
                {'trend': 'add', 'seasonal': 'add', 'seasonal_periods': 4},
            ]

            for config in configs:
                try:
                    with warnings.catch_warnings():
                        warnings.filterwarnings("ignore")
                        model = ExponentialSmoothing(
                            y,
                            trend=config['trend'],
                            seasonal=config['seasonal'],
                            seasonal_periods=config['seasonal_periods'],
                            initialization_method="estimated"
                        )
                        fit = model.fit(optimized=True)
                        
                    aic = fit.aic
                    if aic < best_aic:
                        best_aic = aic
                        best_model = fit
                        best_forecast = fit.forecast(periods)
                except Exception:
                    continue

            if best_forecast is not None:
                forecast = np.maximum(best_forecast, 0)
                fitted = best_model.fittedvalues
                metrics = method_ForecastingEngine.calculate_metrics(y, fitted)
                return forecast, metrics
        except:
            pass

        # Simple fallback SES
        alpha = 0.3
        smoothed = [y[0]]
        for i in range(1, n):
            smoothed.append(alpha * y[i] + (1 - alpha) * smoothed[i-1])

        forecast = np.full(periods, smoothed[-1])
        metrics = method_ForecastingEngine.calculate_metrics(y[1:], smoothed[1:])

        return forecast, metrics

    @staticmethod
    def damped_trend_forecast(data: pd.DataFrame, periods: int) -> tuple:
        """Damped trend exponential smoothing"""
        y = data['quantity'].values
        n = len(y)

        if n < 3:
            return Algorithms.exponential_smoothing_forecast(data, periods)

        # Parameters
        alpha, beta, phi = 0.3, 0.1, 0.8  # phi is damping parameter

        # Initialize
        level = y[0]
        trend = y[1] - y[0] if n > 1 else 0

        levels = [level]
        trends = [trend]
        fitted = [level + trend]

        # Apply damped trend smoothing
        for i in range(1, n):
            level = alpha * y[i] + (1 - alpha) * (levels[-1] + phi * trends[-1])
            trend = beta * (level - levels[-1]) + (1 - beta) * phi * trends[-1]

            levels.append(level)
            trends.append(trend)
            fitted.append(level + trend)

        # Forecast with damping
        forecast = []
        for h in range(1, periods + 1):
            damped_trend = trend * sum(phi**i for i in range(1, h + 1))
            forecast_value = level + damped_trend
            forecast.append(max(0, forecast_value))

        # Calculate metrics
        metrics = method_ForecastingEngine.calculate_metrics(y[1:], fitted[1:])

        return np.array(forecast), metrics

    @staticmethod
    def naive_seasonal_forecast(data: pd.DataFrame, periods: int) -> tuple:
        """Naive seasonal forecasting"""
        y = data['quantity'].values
        n = len(y)

        if n < 2:
            return np.full(periods, y[0] if len(y) > 0 else 0), {'accuracy': 50.0, 'mae': 0, 'rmse': 0}

        # Determine season length
        season_length = min(12, n)

        # Forecast by repeating seasonal pattern
        forecast = []
        for i in range(periods):
            seasonal_index = (n + i) % season_length
            if seasonal_index < n:
                forecast.append(y[-(season_length - seasonal_index)])
            else:
                forecast.append(y[-1])

        # Calculate metrics using naive forecast on historical data
        if n > season_length:
            predicted = []
            for i in range(season_length, n):
                predicted.append(y[i - season_length])
            actual = y[season_length:]
            metrics = method_ForecastingEngine.calculate_metrics(actual, predicted)
        else:
            metrics = {'accuracy': 60.0, 'mae': np.std(y), 'rmse': np.std(y)}

        return np.array(forecast), metrics

    @staticmethod
    def drift_method_forecast(data: pd.DataFrame, periods: int) -> tuple:
        """Improved Drift method forecasting with linear regression trend"""
        y = data['quantity'].values
        n = len(y)

        if n < 2:
            return np.full(periods, y[0] if len(y) > 0 else 0), {'accuracy': 50.0, 'mae': 0, 'rmse': 0}

        # Use linear regression to estimate trend and intercept
        X = np.arange(n).reshape(-1, 1)
        model = LinearRegression()
        model.fit(X, y)

        # Forecast
        future_X = np.arange(n, n + periods).reshape(-1, 1)
        forecast = model.predict(future_X)
        forecast = np.maximum(forecast, 0)

        # Calculate metrics on training data
        predicted = model.predict(X)
        metrics = method_ForecastingEngine.calculate_metrics(y, predicted)

        return forecast, metrics
