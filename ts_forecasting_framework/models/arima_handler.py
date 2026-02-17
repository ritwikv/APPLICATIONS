"""
ARIMA Model Handler
==================

Implementation of ARIMA (AutoRegressive Integrated Moving Average) model handler
for univariate time series forecasting.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, List, Tuple
from datetime import datetime
import warnings
import logging

from ..core.base_model import BaseTimeSeriesModel
from ..utils.logger import ModelLogger, get_logger

# Suppress statsmodels warnings
warnings.filterwarnings('ignore')

try:
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.stattools import adfuller
    from statsmodels.stats.diagnostic import acorr_ljungbox
    from pmdarima import auto_arima
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False

logger = get_logger(__name__)


class ARIMAHandler(BaseTimeSeriesModel):
    """
    ARIMA model handler for univariate time series forecasting.
    
    This class implements the ARIMA model specifically for Call Volume forecasting
    with automatic parameter selection and comprehensive validation.
    """
    
    def __init__(self, model_id: str, config: Dict[str, Any]):
        """
        Initialize ARIMA model handler.
        
        Args:
            model_id: Unique identifier for the model
            config: Configuration dictionary containing ARIMA parameters
        """
        super().__init__(model_id, config)
        
        if not STATSMODELS_AVAILABLE:
            raise ImportError("statsmodels and pmdarima are required for ARIMA models")
            
        self.model_logger = ModelLogger(logger, model_id, 'ARIMA')
        self.fitted_model = None
        self.order = None
        self.seasonal_order = None
        self.training_data = None
        self.residuals = None
        
    def fit(self, data: pd.DataFrame, target_column: str, 
            exog_columns: Optional[List[str]] = None) -> None:
        """
        Train the ARIMA model.
        
        Args:
            data: Training data with datetime index
            target_column: Name of the target variable column
            exog_columns: Not used for ARIMA (univariate model)
        """
        start_time = datetime.now()
        self.model_logger.log_training_start(data.shape)
        
        # Validate data
        is_valid, issues = self.validate_data(data, target_column)
        if not is_valid:
            raise ValueError(f"Data validation failed: {', '.join(issues)}")
            
        # Extract target series
        target_series = data[target_column].copy()
        self.training_data = target_series
        
        # Check for stationarity
        stationarity_result = self._check_stationarity(target_series)
        self.model_logger.info(f"Stationarity test result: {stationarity_result}")
        
        try:
            if self.config.get('auto_arima', True):
                # Use auto_arima for automatic parameter selection
                self.fitted_model = auto_arima(
                    target_series,
                    seasonal=self.config.get('seasonal', True),
                    stepwise=self.config.get('stepwise', True),
                    suppress_warnings=self.config.get('suppress_warnings', True),
                    max_p=self.config.get('max_p', 5),
                    max_q=self.config.get('max_q', 5),
                    max_P=self.config.get('max_P', 2),
                    max_Q=self.config.get('max_Q', 2),
                    max_d=self.config.get('max_d', 2),
                    max_D=self.config.get('max_D', 1),
                    m=12,  # Monthly seasonality
                    error_action='ignore',
                    trace=False
                )
                
                self.order = self.fitted_model.order
                self.seasonal_order = self.fitted_model.seasonal_order
                
            else:
                # Use manual ARIMA parameters
                order = self.config.get('order', (1, 1, 1))
                seasonal_order = self.config.get('seasonal_order', (1, 1, 1, 12))
                
                self.fitted_model = ARIMA(
                    target_series,
                    order=order,
                    seasonal_order=seasonal_order
                ).fit()
                
                self.order = order
                self.seasonal_order = seasonal_order
                
            # Store residuals for diagnostics
            self.residuals = self.fitted_model.resid
            
            # Calculate training metrics
            fitted_values = self.fitted_model.fittedvalues
            training_metrics = self._calculate_metrics(target_series, fitted_values)
            
            # Update model status
            self.is_trained = True
            self.last_training_date = datetime.now()
            self.update_performance_metrics(training_metrics)
            
            # Log training completion
            duration = (datetime.now() - start_time).total_seconds()
            self.model_logger.log_training_complete(duration, training_metrics)
            
            # Log model parameters
            self.model_logger.info(f"ARIMA order: {self.order}, seasonal_order: {self.seasonal_order}")
            
            # Perform residual diagnostics
            self._perform_residual_diagnostics()
            
        except Exception as e:
            self.model_logger.error(f"Training failed: {str(e)}")
            raise
            
    def predict(self, steps: int, exog_data: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Generate forecasts for the specified number of steps.
        
        Args:
            steps: Number of periods to forecast
            exog_data: Not used for ARIMA (univariate model)
            
        Returns:
            DataFrame with forecasted values and confidence intervals
        """
        if not self.is_trained or self.fitted_model is None:
            raise ValueError("Model must be trained before making predictions")
            
        try:
            # Generate forecast
            forecast_result = self.fitted_model.forecast(steps=steps, alpha=0.05)
            
            if hasattr(forecast_result, 'predicted_mean'):
                # statsmodels >= 0.12
                forecast_values = forecast_result.predicted_mean
                conf_int = forecast_result.conf_int()
            else:
                # Older statsmodels or pmdarima
                forecast_values = forecast_result
                conf_int = None
                
            # Create forecast index
            last_date = self.training_data.index[-1]
            forecast_index = pd.date_range(
                start=last_date + pd.DateOffset(months=1),
                periods=steps,
                freq='M'
            )
            
            # Create forecast DataFrame
            forecast_df = pd.DataFrame({
                'forecast': forecast_values,
                'lower_ci': conf_int.iloc[:, 0] if conf_int is not None else np.nan,
                'upper_ci': conf_int.iloc[:, 1] if conf_int is not None else np.nan
            }, index=forecast_index)
            
            self.model_logger.log_prediction(steps, forecast_df.shape)
            
            return forecast_df
            
        except Exception as e:
            self.model_logger.error(f"Prediction failed: {str(e)}")
            raise
            
    def evaluate(self, actual_data: pd.DataFrame, 
                 predicted_data: pd.DataFrame) -> Dict[str, float]:
        """
        Evaluate model performance against actual data.
        
        Args:
            actual_data: Actual observed values
            predicted_data: Model predictions
            
        Returns:
            Dictionary of performance metrics
        """
        try:
            # Align data by index
            aligned_data = pd.concat([actual_data, predicted_data], axis=1, join='inner')
            
            if aligned_data.empty:
                raise ValueError("No overlapping dates between actual and predicted data")
                
            actual_values = aligned_data.iloc[:, 0]
            predicted_values = aligned_data.iloc[:, 1]
            
            # Calculate metrics
            metrics = self._calculate_metrics(actual_values, predicted_values)
            
            # Update performance metrics
            self.update_performance_metrics(metrics)
            
            return metrics
            
        except Exception as e:
            self.model_logger.error(f"Evaluation failed: {str(e)}")
            raise
            
    def _calculate_metrics(self, actual: pd.Series, predicted: pd.Series) -> Dict[str, float]:
        """
        Calculate performance metrics.
        
        Args:
            actual: Actual values
            predicted: Predicted values
            
        Returns:
            Dictionary of metrics
        """
        # Remove any NaN values
        mask = ~(np.isnan(actual) | np.isnan(predicted))
        actual_clean = actual[mask]
        predicted_clean = predicted[mask]
        
        if len(actual_clean) == 0:
            return {'error': 'No valid data points for metric calculation'}
            
        # Calculate metrics
        mae = np.mean(np.abs(actual_clean - predicted_clean))
        mse = np.mean((actual_clean - predicted_clean) ** 2)
        rmse = np.sqrt(mse)
        
        # MAPE (handle zero values)
        mape_values = np.abs((actual_clean - predicted_clean) / actual_clean)
        mape_values = mape_values[np.isfinite(mape_values)]
        mape = np.mean(mape_values) * 100 if len(mape_values) > 0 else np.inf
        
        # MASE (Mean Absolute Scaled Error)
        if len(actual_clean) > 1:
            naive_forecast_error = np.mean(np.abs(np.diff(actual_clean)))
            mase = mae / naive_forecast_error if naive_forecast_error > 0 else np.inf
        else:
            mase = np.inf
            
        return {
            'mae': float(mae),
            'mse': float(mse),
            'rmse': float(rmse),
            'mape': float(mape),
            'mase': float(mase)
        }
        
    def _check_stationarity(self, series: pd.Series) -> Dict[str, Any]:
        """
        Check stationarity of the time series using Augmented Dickey-Fuller test.
        
        Args:
            series: Time series to test
            
        Returns:
            Dictionary with stationarity test results
        """
        try:
            adf_result = adfuller(series.dropna())
            
            return {
                'adf_statistic': adf_result[0],
                'p_value': adf_result[1],
                'critical_values': adf_result[4],
                'is_stationary': adf_result[1] < 0.05
            }
        except Exception as e:
            self.model_logger.warning(f"Stationarity test failed: {str(e)}")
            return {'error': str(e)}
            
    def _perform_residual_diagnostics(self) -> Dict[str, Any]:
        """
        Perform residual diagnostics on the fitted model.
        
        Returns:
            Dictionary with diagnostic results
        """
        if self.residuals is None:
            return {'error': 'No residuals available'}
            
        try:
            diagnostics = {}
            
            # Ljung-Box test for autocorrelation in residuals
            lb_result = acorr_ljungbox(self.residuals, lags=10, return_df=True)
            diagnostics['ljung_box'] = {
                'statistic': lb_result['lb_stat'].iloc[-1],
                'p_value': lb_result['lb_pvalue'].iloc[-1],
                'no_autocorrelation': lb_result['lb_pvalue'].iloc[-1] > 0.05
            }
            
            # Basic residual statistics
            diagnostics['residual_stats'] = {
                'mean': float(self.residuals.mean()),
                'std': float(self.residuals.std()),
                'skewness': float(self.residuals.skew()),
                'kurtosis': float(self.residuals.kurtosis())
            }
            
            self.model_logger.info(f"Residual diagnostics completed: {diagnostics}")
            
            return diagnostics
            
        except Exception as e:
            self.model_logger.warning(f"Residual diagnostics failed: {str(e)}")
            return {'error': str(e)}
            
    def get_model_summary(self) -> str:
        """
        Get a summary of the fitted model.
        
        Returns:
            String representation of model summary
        """
        if not self.is_trained or self.fitted_model is None:
            return "Model not trained"
            
        try:
            return str(self.fitted_model.summary())
        except Exception as e:
            return f"Summary not available: {str(e)}"
            
    def get_feature_importance(self) -> Dict[str, float]:
        """
        Get feature importance (not applicable for ARIMA).
        
        Returns:
            Empty dictionary (ARIMA is univariate)
        """
        return {}  # ARIMA doesn't have feature importance
        
    def detect_anomalies(self, threshold: float = 3.0) -> pd.DataFrame:
        """
        Detect anomalies in the training data using residuals.
        
        Args:
            threshold: Number of standard deviations for anomaly detection
            
        Returns:
            DataFrame with anomaly information
        """
        if self.residuals is None:
            return pd.DataFrame()
            
        try:
            residual_std = self.residuals.std()
            anomaly_threshold = threshold * residual_std
            
            anomalies = pd.DataFrame({
                'date': self.training_data.index,
                'value': self.training_data.values,
                'residual': self.residuals.values,
                'is_anomaly': np.abs(self.residuals.values) > anomaly_threshold,
                'anomaly_score': np.abs(self.residuals.values) / residual_std
            })
            
            return anomalies[anomalies['is_anomaly']]
            
        except Exception as e:
            self.model_logger.error(f"Anomaly detection failed: {str(e)}")
            return pd.DataFrame()
