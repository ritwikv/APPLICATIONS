"""
Base Time Series Model Class
============================

Abstract base class for all time series models in the framework.
Provides common interface for ARIMA, SARIMAX, and other time series models.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Tuple, List
import pandas as pd
import numpy as np
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class BaseTimeSeriesModel(ABC):
    """
    Abstract base class for time series models.
    
    This class defines the common interface that all time series models
    (ARIMA, SARIMAX, etc.) must implement for consistent integration
    with the monitoring and scenario handling framework.
    """
    
    def __init__(self, model_id: str, config: Dict[str, Any]):
        """
        Initialize the base time series model.
        
        Args:
            model_id: Unique identifier for the model
            config: Configuration dictionary containing model parameters
        """
        self.model_id = model_id
        self.config = config
        self.model = None
        self.is_trained = False
        self.last_training_date = None
        self.performance_metrics = {}
        self.metadata = {
            'created_at': datetime.now(),
            'model_type': self.__class__.__name__,
            'version': '1.0.0'
        }
        
    @abstractmethod
    def fit(self, data: pd.DataFrame, target_column: str, 
            exog_columns: Optional[List[str]] = None) -> None:
        """
        Train the time series model.
        
        Args:
            data: Training data with datetime index
            target_column: Name of the target variable column
            exog_columns: List of exogenous variable columns (for multivariate models)
        """
        pass
    
    @abstractmethod
    def predict(self, steps: int, exog_data: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Generate forecasts for the specified number of steps.
        
        Args:
            steps: Number of periods to forecast
            exog_data: Exogenous data for multivariate models
            
        Returns:
            DataFrame with forecasted values and confidence intervals
        """
        pass
    
    @abstractmethod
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
        pass
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get comprehensive model information.
        
        Returns:
            Dictionary containing model metadata and status
        """
        return {
            'model_id': self.model_id,
            'model_type': self.__class__.__name__,
            'is_trained': self.is_trained,
            'last_training_date': self.last_training_date,
            'performance_metrics': self.performance_metrics,
            'config': self.config,
            'metadata': self.metadata
        }
    
    def save_model(self, filepath: str) -> None:
        """
        Save the trained model to disk.
        
        Args:
            filepath: Path where to save the model
        """
        import pickle
        
        model_data = {
            'model': self.model,
            'model_id': self.model_id,
            'config': self.config,
            'is_trained': self.is_trained,
            'last_training_date': self.last_training_date,
            'performance_metrics': self.performance_metrics,
            'metadata': self.metadata
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
            
        logger.info(f"Model {self.model_id} saved to {filepath}")
    
    def load_model(self, filepath: str) -> None:
        """
        Load a trained model from disk.
        
        Args:
            filepath: Path to the saved model file
        """
        import pickle
        
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
            
        self.model = model_data['model']
        self.model_id = model_data['model_id']
        self.config = model_data['config']
        self.is_trained = model_data['is_trained']
        self.last_training_date = model_data['last_training_date']
        self.performance_metrics = model_data['performance_metrics']
        self.metadata = model_data['metadata']
        
        logger.info(f"Model {self.model_id} loaded from {filepath}")
    
    def update_performance_metrics(self, metrics: Dict[str, float]) -> None:
        """
        Update the model's performance metrics.
        
        Args:
            metrics: Dictionary of performance metrics
        """
        self.performance_metrics.update(metrics)
        self.performance_metrics['last_updated'] = datetime.now()
        
    def needs_retraining(self, performance_threshold: Dict[str, float]) -> bool:
        """
        Check if the model needs retraining based on performance thresholds.
        
        Args:
            performance_threshold: Dictionary of metric thresholds
            
        Returns:
            True if retraining is needed, False otherwise
        """
        if not self.performance_metrics:
            return True
            
        for metric, threshold in performance_threshold.items():
            if metric in self.performance_metrics:
                current_value = self.performance_metrics[metric]
                # Assume lower values are better for error metrics
                if current_value > threshold:
                    logger.warning(f"Model {self.model_id} performance degraded: "
                                 f"{metric}={current_value} > threshold={threshold}")
                    return True
                    
        return False
    
    def validate_data(self, data: pd.DataFrame, target_column: str) -> Tuple[bool, List[str]]:
        """
        Validate input data for training or prediction.
        
        Args:
            data: Input data to validate
            target_column: Name of the target column
            
        Returns:
            Tuple of (is_valid, list_of_issues)
        """
        issues = []
        
        # Check if data is not empty
        if data.empty:
            issues.append("Data is empty")
            
        # Check if target column exists
        if target_column not in data.columns:
            issues.append(f"Target column '{target_column}' not found in data")
            
        # Check for datetime index
        if not isinstance(data.index, pd.DatetimeIndex):
            issues.append("Data must have a datetime index")
            
        # Check for missing values in target column
        if target_column in data.columns and data[target_column].isnull().any():
            issues.append(f"Target column '{target_column}' contains missing values")
            
        # Check for sufficient data points
        if len(data) < 24:  # At least 2 years of monthly data
            issues.append("Insufficient data points (minimum 24 months required)")
            
        return len(issues) == 0, issues
