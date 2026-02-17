"""
Time Series Forecasting Framework for Call Volume Prediction
===========================================================

A comprehensive framework for maintaining accuracy in Time Series Forecasting models
(ARIMA, SARIMAX) for Call Volume forecasting in Citi Contact centres.

Key Features:
- Support for both univariate (ARIMA) and multivariate (SARIMAX) models
- Monthly performance monitoring and alerting
- Scenario-based handling of data changes
- Production model integration
- Automated retraining and adaptation

Author: Codegen AI
Version: 1.0.0
"""

__version__ = "1.0.0"
__author__ = "Codegen AI"

from .core.config_manager import ConfigManager
from .core.base_model import BaseTimeSeriesModel
from .core.base_monitor import BaseMonitor

# Main framework components
from .data.data_manager import DataManager
from .models.model_registry import ModelRegistry
from .monitoring.performance_monitor import PerformanceMonitor
from .scenarios.scenario_handler import ScenarioHandler
from .alerts.alert_manager import AlertManager
from .integration.workflow_orchestrator import WorkflowOrchestrator

__all__ = [
    'ConfigManager',
    'BaseTimeSeriesModel',
    'BaseMonitor',
    'DataManager',
    'ModelRegistry',
    'PerformanceMonitor',
    'ScenarioHandler',
    'AlertManager',
    'WorkflowOrchestrator'
]
