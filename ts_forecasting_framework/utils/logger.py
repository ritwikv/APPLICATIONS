"""
Logging Utilities
=================

Centralized logging configuration and utilities for the framework.
"""

import logging
import logging.handlers
import os
from pathlib import Path
from typing import Optional
from datetime import datetime


def setup_logger(
    name: str = 'ts_forecasting_framework',
    log_level: str = 'INFO',
    log_file: Optional[str] = None,
    log_dir: str = './logs',
    max_file_size: int = 10 * 1024 * 1024,  # 10MB
    backup_count: int = 5
) -> logging.Logger:
    """
    Set up a logger with both console and file handlers.
    
    Args:
        name: Logger name
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Log file name (if None, uses name + timestamp)
        log_dir: Directory for log files
        max_file_size: Maximum size of log file before rotation
        backup_count: Number of backup files to keep
        
    Returns:
        Configured logger instance
    """
    # Create logger
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, log_level.upper()))
    
    # Clear existing handlers to avoid duplicates
    logger.handlers.clear()
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, log_level.upper()))
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (if log_dir is provided)
    if log_dir:
        # Create log directory if it doesn't exist
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)
        
        # Generate log file name if not provided
        if log_file is None:
            timestamp = datetime.now().strftime('%Y%m%d')
            log_file = f"{name}_{timestamp}.log"
            
        log_file_path = log_path / log_file
        
        # Rotating file handler
        file_handler = logging.handlers.RotatingFileHandler(
            log_file_path,
            maxBytes=max_file_size,
            backupCount=backup_count
        )
        file_handler.setLevel(getattr(logging, log_level.upper()))
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        
        logger.info(f"Logging to file: {log_file_path}")
    
    return logger


def get_logger(name: str) -> logging.Logger:
    """
    Get an existing logger or create a new one with default settings.
    
    Args:
        name: Logger name
        
    Returns:
        Logger instance
    """
    logger = logging.getLogger(name)
    
    # If logger has no handlers, set it up with defaults
    if not logger.handlers:
        return setup_logger(name)
        
    return logger


class ContextualLogger:
    """
    Logger wrapper that adds contextual information to log messages.
    """
    
    def __init__(self, logger: logging.Logger, context: dict):
        """
        Initialize contextual logger.
        
        Args:
            logger: Base logger instance
            context: Context information to add to messages
        """
        self.logger = logger
        self.context = context
        
    def _format_message(self, message: str) -> str:
        """Format message with context information."""
        context_str = " | ".join([f"{k}={v}" for k, v in self.context.items()])
        return f"[{context_str}] {message}"
    
    def debug(self, message: str, *args, **kwargs):
        """Log debug message with context."""
        self.logger.debug(self._format_message(message), *args, **kwargs)
        
    def info(self, message: str, *args, **kwargs):
        """Log info message with context."""
        self.logger.info(self._format_message(message), *args, **kwargs)
        
    def warning(self, message: str, *args, **kwargs):
        """Log warning message with context."""
        self.logger.warning(self._format_message(message), *args, **kwargs)
        
    def error(self, message: str, *args, **kwargs):
        """Log error message with context."""
        self.logger.error(self._format_message(message), *args, **kwargs)
        
    def critical(self, message: str, *args, **kwargs):
        """Log critical message with context."""
        self.logger.critical(self._format_message(message), *args, **kwargs)
        
    def exception(self, message: str, *args, **kwargs):
        """Log exception message with context."""
        self.logger.exception(self._format_message(message), *args, **kwargs)


class ModelLogger(ContextualLogger):
    """
    Specialized logger for model operations.
    """
    
    def __init__(self, logger: logging.Logger, model_id: str, model_type: str):
        """
        Initialize model logger.
        
        Args:
            logger: Base logger instance
            model_id: Model identifier
            model_type: Type of model (ARIMA, SARIMAX, etc.)
        """
        context = {
            'model_id': model_id,
            'model_type': model_type
        }
        super().__init__(logger, context)
        
    def log_training_start(self, data_shape: tuple):
        """Log training start."""
        self.info(f"Training started with data shape: {data_shape}")
        
    def log_training_complete(self, duration: float, metrics: dict):
        """Log training completion."""
        metrics_str = ", ".join([f"{k}={v:.4f}" for k, v in metrics.items()])
        self.info(f"Training completed in {duration:.2f}s | Metrics: {metrics_str}")
        
    def log_prediction(self, steps: int, prediction_shape: tuple):
        """Log prediction generation."""
        self.info(f"Generated {steps} step forecast with shape: {prediction_shape}")
        
    def log_performance_degradation(self, metric: str, current: float, threshold: float):
        """Log performance degradation."""
        self.warning(f"Performance degradation detected: {metric}={current:.4f} > threshold={threshold:.4f}")


class MonitorLogger(ContextualLogger):
    """
    Specialized logger for monitoring operations.
    """
    
    def __init__(self, logger: logging.Logger, monitor_id: str, monitor_type: str):
        """
        Initialize monitor logger.
        
        Args:
            logger: Base logger instance
            monitor_id: Monitor identifier
            monitor_type: Type of monitor
        """
        context = {
            'monitor_id': monitor_id,
            'monitor_type': monitor_type
        }
        super().__init__(logger, context)
        
    def log_monitoring_start(self):
        """Log monitoring start."""
        self.info("Monitoring cycle started")
        
    def log_monitoring_complete(self, duration: float, alerts_count: int):
        """Log monitoring completion."""
        self.info(f"Monitoring completed in {duration:.2f}s | Alerts generated: {alerts_count}")
        
    def log_alert_generated(self, alert_type: str, severity: str):
        """Log alert generation."""
        self.warning(f"Alert generated: {alert_type} (severity: {severity})")


# Global logger instance
_global_logger = None


def get_global_logger() -> logging.Logger:
    """
    Get the global framework logger.
    
    Returns:
        Global logger instance
    """
    global _global_logger
    if _global_logger is None:
        _global_logger = setup_logger()
    return _global_logger
