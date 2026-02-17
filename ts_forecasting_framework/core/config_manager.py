"""
Configuration Manager
====================

Centralized configuration management for the Time Series Forecasting Framework.
Handles loading, validation, and management of configuration files.
"""

import yaml
import json
import os
from typing import Dict, Any, Optional, List
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class ConfigManager:
    """
    Centralized configuration manager for the framework.
    
    Handles loading configuration from YAML/JSON files, environment variables,
    and provides validation and default value management.
    """
    
    def __init__(self, config_path: Optional[str] = None, environment: str = 'development'):
        """
        Initialize the configuration manager.
        
        Args:
            config_path: Path to the configuration file
            environment: Environment name (development, production, etc.)
        """
        self.environment = environment
        self.config_path = config_path
        self.config = {}
        self.defaults = self._get_default_config()
        
        if config_path:
            self.load_config(config_path)
        else:
            self.config = self.defaults.copy()
            
    def _get_default_config(self) -> Dict[str, Any]:
        """
        Get default configuration values.
        
        Returns:
            Dictionary containing default configuration
        """
        return {
            'framework': {
                'name': 'Time Series Forecasting Framework',
                'version': '1.0.0',
                'log_level': 'INFO'
            },
            'data': {
                'frequency': 'M',  # Monthly data
                'min_training_periods': 24,  # Minimum 2 years
                'validation_split': 0.2,
                'data_quality_checks': True
            },
            'models': {
                'arima': {
                    'auto_arima': True,
                    'seasonal': True,
                    'stepwise': True,
                    'suppress_warnings': True,
                    'max_p': 5,
                    'max_q': 5,
                    'max_P': 2,
                    'max_Q': 2,
                    'max_d': 2,
                    'max_D': 1
                },
                'sarimax': {
                    'order': [1, 1, 1],
                    'seasonal_order': [1, 1, 1, 12],
                    'trend': 'c',
                    'enforce_stationarity': False,
                    'enforce_invertibility': False
                }
            },
            'monitoring': {
                'frequency': 'monthly',
                'performance_metrics': ['mape', 'rmse', 'mae', 'mase'],
                'performance_thresholds': {
                    'mape': 15.0,  # 15% MAPE threshold
                    'rmse': 1000.0,
                    'mae': 500.0,
                    'mase': 1.5
                },
                'data_drift_threshold': 0.1,
                'concept_drift_threshold': 0.15,
                'retraining_threshold': 0.2
            },
            'alerts': {
                'enabled': True,
                'email_notifications': True,
                'dashboard_alerts': True,
                'alert_levels': ['warning', 'critical'],
                'escalation_delay_hours': 24
            },
            'scenarios': {
                'known_impact_adjustment': True,
                'unknown_impact_detection': True,
                'automatic_adaptation': False,  # Require manual approval
                'scenario_templates': []
            },
            'integration': {
                'model_registry_path': './models',
                'data_storage_path': './data',
                'logs_path': './logs',
                'backup_enabled': True,
                'backup_frequency': 'weekly'
            }
        }
    
    def load_config(self, config_path: str) -> None:
        """
        Load configuration from a file.
        
        Args:
            config_path: Path to the configuration file
        """
        try:
            config_file = Path(config_path)
            
            if not config_file.exists():
                logger.warning(f"Configuration file {config_path} not found. Using defaults.")
                self.config = self.defaults.copy()
                return
                
            with open(config_file, 'r') as f:
                if config_file.suffix.lower() in ['.yaml', '.yml']:
                    file_config = yaml.safe_load(f)
                elif config_file.suffix.lower() == '.json':
                    file_config = json.load(f)
                else:
                    raise ValueError(f"Unsupported configuration file format: {config_file.suffix}")
                    
            # Merge with defaults
            self.config = self._merge_configs(self.defaults, file_config)
            self.config_path = config_path
            
            logger.info(f"Configuration loaded from {config_path}")
            
        except Exception as e:
            logger.error(f"Error loading configuration from {config_path}: {e}")
            logger.info("Using default configuration")
            self.config = self.defaults.copy()
    
    def _merge_configs(self, default: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
        """
        Recursively merge configuration dictionaries.
        
        Args:
            default: Default configuration
            override: Override configuration
            
        Returns:
            Merged configuration dictionary
        """
        merged = default.copy()
        
        for key, value in override.items():
            if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
                merged[key] = self._merge_configs(merged[key], value)
            else:
                merged[key] = value
                
        return merged
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get a configuration value using dot notation.
        
        Args:
            key: Configuration key (e.g., 'models.arima.max_p')
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        keys = key.split('.')
        value = self.config
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    def set(self, key: str, value: Any) -> None:
        """
        Set a configuration value using dot notation.
        
        Args:
            key: Configuration key (e.g., 'models.arima.max_p')
            value: Value to set
        """
        keys = key.split('.')
        config = self.config
        
        # Navigate to the parent dictionary
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
            
        # Set the value
        config[keys[-1]] = value
        logger.debug(f"Configuration updated: {key} = {value}")
    
    def validate_config(self) -> List[str]:
        """
        Validate the current configuration.
        
        Returns:
            List of validation errors
        """
        errors = []
        
        # Validate required sections
        required_sections = ['framework', 'data', 'models', 'monitoring', 'alerts']
        for section in required_sections:
            if section not in self.config:
                errors.append(f"Missing required configuration section: {section}")
        
        # Validate data configuration
        if 'data' in self.config:
            data_config = self.config['data']
            if data_config.get('min_training_periods', 0) < 12:
                errors.append("Minimum training periods should be at least 12 months")
                
        # Validate monitoring thresholds
        if 'monitoring' in self.config:
            monitoring_config = self.config['monitoring']
            thresholds = monitoring_config.get('performance_thresholds', {})
            
            if 'mape' in thresholds and (thresholds['mape'] <= 0 or thresholds['mape'] > 100):
                errors.append("MAPE threshold should be between 0 and 100")
                
        # Validate model configurations
        if 'models' in self.config:
            models_config = self.config['models']
            
            if 'arima' in models_config:
                arima_config = models_config['arima']
                for param in ['max_p', 'max_q', 'max_P', 'max_Q']:
                    if param in arima_config and arima_config[param] < 0:
                        errors.append(f"ARIMA parameter {param} should be non-negative")
        
        return errors
    
    def save_config(self, output_path: str) -> None:
        """
        Save the current configuration to a file.
        
        Args:
            output_path: Path where to save the configuration
        """
        try:
            output_file = Path(output_path)
            output_file.parent.mkdir(parents=True, exist_ok=True)
            
            with open(output_file, 'w') as f:
                if output_file.suffix.lower() in ['.yaml', '.yml']:
                    yaml.dump(self.config, f, default_flow_style=False, indent=2)
                elif output_file.suffix.lower() == '.json':
                    json.dump(self.config, f, indent=2)
                else:
                    raise ValueError(f"Unsupported output format: {output_file.suffix}")
                    
            logger.info(f"Configuration saved to {output_path}")
            
        except Exception as e:
            logger.error(f"Error saving configuration to {output_path}: {e}")
            raise
    
    def get_environment_config(self) -> Dict[str, Any]:
        """
        Get environment-specific configuration.
        
        Returns:
            Environment-specific configuration dictionary
        """
        env_config = self.config.copy()
        
        # Override with environment variables if they exist
        env_overrides = {
            'LOG_LEVEL': 'framework.log_level',
            'DATA_PATH': 'integration.data_storage_path',
            'MODEL_PATH': 'integration.model_registry_path',
            'ALERT_EMAIL': 'alerts.email_notifications'
        }
        
        for env_var, config_key in env_overrides.items():
            env_value = os.getenv(env_var)
            if env_value:
                self.set(config_key, env_value)
                
        return self.config
    
    def get_model_config(self, model_type: str) -> Dict[str, Any]:
        """
        Get configuration for a specific model type.
        
        Args:
            model_type: Type of model ('arima', 'sarimax', etc.)
            
        Returns:
            Model-specific configuration
        """
        return self.get(f'models.{model_type}', {})
    
    def get_monitoring_config(self) -> Dict[str, Any]:
        """
        Get monitoring configuration.
        
        Returns:
            Monitoring configuration dictionary
        """
        return self.get('monitoring', {})
    
    def get_alert_config(self) -> Dict[str, Any]:
        """
        Get alert configuration.
        
        Returns:
            Alert configuration dictionary
        """
        return self.get('alerts', {})
    
    def __str__(self) -> str:
        """String representation of the configuration."""
        return f"ConfigManager(environment={self.environment}, config_path={self.config_path})"
    
    def __repr__(self) -> str:
        """Detailed string representation of the configuration."""
        return f"ConfigManager(environment='{self.environment}', sections={list(self.config.keys())})"
