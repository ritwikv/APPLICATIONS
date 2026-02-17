"""
Performance Monitor
==================

Monthly performance monitoring system for time series models.
Tracks model accuracy, detects degradation, and triggers alerts.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime, timedelta
import logging

from ..core.base_monitor import BaseMonitor
from ..utils.logger import MonitorLogger, get_logger

logger = get_logger(__name__)


class PerformanceMonitor(BaseMonitor):
    """
    Performance monitoring system for time series models.
    
    Monitors model performance on a monthly basis, tracks metrics trends,
    and generates alerts when performance degrades beyond thresholds.
    """
    
    def __init__(self, monitor_id: str, config: Dict[str, Any]):
        """
        Initialize performance monitor.
        
        Args:
            monitor_id: Unique identifier for the monitor
            config: Configuration dictionary containing monitoring parameters
        """
        super().__init__(monitor_id, config)
        self.monitor_logger = MonitorLogger(logger, monitor_id, 'PerformanceMonitor')
        self.performance_history = []
        self.baseline_metrics = {}
        self.trend_analysis = {}
        
    def run_monitoring(self, data: pd.DataFrame, **kwargs) -> Dict[str, Any]:
        """
        Execute monthly performance monitoring.
        
        Args:
            data: Data containing actual vs predicted values
            **kwargs: Additional parameters (model_id, period, etc.)
            
        Returns:
            Dictionary containing monitoring results
        """
        start_time = datetime.now()
        self.monitor_logger.log_monitoring_start()
        
        try:
            model_id = kwargs.get('model_id', 'unknown')
            period = kwargs.get('period', datetime.now().strftime('%Y-%m'))
            
            # Calculate current performance metrics
            current_metrics = self._calculate_performance_metrics(data)
            
            # Compare with baseline and historical performance
            performance_comparison = self._compare_with_baseline(current_metrics)
            
            # Analyze trends
            trend_analysis = self._analyze_trends(current_metrics)
            
            # Check for performance degradation
            degradation_alerts = self._check_performance_degradation(current_metrics)
            
            # Update performance history
            performance_record = {
                'timestamp': datetime.now(),
                'period': period,
                'model_id': model_id,
                'metrics': current_metrics,
                'comparison': performance_comparison,
                'trends': trend_analysis,
                'alerts': degradation_alerts
            }
            
            self.performance_history.append(performance_record)
            
            # Keep only last 24 months of history
            if len(self.performance_history) > 24:
                self.performance_history = self.performance_history[-24:]
            
            # Generate monitoring results
            monitoring_results = {
                'model_id': model_id,
                'period': period,
                'current_metrics': current_metrics,
                'baseline_comparison': performance_comparison,
                'trend_analysis': trend_analysis,
                'alerts_generated': degradation_alerts,
                'monitoring_status': 'completed',
                'data_points_analyzed': len(data)
            }
            
            # Record results
            self.record_monitoring_result(monitoring_results)
            
            # Record alerts if any
            for alert in degradation_alerts:
                self.record_alert(alert)
            
            # Log completion
            duration = (datetime.now() - start_time).total_seconds()
            self.monitor_logger.log_monitoring_complete(duration, len(degradation_alerts))
            
            return monitoring_results
            
        except Exception as e:
            self.monitor_logger.error(f"Monitoring failed: {str(e)}")
            raise
    
    def check_thresholds(self, results: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Check if monitoring results exceed configured thresholds.
        
        Args:
            results: Results from the monitoring process
            
        Returns:
            List of alerts/issues found
        """
        alerts = []
        current_metrics = results.get('current_metrics', {})
        thresholds = self.config.get('performance_thresholds', {})
        
        for metric, threshold in thresholds.items():
            if metric in current_metrics:
                current_value = current_metrics[metric]
                
                # Check if metric exceeds threshold
                if self._is_metric_degraded(metric, current_value, threshold):
                    alert = {
                        'type': 'performance_threshold_exceeded',
                        'severity': 'warning',
                        'metric': metric,
                        'current_value': current_value,
                        'threshold': threshold,
                        'message': f"{metric.upper()} ({current_value:.4f}) exceeds threshold ({threshold:.4f})"
                    }
                    alerts.append(alert)
        
        return alerts
    
    def _calculate_performance_metrics(self, data: pd.DataFrame) -> Dict[str, float]:
        """
        Calculate performance metrics from actual vs predicted data.
        
        Args:
            data: DataFrame with 'actual' and 'predicted' columns
            
        Returns:
            Dictionary of performance metrics
        """
        try:
            if 'actual' not in data.columns or 'predicted' not in data.columns:
                raise ValueError("Data must contain 'actual' and 'predicted' columns")
            
            actual = data['actual'].dropna()
            predicted = data['predicted'].dropna()
            
            # Align data
            aligned_data = pd.concat([actual, predicted], axis=1, join='inner')
            if aligned_data.empty:
                raise ValueError("No overlapping data points")
            
            actual_values = aligned_data.iloc[:, 0]
            predicted_values = aligned_data.iloc[:, 1]
            
            # Calculate metrics
            mae = np.mean(np.abs(actual_values - predicted_values))
            mse = np.mean((actual_values - predicted_values) ** 2)
            rmse = np.sqrt(mse)
            
            # MAPE (handle zero values)
            mape_values = np.abs((actual_values - predicted_values) / actual_values)
            mape_values = mape_values[np.isfinite(mape_values)]
            mape = np.mean(mape_values) * 100 if len(mape_values) > 0 else np.inf
            
            # MASE (Mean Absolute Scaled Error)
            if len(actual_values) > 1:
                naive_forecast_error = np.mean(np.abs(np.diff(actual_values)))
                mase = mae / naive_forecast_error if naive_forecast_error > 0 else np.inf
            else:
                mase = np.inf
            
            # Additional metrics for call volume forecasting
            # Bias (systematic over/under forecasting)
            bias = np.mean(predicted_values - actual_values)
            
            # Forecast accuracy (percentage of predictions within acceptable range)
            acceptable_range = 0.1  # 10% tolerance
            within_range = np.abs((predicted_values - actual_values) / actual_values) <= acceptable_range
            forecast_accuracy = np.mean(within_range) * 100
            
            return {
                'mae': float(mae),
                'mse': float(mse),
                'rmse': float(rmse),
                'mape': float(mape),
                'mase': float(mase),
                'bias': float(bias),
                'forecast_accuracy': float(forecast_accuracy),
                'data_points': len(actual_values)
            }
            
        except Exception as e:
            self.monitor_logger.error(f"Metric calculation failed: {str(e)}")
            return {'error': str(e)}
    
    def _compare_with_baseline(self, current_metrics: Dict[str, float]) -> Dict[str, Any]:
        """
        Compare current metrics with baseline performance.
        
        Args:
            current_metrics: Current performance metrics
            
        Returns:
            Dictionary with comparison results
        """
        if not self.baseline_metrics:
            # Set current metrics as baseline if none exists
            self.baseline_metrics = current_metrics.copy()
            return {'status': 'baseline_set', 'baseline_metrics': self.baseline_metrics}
        
        comparison = {}
        
        for metric, current_value in current_metrics.items():
            if metric in self.baseline_metrics and metric != 'data_points':
                baseline_value = self.baseline_metrics[metric]
                
                if baseline_value != 0:
                    percentage_change = ((current_value - baseline_value) / baseline_value) * 100
                else:
                    percentage_change = 0
                
                comparison[metric] = {
                    'current': current_value,
                    'baseline': baseline_value,
                    'change': current_value - baseline_value,
                    'percentage_change': percentage_change,
                    'improved': self._is_metric_improved(metric, current_value, baseline_value)
                }
        
        return comparison
    
    def _analyze_trends(self, current_metrics: Dict[str, float]) -> Dict[str, Any]:
        """
        Analyze performance trends over time.
        
        Args:
            current_metrics: Current performance metrics
            
        Returns:
            Dictionary with trend analysis
        """
        if len(self.performance_history) < 3:
            return {'status': 'insufficient_data', 'message': 'Need at least 3 months of data for trend analysis'}
        
        trends = {}
        
        # Get last 6 months of metrics
        recent_history = self.performance_history[-6:]
        
        for metric in current_metrics.keys():
            if metric == 'data_points':
                continue
                
            metric_values = []
            timestamps = []
            
            for record in recent_history:
                if metric in record['metrics']:
                    metric_values.append(record['metrics'][metric])
                    timestamps.append(record['timestamp'])
            
            if len(metric_values) >= 3:
                # Calculate trend (simple linear regression slope)
                x = np.arange(len(metric_values))
                slope = np.polyfit(x, metric_values, 1)[0]
                
                # Determine trend direction
                if abs(slope) < 0.01:  # Threshold for stable trend
                    trend_direction = 'stable'
                elif slope > 0:
                    trend_direction = 'increasing' if self._is_higher_worse(metric) else 'improving'
                else:
                    trend_direction = 'decreasing' if self._is_higher_worse(metric) else 'degrading'
                
                trends[metric] = {
                    'slope': float(slope),
                    'direction': trend_direction,
                    'recent_values': metric_values,
                    'volatility': float(np.std(metric_values))
                }
        
        return trends
    
    def _check_performance_degradation(self, current_metrics: Dict[str, float]) -> List[Dict[str, Any]]:
        """
        Check for performance degradation based on thresholds and trends.
        
        Args:
            current_metrics: Current performance metrics
            
        Returns:
            List of degradation alerts
        """
        alerts = []
        thresholds = self.config.get('performance_thresholds', {})
        
        for metric, current_value in current_metrics.items():
            if metric in thresholds:
                threshold = thresholds[metric]
                
                if self._is_metric_degraded(metric, current_value, threshold):
                    severity = self._determine_alert_severity(metric, current_value, threshold)
                    
                    alert = {
                        'type': 'performance_degradation',
                        'severity': severity,
                        'metric': metric,
                        'current_value': current_value,
                        'threshold': threshold,
                        'message': f"Performance degradation detected: {metric}={current_value:.4f} exceeds threshold={threshold:.4f}",
                        'timestamp': datetime.now()
                    }
                    alerts.append(alert)
        
        return alerts
    
    def _is_metric_degraded(self, metric: str, current_value: float, threshold: float) -> bool:
        """Check if a metric indicates performance degradation."""
        if metric in ['mae', 'mse', 'rmse', 'mape', 'mase']:
            return current_value > threshold  # Lower is better
        elif metric in ['forecast_accuracy']:
            return current_value < threshold  # Higher is better
        else:
            return current_value > threshold  # Default: lower is better
    
    def _is_metric_improved(self, metric: str, current_value: float, baseline_value: float) -> bool:
        """Check if a metric has improved compared to baseline."""
        if metric in ['mae', 'mse', 'rmse', 'mape', 'mase']:
            return current_value < baseline_value  # Lower is better
        elif metric in ['forecast_accuracy']:
            return current_value > baseline_value  # Higher is better
        else:
            return current_value < baseline_value  # Default: lower is better
    
    def _is_higher_worse(self, metric: str) -> bool:
        """Check if higher values indicate worse performance for a metric."""
        return metric in ['mae', 'mse', 'rmse', 'mape', 'mase']
    
    def _determine_alert_severity(self, metric: str, current_value: float, threshold: float) -> str:
        """Determine the severity of a performance alert."""
        if metric in ['mape']:
            if current_value > threshold * 1.5:
                return 'critical'
            elif current_value > threshold * 1.2:
                return 'warning'
            else:
                return 'info'
        else:
            # Default severity logic
            ratio = current_value / threshold if threshold > 0 else 1
            if ratio > 2.0:
                return 'critical'
            elif ratio > 1.5:
                return 'warning'
            else:
                return 'info'
    
    def get_performance_summary(self, months: int = 6) -> Dict[str, Any]:
        """
        Get performance summary for the last N months.
        
        Args:
            months: Number of months to include in summary
            
        Returns:
            Performance summary dictionary
        """
        if not self.performance_history:
            return {'status': 'no_data'}
        
        recent_history = self.performance_history[-months:] if len(self.performance_history) >= months else self.performance_history
        
        summary = {
            'period_covered': f"Last {len(recent_history)} months",
            'total_alerts': sum(len(record['alerts']) for record in recent_history),
            'average_metrics': {},
            'best_performance': {},
            'worst_performance': {},
            'trend_summary': {}
        }
        
        # Calculate average metrics
        all_metrics = {}
        for record in recent_history:
            for metric, value in record['metrics'].items():
                if metric != 'data_points':
                    if metric not in all_metrics:
                        all_metrics[metric] = []
                    all_metrics[metric].append(value)
        
        for metric, values in all_metrics.items():
            summary['average_metrics'][metric] = np.mean(values)
            summary['best_performance'][metric] = min(values) if self._is_higher_worse(metric) else max(values)
            summary['worst_performance'][metric] = max(values) if self._is_higher_worse(metric) else min(values)
        
        return summary
    
    def update_baseline(self, new_baseline: Dict[str, float]) -> None:
        """
        Update the baseline performance metrics.
        
        Args:
            new_baseline: New baseline metrics
        """
        self.baseline_metrics = new_baseline.copy()
        self.monitor_logger.info(f"Baseline metrics updated: {new_baseline}")
    
    def reset_performance_history(self) -> None:
        """Reset the performance monitoring history."""
        self.performance_history = []
        self.baseline_metrics = {}
        self.monitor_logger.info("Performance history reset")
