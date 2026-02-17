"""
Scenario Handler
===============

Handles various change scenarios in time series forecasting models.
Manages known and unknown impacts on forecasted variables and data sources.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime, timedelta
from enum import Enum
import logging

from ..utils.logger import get_logger

logger = get_logger(__name__)


class ScenarioType(Enum):
    """Types of scenarios that can affect forecasting models."""
    KNOWN_IMPACT = "known_impact"
    UNKNOWN_IMPACT = "unknown_impact"
    DATA_SOURCE_CHANGE = "data_source_change"
    VARIABLE_CHANGE = "variable_change"
    SEASONAL_CHANGE = "seasonal_change"
    BUSINESS_EVENT = "business_event"


class ImpactLevel(Enum):
    """Levels of impact on the forecasting model."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ScenarioHandler:
    """
    Comprehensive scenario handling system for time series forecasting.
    
    Manages various types of changes that can affect Call Volume forecasting
    including changes to independent variables, dependent variables, and data sources.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize scenario handler.
        
        Args:
            config: Configuration dictionary containing scenario handling parameters
        """
        self.config = config
        self.scenario_templates = config.get('scenario_templates', [])
        self.known_scenarios = {}
        self.scenario_history = []
        self.impact_assessments = {}
        
    def register_scenario(self, scenario_id: str, scenario_config: Dict[str, Any]) -> None:
        """
        Register a new scenario for monitoring and handling.
        
        Args:
            scenario_id: Unique identifier for the scenario
            scenario_config: Configuration for the scenario
        """
        scenario = {
            'id': scenario_id,
            'type': ScenarioType(scenario_config.get('type', 'unknown_impact')),
            'description': scenario_config.get('description', ''),
            'impact_level': ImpactLevel(scenario_config.get('impact_level', 'medium')),
            'affected_variables': scenario_config.get('affected_variables', []),
            'expected_impact': scenario_config.get('expected_impact', {}),
            'adjustment_rules': scenario_config.get('adjustment_rules', {}),
            'monitoring_rules': scenario_config.get('monitoring_rules', {}),
            'created_at': datetime.now(),
            'active': True
        }
        
        self.known_scenarios[scenario_id] = scenario
        logger.info(f"Registered scenario: {scenario_id} ({scenario['type'].value})")
    
    def detect_scenario_changes(self, current_data: pd.DataFrame, 
                               historical_data: pd.DataFrame,
                               model_predictions: pd.DataFrame) -> List[Dict[str, Any]]:
        """
        Detect potential scenario changes in the data.
        
        Args:
            current_data: Current month's data
            historical_data: Historical data for comparison
            model_predictions: Current model predictions
            
        Returns:
            List of detected scenario changes
        """
        detected_scenarios = []
        
        try:
            # Detect data distribution changes
            distribution_changes = self._detect_distribution_changes(current_data, historical_data)
            detected_scenarios.extend(distribution_changes)
            
            # Detect prediction accuracy changes
            accuracy_changes = self._detect_accuracy_changes(current_data, model_predictions)
            detected_scenarios.extend(accuracy_changes)
            
            # Detect seasonal pattern changes
            seasonal_changes = self._detect_seasonal_changes(current_data, historical_data)
            detected_scenarios.extend(seasonal_changes)
            
            # Check for known scenario triggers
            known_scenario_triggers = self._check_known_scenario_triggers(current_data)
            detected_scenarios.extend(known_scenario_triggers)
            
            # Log detected scenarios
            if detected_scenarios:
                logger.warning(f"Detected {len(detected_scenarios)} scenario changes")
                for scenario in detected_scenarios:
                    logger.warning(f"Scenario detected: {scenario['type']} - {scenario['description']}")
            
            return detected_scenarios
            
        except Exception as e:
            logger.error(f"Scenario detection failed: {str(e)}")
            return []
    
    def assess_scenario_impact(self, scenario: Dict[str, Any], 
                              model_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Assess the impact of a detected scenario on model performance.
        
        Args:
            scenario: Detected scenario information
            model_data: Current model data and performance metrics
            
        Returns:
            Impact assessment results
        """
        try:
            impact_assessment = {
                'scenario_id': scenario.get('id', 'unknown'),
                'scenario_type': scenario.get('type', 'unknown'),
                'assessment_timestamp': datetime.now(),
                'impact_level': ImpactLevel.MEDIUM,  # Default
                'affected_metrics': [],
                'recommended_actions': [],
                'confidence_score': 0.5
            }
            
            # Assess impact based on scenario type
            if scenario['type'] == ScenarioType.KNOWN_IMPACT.value:
                impact_assessment = self._assess_known_impact(scenario, model_data, impact_assessment)
            elif scenario['type'] == ScenarioType.UNKNOWN_IMPACT.value:
                impact_assessment = self._assess_unknown_impact(scenario, model_data, impact_assessment)
            elif scenario['type'] == ScenarioType.DATA_SOURCE_CHANGE.value:
                impact_assessment = self._assess_data_source_change(scenario, model_data, impact_assessment)
            elif scenario['type'] == ScenarioType.VARIABLE_CHANGE.value:
                impact_assessment = self._assess_variable_change(scenario, model_data, impact_assessment)
            
            # Store impact assessment
            self.impact_assessments[scenario.get('id', 'unknown')] = impact_assessment
            
            return impact_assessment
            
        except Exception as e:
            logger.error(f"Impact assessment failed: {str(e)}")
            return {'error': str(e)}
    
    def generate_adjustment_recommendations(self, scenario: Dict[str, Any], 
                                          impact_assessment: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate recommendations for adjusting the model based on scenario impact.
        
        Args:
            scenario: Scenario information
            impact_assessment: Impact assessment results
            
        Returns:
            Adjustment recommendations
        """
        try:
            recommendations = {
                'scenario_id': scenario.get('id', 'unknown'),
                'adjustment_type': 'none',
                'recommendations': [],
                'priority': 'medium',
                'estimated_effort': 'medium',
                'requires_retraining': False,
                'requires_manual_review': True  # Default to manual review
            }
            
            impact_level = impact_assessment.get('impact_level', ImpactLevel.MEDIUM)
            
            # Generate recommendations based on impact level
            if impact_level == ImpactLevel.CRITICAL:
                recommendations.update({
                    'adjustment_type': 'immediate_retraining',
                    'priority': 'critical',
                    'requires_retraining': True,
                    'recommendations': [
                        'Immediate model retraining required',
                        'Review and update model parameters',
                        'Consider ensemble approach for stability',
                        'Implement enhanced monitoring'
                    ]
                })
            elif impact_level == ImpactLevel.HIGH:
                recommendations.update({
                    'adjustment_type': 'parameter_adjustment',
                    'priority': 'high',
                    'requires_retraining': True,
                    'recommendations': [
                        'Schedule model retraining within 1 week',
                        'Adjust model parameters based on new patterns',
                        'Update performance thresholds',
                        'Increase monitoring frequency temporarily'
                    ]
                })
            elif impact_level == ImpactLevel.MEDIUM:
                recommendations.update({
                    'adjustment_type': 'monitoring_enhancement',
                    'priority': 'medium',
                    'requires_retraining': False,
                    'recommendations': [
                        'Enhanced monitoring for 2-3 months',
                        'Consider parameter fine-tuning',
                        'Update scenario detection rules',
                        'Schedule retraining if performance degrades further'
                    ]
                })
            else:  # LOW impact
                recommendations.update({
                    'adjustment_type': 'continue_monitoring',
                    'priority': 'low',
                    'requires_retraining': False,
                    'requires_manual_review': False,
                    'recommendations': [
                        'Continue normal monitoring',
                        'Document scenario for future reference',
                        'No immediate action required'
                    ]
                })
            
            # Add scenario-specific recommendations
            if scenario.get('type') == ScenarioType.SEASONAL_CHANGE.value:
                recommendations['recommendations'].append('Review seasonal parameters')
                recommendations['recommendations'].append('Update seasonal adjustment factors')
            
            if scenario.get('type') == ScenarioType.DATA_SOURCE_CHANGE.value:
                recommendations['recommendations'].append('Validate data quality from new source')
                recommendations['recommendations'].append('Update data preprocessing pipeline')
            
            return recommendations
            
        except Exception as e:
            logger.error(f"Recommendation generation failed: {str(e)}")
            return {'error': str(e)}
    
    def apply_scenario_adjustments(self, scenario_id: str, 
                                  adjustments: Dict[str, Any],
                                  model_handler) -> Dict[str, Any]:
        """
        Apply scenario-based adjustments to the model.
        
        Args:
            scenario_id: ID of the scenario
            adjustments: Adjustment parameters
            model_handler: Model handler instance
            
        Returns:
            Results of applying adjustments
        """
        try:
            if not self.config.get('automatic_adaptation', False):
                return {
                    'status': 'manual_approval_required',
                    'message': 'Automatic adaptation is disabled. Manual approval required.'
                }
            
            adjustment_results = {
                'scenario_id': scenario_id,
                'applied_at': datetime.now(),
                'adjustments_applied': [],
                'success': True,
                'errors': []
            }
            
            # Apply different types of adjustments
            if adjustments.get('adjustment_type') == 'parameter_adjustment':
                param_results = self._apply_parameter_adjustments(adjustments, model_handler)
                adjustment_results['adjustments_applied'].append(param_results)
            
            if adjustments.get('adjustment_type') == 'immediate_retraining':
                retrain_results = self._trigger_model_retraining(adjustments, model_handler)
                adjustment_results['adjustments_applied'].append(retrain_results)
            
            # Record adjustment in history
            self.scenario_history.append({
                'timestamp': datetime.now(),
                'scenario_id': scenario_id,
                'action': 'adjustments_applied',
                'results': adjustment_results
            })
            
            return adjustment_results
            
        except Exception as e:
            logger.error(f"Adjustment application failed: {str(e)}")
            return {'error': str(e), 'success': False}
    
    def _detect_distribution_changes(self, current_data: pd.DataFrame, 
                                   historical_data: pd.DataFrame) -> List[Dict[str, Any]]:
        """Detect changes in data distribution."""
        changes = []
        
        try:
            for column in current_data.select_dtypes(include=[np.number]).columns:
                if column in historical_data.columns:
                    current_mean = current_data[column].mean()
                    historical_mean = historical_data[column].mean()
                    current_std = current_data[column].std()
                    historical_std = historical_data[column].std()
                    
                    # Check for significant changes (using 2-sigma rule)
                    mean_change = abs(current_mean - historical_mean) / historical_std if historical_std > 0 else 0
                    std_change = abs(current_std - historical_std) / historical_std if historical_std > 0 else 0
                    
                    if mean_change > 2 or std_change > 0.5:
                        changes.append({
                            'type': ScenarioType.UNKNOWN_IMPACT.value,
                            'description': f'Distribution change detected in {column}',
                            'variable': column,
                            'mean_change': mean_change,
                            'std_change': std_change,
                            'confidence': min(mean_change / 2, 1.0)
                        })
        
        except Exception as e:
            logger.error(f"Distribution change detection failed: {str(e)}")
        
        return changes
    
    def _detect_accuracy_changes(self, actual_data: pd.DataFrame, 
                               predictions: pd.DataFrame) -> List[Dict[str, Any]]:
        """Detect changes in prediction accuracy."""
        changes = []
        
        try:
            if 'actual' in actual_data.columns and len(predictions) > 0:
                # Calculate current accuracy
                actual_values = actual_data['actual'].dropna()
                pred_values = predictions['forecast'] if 'forecast' in predictions.columns else predictions.iloc[:, 0]
                
                # Align data
                min_length = min(len(actual_values), len(pred_values))
                if min_length > 0:
                    actual_aligned = actual_values.iloc[:min_length]
                    pred_aligned = pred_values.iloc[:min_length]
                    
                    mape = np.mean(np.abs((actual_aligned - pred_aligned) / actual_aligned)) * 100
                    
                    # Check against threshold
                    accuracy_threshold = self.config.get('accuracy_threshold', 15.0)
                    if mape > accuracy_threshold:
                        changes.append({
                            'type': ScenarioType.UNKNOWN_IMPACT.value,
                            'description': f'Prediction accuracy degraded (MAPE: {mape:.2f}%)',
                            'mape': mape,
                            'threshold': accuracy_threshold,
                            'confidence': min((mape - accuracy_threshold) / accuracy_threshold, 1.0)
                        })
        
        except Exception as e:
            logger.error(f"Accuracy change detection failed: {str(e)}")
        
        return changes
    
    def _detect_seasonal_changes(self, current_data: pd.DataFrame, 
                               historical_data: pd.DataFrame) -> List[Dict[str, Any]]:
        """Detect changes in seasonal patterns."""
        changes = []
        
        try:
            # Simple seasonal change detection based on month-over-month comparison
            if len(historical_data) >= 12:  # Need at least 1 year of data
                current_month = current_data.index[-1].month if hasattr(current_data.index[-1], 'month') else datetime.now().month
                
                # Compare with same month in previous year
                same_month_historical = historical_data[historical_data.index.month == current_month]
                
                if len(same_month_historical) > 0 and 'call_volume' in current_data.columns:
                    current_volume = current_data['call_volume'].mean()
                    historical_volume = same_month_historical['call_volume'].mean()
                    
                    seasonal_change = abs(current_volume - historical_volume) / historical_volume if historical_volume > 0 else 0
                    
                    if seasonal_change > 0.3:  # 30% change threshold
                        changes.append({
                            'type': ScenarioType.SEASONAL_CHANGE.value,
                            'description': f'Seasonal pattern change detected for month {current_month}',
                            'month': current_month,
                            'change_percentage': seasonal_change * 100,
                            'confidence': min(seasonal_change, 1.0)
                        })
        
        except Exception as e:
            logger.error(f"Seasonal change detection failed: {str(e)}")
        
        return changes
    
    def _check_known_scenario_triggers(self, current_data: pd.DataFrame) -> List[Dict[str, Any]]:
        """Check for triggers of known scenarios."""
        triggered_scenarios = []
        
        for scenario_id, scenario in self.known_scenarios.items():
            if not scenario['active']:
                continue
                
            try:
                # Check monitoring rules
                monitoring_rules = scenario.get('monitoring_rules', {})
                
                for rule_name, rule_config in monitoring_rules.items():
                    if self._evaluate_monitoring_rule(rule_config, current_data):
                        triggered_scenarios.append({
                            'id': scenario_id,
                            'type': scenario['type'].value,
                            'description': f"Known scenario triggered: {scenario['description']}",
                            'rule_triggered': rule_name,
                            'confidence': 1.0  # High confidence for known scenarios
                        })
                        break  # Only trigger once per scenario
            
            except Exception as e:
                logger.error(f"Error checking scenario {scenario_id}: {str(e)}")
        
        return triggered_scenarios
    
    def _evaluate_monitoring_rule(self, rule_config: Dict[str, Any], data: pd.DataFrame) -> bool:
        """Evaluate a monitoring rule against current data."""
        try:
            rule_type = rule_config.get('type', 'threshold')
            
            if rule_type == 'threshold':
                variable = rule_config.get('variable')
                threshold = rule_config.get('threshold')
                operator = rule_config.get('operator', '>')
                
                if variable in data.columns:
                    current_value = data[variable].mean()
                    
                    if operator == '>':
                        return current_value > threshold
                    elif operator == '<':
                        return current_value < threshold
                    elif operator == '>=':
                        return current_value >= threshold
                    elif operator == '<=':
                        return current_value <= threshold
                    elif operator == '==':
                        return abs(current_value - threshold) < 0.01
            
            return False
            
        except Exception as e:
            logger.error(f"Rule evaluation failed: {str(e)}")
            return False
    
    def _assess_known_impact(self, scenario: Dict[str, Any], 
                           model_data: Dict[str, Any], 
                           assessment: Dict[str, Any]) -> Dict[str, Any]:
        """Assess impact for known scenarios."""
        scenario_id = scenario.get('id', 'unknown')
        
        if scenario_id in self.known_scenarios:
            known_scenario = self.known_scenarios[scenario_id]
            assessment['impact_level'] = known_scenario['impact_level']
            assessment['confidence_score'] = 0.9  # High confidence for known scenarios
            assessment['affected_metrics'] = known_scenario.get('affected_variables', [])
            
            # Use expected impact if available
            expected_impact = known_scenario.get('expected_impact', {})
            if expected_impact:
                assessment['expected_changes'] = expected_impact
        
        return assessment
    
    def _assess_unknown_impact(self, scenario: Dict[str, Any], 
                             model_data: Dict[str, Any], 
                             assessment: Dict[str, Any]) -> Dict[str, Any]:
        """Assess impact for unknown scenarios."""
        # Use heuristics to assess unknown impact
        confidence = scenario.get('confidence', 0.5)
        
        if confidence > 0.8:
            assessment['impact_level'] = ImpactLevel.HIGH
        elif confidence > 0.6:
            assessment['impact_level'] = ImpactLevel.MEDIUM
        else:
            assessment['impact_level'] = ImpactLevel.LOW
            
        assessment['confidence_score'] = confidence
        assessment['requires_investigation'] = True
        
        return assessment
    
    def _assess_data_source_change(self, scenario: Dict[str, Any], 
                                 model_data: Dict[str, Any], 
                                 assessment: Dict[str, Any]) -> Dict[str, Any]:
        """Assess impact for data source changes."""
        assessment['impact_level'] = ImpactLevel.HIGH  # Data source changes are typically high impact
        assessment['confidence_score'] = 0.8
        assessment['requires_data_validation'] = True
        assessment['recommended_actions'].extend([
            'Validate data quality from new source',
            'Compare data distributions',
            'Update data preprocessing pipeline'
        ])
        
        return assessment
    
    def _assess_variable_change(self, scenario: Dict[str, Any], 
                              model_data: Dict[str, Any], 
                              assessment: Dict[str, Any]) -> Dict[str, Any]:
        """Assess impact for variable changes."""
        affected_variables = scenario.get('affected_variables', [])
        
        if len(affected_variables) > 3:
            assessment['impact_level'] = ImpactLevel.HIGH
        elif len(affected_variables) > 1:
            assessment['impact_level'] = ImpactLevel.MEDIUM
        else:
            assessment['impact_level'] = ImpactLevel.LOW
            
        assessment['confidence_score'] = 0.7
        assessment['affected_metrics'] = affected_variables
        
        return assessment
    
    def _apply_parameter_adjustments(self, adjustments: Dict[str, Any], model_handler) -> Dict[str, Any]:
        """Apply parameter adjustments to the model."""
        try:
            # This would integrate with the actual model handler
            # For now, return a placeholder result
            return {
                'type': 'parameter_adjustment',
                'status': 'success',
                'message': 'Parameter adjustments applied successfully'
            }
        except Exception as e:
            return {
                'type': 'parameter_adjustment',
                'status': 'error',
                'message': str(e)
            }
    
    def _trigger_model_retraining(self, adjustments: Dict[str, Any], model_handler) -> Dict[str, Any]:
        """Trigger model retraining."""
        try:
            # This would integrate with the actual model handler
            # For now, return a placeholder result
            return {
                'type': 'model_retraining',
                'status': 'scheduled',
                'message': 'Model retraining scheduled successfully'
            }
        except Exception as e:
            return {
                'type': 'model_retraining',
                'status': 'error',
                'message': str(e)
            }
    
    def get_scenario_summary(self) -> Dict[str, Any]:
        """Get summary of all scenarios and their status."""
        return {
            'total_known_scenarios': len(self.known_scenarios),
            'active_scenarios': len([s for s in self.known_scenarios.values() if s['active']]),
            'scenario_history_count': len(self.scenario_history),
            'impact_assessments_count': len(self.impact_assessments),
            'known_scenarios': list(self.known_scenarios.keys())
        }
