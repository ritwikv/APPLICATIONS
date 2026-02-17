"""
Call Volume Forecasting Example
==============================

This example demonstrates how to use the Time Series Forecasting Framework
for Call Volume forecasting in Citi Contact centres, including:

1. Data preparation and validation
2. Model training (ARIMA and SARIMAX)
3. Monthly performance monitoring
4. Scenario detection and handling
5. Production deployment workflow

Author: Codegen AI
Date: 2024
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
from pathlib import Path

# Framework imports
from ts_forecasting_framework import (
    ConfigManager,
    ARIMAHandler,
    PerformanceMonitor,
    ScenarioHandler,
    WorkflowOrchestrator
)
from ts_forecasting_framework.utils.logger import setup_logger

# Set up logging
logger = setup_logger('call_volume_example', log_level='INFO')


def generate_sample_call_volume_data(start_date='2020-01-01', periods=48):
    """
    Generate sample call volume data for demonstration.
    
    Args:
        start_date: Start date for the data
        periods: Number of months to generate
        
    Returns:
        DataFrame with call volume data
    """
    logger.info(f"Generating sample call volume data for {periods} months")
    
    # Create date range
    dates = pd.date_range(start=start_date, periods=periods, freq='M')
    
    # Base call volume with trend
    base_volume = 5000 + np.arange(periods) * 50  # Growing trend
    
    # Add seasonal patterns
    seasonal_monthly = 500 * np.sin(2 * np.pi * np.arange(periods) / 12)  # Yearly seasonality
    seasonal_quarterly = 200 * np.sin(2 * np.pi * np.arange(periods) / 3)  # Quarterly pattern
    
    # Add holiday effects (December and January)
    holiday_effect = np.where((dates.month == 12) | (dates.month == 1), 800, 0)
    
    # Add random noise
    np.random.seed(42)
    noise = np.random.normal(0, 300, periods)
    
    # Combine all components
    call_volume = base_volume + seasonal_monthly + seasonal_quarterly + holiday_effect + noise
    call_volume = np.maximum(call_volume, 1000)  # Ensure positive values
    
    # Create additional features for SARIMAX
    data = pd.DataFrame({
        'date': dates,
        'call_volume': call_volume,
        'marketing_spend': np.random.uniform(10000, 50000, periods),
        'customer_satisfaction': np.random.uniform(3.5, 4.8, periods),
        'new_products_launched': np.random.poisson(2, periods),
        'system_downtime_hours': np.random.exponential(2, periods),
        'holiday_indicator': (holiday_effect > 0).astype(int)
    })
    
    data.set_index('date', inplace=True)
    
    logger.info(f"Generated data shape: {data.shape}")
    logger.info(f"Call volume range: {data['call_volume'].min():.0f} - {data['call_volume'].max():.0f}")
    
    return data


def prepare_training_data(data, train_ratio=0.8):
    """
    Split data into training and validation sets.
    
    Args:
        data: Full dataset
        train_ratio: Ratio of data to use for training
        
    Returns:
        Tuple of (training_data, validation_data)
    """
    split_point = int(len(data) * train_ratio)
    
    training_data = data.iloc[:split_point].copy()
    validation_data = data.iloc[split_point:].copy()
    
    logger.info(f"Training data: {len(training_data)} months")
    logger.info(f"Validation data: {len(validation_data)} months")
    
    return training_data, validation_data


def train_arima_model(training_data, config):
    """
    Train ARIMA model for call volume forecasting.
    
    Args:
        training_data: Training dataset
        config: Model configuration
        
    Returns:
        Trained ARIMA model
    """
    logger.info("Training ARIMA model for call volume forecasting")
    
    # Initialize ARIMA handler
    arima_model = ARIMAHandler('call_volume_arima', config.get_model_config('arima'))
    
    # Train the model
    arima_model.fit(training_data, target_column='call_volume')
    
    # Log model information
    model_info = arima_model.get_model_info()
    logger.info(f"ARIMA model trained successfully")
    logger.info(f"Model order: {arima_model.order}")
    logger.info(f"Seasonal order: {arima_model.seasonal_order}")
    logger.info(f"Training metrics: {model_info['performance_metrics']}")
    
    return arima_model


def generate_forecasts(model, forecast_horizon=12):
    """
    Generate forecasts using the trained model.
    
    Args:
        model: Trained model
        forecast_horizon: Number of months to forecast
        
    Returns:
        Forecast DataFrame
    """
    logger.info(f"Generating {forecast_horizon}-month forecast")
    
    forecast = model.predict(steps=forecast_horizon)
    
    logger.info(f"Forecast generated successfully")
    logger.info(f"Forecast range: {forecast['forecast'].min():.0f} - {forecast['forecast'].max():.0f}")
    
    return forecast


def run_performance_monitoring(validation_data, forecast, config):
    """
    Run monthly performance monitoring.
    
    Args:
        validation_data: Actual data for validation
        forecast: Model forecasts
        config: Monitoring configuration
        
    Returns:
        Monitoring results
    """
    logger.info("Running performance monitoring")
    
    # Initialize performance monitor
    monitor = PerformanceMonitor('call_volume_monitor', config.get_monitoring_config())
    
    # Prepare data for monitoring (align actual vs predicted)
    monitoring_data = pd.DataFrame({
        'actual': validation_data['call_volume'],
        'predicted': forecast['forecast'][:len(validation_data)]
    })
    
    # Run monitoring
    monitoring_results = monitor.run_monitoring(
        monitoring_data,
        model_id='call_volume_arima',
        period=datetime.now().strftime('%Y-%m')
    )
    
    logger.info("Performance monitoring completed")
    logger.info(f"Current metrics: {monitoring_results['current_metrics']}")
    logger.info(f"Alerts generated: {len(monitoring_results['alerts_generated'])}")
    
    return monitoring_results, monitor


def detect_and_handle_scenarios(current_data, historical_data, forecast, config):
    """
    Detect and handle various scenarios affecting call volume.
    
    Args:
        current_data: Current month's data
        historical_data: Historical data for comparison
        forecast: Model forecasts
        config: Scenario configuration
        
    Returns:
        Scenario handling results
    """
    logger.info("Running scenario detection and handling")
    
    # Initialize scenario handler
    scenario_handler = ScenarioHandler(config.get('scenarios'))
    
    # Register known scenarios for call volume forecasting
    register_call_volume_scenarios(scenario_handler)
    
    # Detect scenario changes
    detected_scenarios = scenario_handler.detect_scenario_changes(
        current_data, historical_data, forecast
    )
    
    logger.info(f"Detected {len(detected_scenarios)} scenarios")
    
    # Process each detected scenario
    scenario_results = []
    for scenario in detected_scenarios:
        logger.info(f"Processing scenario: {scenario.get('description', 'Unknown')}")
        
        # Assess impact
        impact_assessment = scenario_handler.assess_scenario_impact(
            scenario, 
            {'current_metrics': {}}  # Would include actual model metrics
        )
        
        # Generate recommendations
        recommendations = scenario_handler.generate_adjustment_recommendations(
            scenario, impact_assessment
        )
        
        scenario_results.append({
            'scenario': scenario,
            'impact_assessment': impact_assessment,
            'recommendations': recommendations
        })
        
        logger.info(f"Scenario impact level: {impact_assessment.get('impact_level', 'unknown')}")
        logger.info(f"Recommendations: {len(recommendations.get('recommendations', []))}")
    
    return scenario_results, scenario_handler


def register_call_volume_scenarios(scenario_handler):
    """
    Register known scenarios specific to call volume forecasting.
    
    Args:
        scenario_handler: Scenario handler instance
    """
    # Holiday impact scenario
    holiday_scenario = {
        'type': 'known_impact',
        'description': 'Holiday periods affecting call volume patterns',
        'impact_level': 'high',
        'affected_variables': ['call_volume'],
        'expected_impact': {
            'call_volume': {'change_percentage': 25, 'direction': 'increase'}
        },
        'monitoring_rules': {
            'holiday_check': {
                'type': 'threshold',
                'variable': 'holiday_indicator',
                'threshold': 0.5,
                'operator': '>'
            }
        }
    }
    scenario_handler.register_scenario('holiday_impact', holiday_scenario)
    
    # System maintenance scenario
    maintenance_scenario = {
        'type': 'known_impact',
        'description': 'System maintenance affecting call patterns',
        'impact_level': 'medium',
        'affected_variables': ['call_volume', 'system_downtime_hours'],
        'expected_impact': {
            'call_volume': {'change_percentage': 15, 'direction': 'increase'}
        },
        'monitoring_rules': {
            'downtime_check': {
                'type': 'threshold',
                'variable': 'system_downtime_hours',
                'threshold': 5.0,
                'operator': '>'
            }
        }
    }
    scenario_handler.register_scenario('system_maintenance', maintenance_scenario)
    
    # Marketing campaign scenario
    marketing_scenario = {
        'type': 'known_impact',
        'description': 'Marketing campaigns driving increased call volume',
        'impact_level': 'medium',
        'affected_variables': ['call_volume', 'marketing_spend'],
        'expected_impact': {
            'call_volume': {'change_percentage': 20, 'direction': 'increase'}
        },
        'monitoring_rules': {
            'marketing_spend_check': {
                'type': 'threshold',
                'variable': 'marketing_spend',
                'threshold': 40000,
                'operator': '>'
            }
        }
    }
    scenario_handler.register_scenario('marketing_campaign', marketing_scenario)


def create_monitoring_report(monitoring_results, scenario_results, forecast):
    """
    Create a comprehensive monitoring report.
    
    Args:
        monitoring_results: Performance monitoring results
        scenario_results: Scenario handling results
        forecast: Model forecasts
        
    Returns:
        Report dictionary
    """
    report = {
        'report_date': datetime.now().isoformat(),
        'model_performance': {
            'current_metrics': monitoring_results['current_metrics'],
            'alerts_count': len(monitoring_results['alerts_generated']),
            'monitoring_status': monitoring_results['monitoring_status']
        },
        'scenario_analysis': {
            'scenarios_detected': len(scenario_results),
            'high_impact_scenarios': len([s for s in scenario_results 
                                        if s['impact_assessment'].get('impact_level') == 'high']),
            'recommendations_count': sum(len(s['recommendations'].get('recommendations', [])) 
                                       for s in scenario_results)
        },
        'forecast_summary': {
            'forecast_horizon': len(forecast),
            'average_forecast': forecast['forecast'].mean(),
            'forecast_trend': 'increasing' if forecast['forecast'].iloc[-1] > forecast['forecast'].iloc[0] else 'decreasing'
        }
    }
    
    return report


def main():
    """
    Main function demonstrating the complete call volume forecasting workflow.
    """
    logger.info("Starting Call Volume Forecasting Example")
    
    try:
        # 1. Load configuration
        config = ConfigManager('config/development.yaml')
        logger.info("Configuration loaded successfully")
        
        # 2. Generate sample data
        full_data = generate_sample_call_volume_data(periods=48)
        
        # 3. Prepare training and validation data
        training_data, validation_data = prepare_training_data(full_data)
        
        # 4. Train ARIMA model
        arima_model = train_arima_model(training_data, config)
        
        # 5. Generate forecasts
        forecast = generate_forecasts(arima_model, forecast_horizon=12)
        
        # 6. Run performance monitoring
        monitoring_results, monitor = run_performance_monitoring(
            validation_data, forecast, config
        )
        
        # 7. Detect and handle scenarios
        current_data = validation_data.tail(1)  # Last month as current
        historical_data = training_data
        
        scenario_results, scenario_handler = detect_and_handle_scenarios(
            current_data, historical_data, forecast, config
        )
        
        # 8. Create monitoring report
        report = create_monitoring_report(monitoring_results, scenario_results, forecast)
        
        # 9. Display results
        print("\n" + "="*60)
        print("CALL VOLUME FORECASTING RESULTS")
        print("="*60)
        
        print(f"\n📊 Model Performance:")
        for metric, value in monitoring_results['current_metrics'].items():
            if isinstance(value, (int, float)):
                print(f"  {metric.upper()}: {value:.2f}")
        
        print(f"\n🎭 Scenario Analysis:")
        print(f"  Scenarios Detected: {len(scenario_results)}")
        for i, result in enumerate(scenario_results, 1):
            scenario = result['scenario']
            impact = result['impact_assessment']
            print(f"  {i}. {scenario.get('description', 'Unknown scenario')}")
            print(f"     Impact Level: {impact.get('impact_level', 'unknown')}")
            print(f"     Confidence: {impact.get('confidence_score', 0):.2f}")
        
        print(f"\n📈 Forecast Summary:")
        print(f"  Forecast Horizon: {len(forecast)} months")
        print(f"  Average Forecast: {forecast['forecast'].mean():.0f} calls")
        print(f"  Next Month Forecast: {forecast['forecast'].iloc[0]:.0f} calls")
        
        print(f"\n🚨 Alerts Generated: {len(monitoring_results['alerts_generated'])}")
        for alert in monitoring_results['alerts_generated']:
            print(f"  - {alert.get('message', 'Unknown alert')}")
        
        print("\n" + "="*60)
        print("Example completed successfully!")
        print("="*60)
        
        # Save results for further analysis
        results = {
            'model': arima_model,
            'forecast': forecast,
            'monitoring_results': monitoring_results,
            'scenario_results': scenario_results,
            'report': report
        }
        
        return results
        
    except Exception as e:
        logger.error(f"Example failed: {str(e)}")
        raise


if __name__ == "__main__":
    # Run the example
    results = main()
    
    # Optional: Save forecast to CSV
    forecast_df = results['forecast']
    forecast_df.to_csv('call_volume_forecast.csv')
    print(f"\n💾 Forecast saved to: call_volume_forecast.csv")
    
    # Optional: Display forecast plot (if matplotlib is available)
    try:
        import matplotlib.pyplot as plt
        
        plt.figure(figsize=(12, 6))
        plt.plot(forecast_df.index, forecast_df['forecast'], label='Forecast', linewidth=2)
        plt.fill_between(forecast_df.index, 
                        forecast_df['lower_ci'], 
                        forecast_df['upper_ci'], 
                        alpha=0.3, label='Confidence Interval')
        plt.title('Call Volume Forecast - Next 12 Months')
        plt.xlabel('Date')
        plt.ylabel('Call Volume')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('call_volume_forecast.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print(f"📊 Forecast plot saved to: call_volume_forecast.png")
        
    except ImportError:
        print("📊 Install matplotlib to generate forecast plots")
    
    print("\n🎉 Call Volume Forecasting Example Complete!")
