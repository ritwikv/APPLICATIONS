# Time Series Forecasting Framework for Call Volume Prediction

A comprehensive framework for maintaining accuracy in Time Series Forecasting models (ARIMA, SARIMAX) specifically designed for Call Volume forecasting in Citi Contact centres.

## 🎯 Overview

This framework addresses the critical challenge of maintaining forecasting model accuracy when dealing with various change scenarios in production environments. It provides automated monitoring, scenario detection, and adaptation mechanisms while ensuring robust performance for capacity planning in contact centers.

## ✨ Key Features

### 🔧 **Multi-Model Support**
- **ARIMA**: Univariate time series forecasting with automatic parameter selection
- **SARIMAX**: Multivariate forecasting with exogenous variables support
- Extensible architecture for additional model types

### 📊 **Monthly Performance Monitoring**
- Comprehensive metric tracking (MAPE, RMSE, MAE, MASE, Bias, Forecast Accuracy)
- Baseline comparison and trend analysis
- Automated performance degradation detection
- Historical performance tracking (24-month rolling window)

### 🎭 **Scenario Handling System**
- **Known Impact Scenarios**: Pre-defined scenarios with expected impacts
- **Unknown Impact Detection**: Automatic detection of unexpected changes
- **Data Source Changes**: Monitoring and adaptation for data pipeline changes
- **Variable Changes**: Handling additions/removals of independent variables

### 🚨 **Intelligent Alerting**
- Multi-level alerting (Info, Warning, Critical)
- Email notifications with escalation procedures
- Dashboard integration for real-time monitoring
- Configurable thresholds and notification channels

### 🔄 **Production Integration**
- RESTful API for model integration
- Batch processing capabilities
- Model versioning and rollback support
- High availability and disaster recovery

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Integration Layer                        │
├─────────────────────────────────────────────────────────────┤
│  Workflow Orchestrator  │  Model Integrator  │  API Gateway │
├─────────────────────────────────────────────────────────────┤
│                     Alert Manager                           │
├─────────────────────────────────────────────────────────────┤
│  Performance Monitor  │  Scenario Handler  │  Data Manager  │
├─────────────────────────────────────────────────────────────┤
│     ARIMA Handler     │   SARIMAX Handler  │ Model Registry │
├─────────────────────────────────────────────────────────────┤
│              Core Framework (Base Classes)                  │
└─────────────────────────────────────────────────────────────┘
```

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone <repository-url>
cd ts_forecasting_framework

# Install dependencies
pip install -r requirements.txt

# Install the framework
pip install -e .
```

### Basic Usage

```python
from ts_forecasting_framework import (
    ConfigManager, 
    ARIMAHandler, 
    PerformanceMonitor,
    ScenarioHandler,
    WorkflowOrchestrator
)

# Initialize configuration
config = ConfigManager('config/development.yaml')

# Create and train ARIMA model
model = ARIMAHandler('call_volume_model', config.get_model_config('arima'))
model.fit(training_data, target_column='call_volume')

# Generate forecasts
forecast = model.predict(steps=12)  # 12-month forecast

# Set up monitoring
monitor = PerformanceMonitor('performance_monitor', config.get_monitoring_config())
monitoring_results = monitor.run_monitoring(
    validation_data, 
    model_id='call_volume_model'
)

# Handle scenarios
scenario_handler = ScenarioHandler(config.get('scenarios'))
detected_scenarios = scenario_handler.detect_scenario_changes(
    current_data, historical_data, forecast
)
```

## 📋 Change Scenarios Handled

### 1. **Known Impact Scenarios**
- **Holiday Periods**: Predefined holiday impacts on call volume
- **System Maintenance**: Scheduled maintenance affecting call patterns  
- **Marketing Campaigns**: Promotional activities driving call volume
- **Product Launches**: New product introductions
- **Regulatory Changes**: Compliance-driven inquiry patterns

### 2. **Unknown Impact Detection**
- **Data Distribution Changes**: Statistical drift detection
- **Prediction Accuracy Degradation**: Performance-based alerts
- **Seasonal Pattern Shifts**: Unexpected seasonal variations
- **Trend Anomalies**: Unusual trend patterns

### 3. **Data Source Changes**
- **New Data Sources**: Integration of additional data feeds
- **Source Modifications**: Changes in existing data structure
- **Quality Degradation**: Data quality monitoring and alerts

### 4. **Variable Changes**
- **Independent Variables**: Addition/removal of exogenous variables
- **Dependent Variable**: Changes in target variable definition
- **Feature Engineering**: Modified feature calculations

## 🔧 Configuration

The framework uses YAML configuration files for different environments:

### Development Configuration (`config/development.yaml`)
- Debug logging enabled
- Relaxed performance thresholds
- Enhanced diagnostic output
- Mock data generation support

### Production Configuration (`config/production.yaml`)
- Optimized for performance and reliability
- Strict monitoring thresholds
- Security and compliance features
- High availability settings

### Key Configuration Sections

```yaml
# Model parameters
models:
  arima:
    auto_arima: true
    seasonal: true
    max_p: 5
    max_q: 5

# Performance thresholds
monitoring:
  performance_thresholds:
    mape: 15.0
    rmse: 1000.0
    mae: 500.0

# Scenario detection
scenarios:
  distribution_change_threshold: 2.0
  seasonal_change_threshold: 0.3
  automatic_adaptation: false
```

## 📊 Performance Metrics

### Primary Metrics
- **MAPE** (Mean Absolute Percentage Error): Primary accuracy metric
- **RMSE** (Root Mean Square Error): Penalty for large errors
- **MAE** (Mean Absolute Error): Average prediction error
- **MASE** (Mean Absolute Scaled Error): Scale-independent metric

### Call Volume Specific Metrics
- **Bias**: Systematic over/under forecasting detection
- **Forecast Accuracy**: Percentage within acceptable range
- **Service Level Impact**: Effect on capacity planning metrics

## 🎯 Call Volume Forecasting Features

### Contact Center Specific
- **Business Hours Analysis**: Configurable operating hours
- **Seasonal Patterns**: Weekly, monthly, quarterly, yearly patterns
- **Holiday Adjustments**: Automatic holiday impact handling
- **Capacity Planning Integration**: Service level and occupancy targets

### Forecasting Horizons
- **Short-term**: 3 months (operational planning)
- **Medium-term**: 6 months (tactical planning)  
- **Long-term**: 12 months (strategic planning)
- **Strategic**: 24 months (capacity expansion planning)

## 🔄 Monthly Monitoring Workflow

```mermaid
graph TD
    A[Monthly Data Ingestion] --> B[Data Quality Checks]
    B --> C[Performance Monitoring]
    C --> D[Scenario Detection]
    D --> E{Scenarios Detected?}
    E -->|Yes| F[Impact Assessment]
    E -->|No| G[Continue Monitoring]
    F --> H[Generate Recommendations]
    H --> I{Auto-Adaptation Enabled?}
    I -->|Yes| J[Apply Adjustments]
    I -->|No| K[Manual Review Required]
    J --> L[Update Model]
    K --> L
    L --> M[Generate Reports]
    M --> N[Send Alerts]
```

## 🚨 Alert Management

### Alert Levels
- **Info**: Minor deviations, informational only
- **Warning**: Performance degradation detected, monitoring required
- **Critical**: Immediate action required, model accuracy compromised

### Notification Channels
- **Email**: Detailed reports with metrics and recommendations
- **Dashboard**: Real-time visual alerts and status updates
- **Slack/Teams**: Instant notifications for critical issues
- **PagerDuty**: Escalation for critical production issues

## 🔐 Security & Compliance

### Data Protection
- Encryption at rest and in transit
- Access control and authentication
- Audit logging for all operations
- Data retention policies (7-year compliance)

### Model Governance
- Model versioning and lineage tracking
- Change approval workflows
- Performance audit trails
- Rollback capabilities

## 📈 Monitoring Dashboard

The framework provides comprehensive dashboards showing:

- **Model Performance Trends**: Historical accuracy metrics
- **Scenario Detection Status**: Active scenarios and their impacts
- **Data Quality Metrics**: Completeness, consistency, timeliness
- **Capacity Planning Insights**: Forecast vs. actual analysis
- **Alert Summary**: Current alerts and resolution status

## 🛠️ Advanced Features

### Model Ensemble Support
- Combine multiple model predictions
- Weighted averaging based on performance
- Automatic model selection

### A/B Testing Framework
- Compare model versions in production
- Statistical significance testing
- Gradual rollout capabilities

### Custom Scenario Templates
- Define organization-specific scenarios
- Configurable monitoring rules
- Impact assessment templates

## 📚 API Reference

### Core Classes

#### `ARIMAHandler`
```python
# Initialize ARIMA model
model = ARIMAHandler(model_id, config)

# Train model
model.fit(data, target_column, exog_columns=None)

# Generate predictions
forecast = model.predict(steps, exog_data=None)

# Evaluate performance
metrics = model.evaluate(actual_data, predicted_data)
```

#### `PerformanceMonitor`
```python
# Initialize monitor
monitor = PerformanceMonitor(monitor_id, config)

# Run monitoring
results = monitor.run_monitoring(data, model_id=model_id)

# Check thresholds
alerts = monitor.check_thresholds(results)
```

#### `ScenarioHandler`
```python
# Initialize scenario handler
handler = ScenarioHandler(config)

# Register known scenario
handler.register_scenario(scenario_id, scenario_config)

# Detect changes
scenarios = handler.detect_scenario_changes(current_data, historical_data, predictions)

# Assess impact
impact = handler.assess_scenario_impact(scenario, model_data)
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🆘 Support

For support and questions:
- 📧 Email: data-science-team@company.com
- 📖 Documentation: [Full Documentation](docs/)
- 🐛 Issues: [GitHub Issues](issues/)
- 💬 Discussions: [GitHub Discussions](discussions/)

## 🙏 Acknowledgments

- Built for Citi Contact Centre capacity planning requirements
- Designed with input from data science and operations teams
- Follows industry best practices for MLOps and model governance
