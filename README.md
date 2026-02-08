# Airline Passenger Demand Forecasting using ARIMA

## Project Overview

This project demonstrates end-to-end time series forecasting using ARIMA (AutoRegressive Integrated Moving Average) methodology to predict airline passenger demand. The project specifically addresses the challenge of non-stationary data with trend and seasonality.

## Problem Context

An airline company needs to forecast monthly passenger demand using historical data. The data exhibits:
- Long-term growth trend
- Seasonal patterns
- Non-stationary behavior

The goal is to properly handle non-stationarity and build a reliable ARIMA forecasting model.

## Project Structure

```
.
├── airline_forecasting_arima.py    # Main Python script with complete analysis
├── requirements.txt                 # Python dependencies
├── README.md                        # Project documentation
└── outputs/                         # Generated visualizations (created on run)
    ├── 01_original_timeseries.png
    ├── 02_differencing.png
    ├── 03_acf_pacf.png
    ├── 04_diagnostics.png
    └── 05_forecast.png
```

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup

1. Clone or download this project

2. Install required packages:
```bash
pip install -r requirements.txt
```

## Usage

Run the complete analysis:
```bash
python airline_forecasting_arima.py
```

The script will:
1. Load and visualize the airline passenger dataset
2. Perform stationarity tests (ADF test)
3. Apply differencing to achieve stationarity
4. Identify ARIMA parameters using ACF/PACF plots
5. Build and fit ARIMA(1,1,1) model
6. Perform diagnostic checks on residuals
7. Generate forecasts for test period and future months
8. Calculate performance metrics (MAE, RMSE, MAPE)
9. Save all visualizations as PNG files

## Methodology

### 1. Data Loading & Understanding
- Dataset: Monthly airline passengers (1949-1960)
- 144 observations with clear trend and seasonality

### 2. Stationarity Check
- Augmented Dickey-Fuller (ADF) test
- Confirms non-stationary behavior
- p-value interpretation and hypothesis testing

### 3. Data Preprocessing
- First-order differencing to remove trend
- Re-test for stationarity
- Achieve stationary series (d=1)

### 4. ARIMA Parameter Selection
- ACF plot analysis for MA order (q)
- PACF plot analysis for AR order (p)
- Selected model: ARIMA(1, 1, 1)

### 5. Model Building
- Train/test split (85%/15%)
- Fit ARIMA model using statsmodels
- Analyze model summary and coefficients

### 6. Model Diagnostics
- Residual analysis
- Check for white noise behavior
- Verify normality assumption
- ACF of residuals

### 7. Forecasting
- Forecast test period
- Generate 12-month future forecast
- Visualize predictions vs actuals

### 8. Model Evaluation
- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- MAPE (Mean Absolute Percentage Error)

## Key Results

The ARIMA(1,1,1) model successfully:
- Handles non-stationary data through differencing
- Captures autoregressive patterns
- Provides reliable forecasts with acceptable accuracy
- Satisfies diagnostic assumptions

## Business Impact

Accurate passenger demand forecasting enables:
- **Aircraft Planning**: Optimize fleet size and allocation
- **Staffing**: Schedule crew and ground staff efficiently
- **Route Scheduling**: Add/reduce flights based on demand
- **Revenue Management**: Dynamic pricing and inventory optimization
- **Financial Planning**: Budget forecasting and cash flow management

## Technical Details

### Libraries Used
- **pandas**: Data manipulation and time series handling
- **numpy**: Numerical computations
- **matplotlib**: Data visualization
- **statsmodels**: ARIMA modeling and statistical tests
- **scikit-learn**: Performance metrics
- **scipy**: Statistical functions

### Model Specifications
- Model: ARIMA(1, 1, 1)
- p=1: One autoregressive term
- d=1: First-order differencing
- q=1: One moving average term

## Output Files

All visualizations are saved as high-resolution PNG files (300 DPI) suitable for PDF reports:

1. **01_original_timeseries.png**: Raw data with trend and seasonality
2. **02_differencing.png**: Before/after differencing comparison
3. **03_acf_pacf.png**: Autocorrelation plots for parameter selection
4. **04_diagnostics.png**: Residual analysis (4-panel diagnostic plot)
5. **05_forecast.png**: Historical data with forecasts

## Academic Context

This project is suitable for:
- Time series analysis coursework
- Data science portfolio projects
- Statistical forecasting demonstrations
- PDF report submissions

## Limitations

- Univariate analysis (doesn't include external factors)
- Assumes historical patterns continue
- Basic ARIMA (not seasonal ARIMA/SARIMA)
- Limited to linear relationships

## Future Enhancements

- Implement SARIMA for explicit seasonal modeling
- Add exogenous variables (economic indicators, fuel prices)
- Compare with other forecasting methods (Prophet, LSTM)
- Implement rolling forecast validation
- Add confidence intervals to forecasts

## Author

Data Science Team  
February 2026

## License

This project is for educational purposes.

## References

- Box, G. E. P., & Jenkins, G. M. (1976). Time Series Analysis: Forecasting and Control
- Hyndman, R. J., & Athanasopoulos, G. (2021). Forecasting: Principles and Practice
- Statsmodels Documentation: https://www.statsmodels.org/
