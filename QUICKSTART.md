# Quick Start Guide
## Airline Passenger Demand Forecasting using ARIMA

### Installation (2 minutes)

1. **Install Python packages:**
```bash
pip install pandas numpy matplotlib statsmodels scikit-learn scipy
```

2. **Verify installation:**
```bash
python -c "import pandas, numpy, matplotlib, statsmodels; print('All packages installed successfully!')"
```

### Running the Project (< 1 minute)

**Execute the complete analysis:**
```bash
python airline_forecasting_arima.py
```

**Expected output:**
- Console output with detailed analysis steps
- 5 PNG visualization files saved to current directory

### Output Files

After running, you'll have:

1. **01_original_timeseries.png** - Original data with trend and seasonality
2. **02_differencing.png** - Before/after differencing comparison  
3. **03_acf_pacf.png** - ACF and PACF plots for parameter selection
4. **04_diagnostics.png** - 4-panel residual diagnostic plots
5. **05_forecast.png** - Historical data with forecasts

### Understanding the Output

**Console Output Sections:**
1. Data loading and exploration
2. Stationarity check (ADF test)
3. Differencing transformation
4. ARIMA parameter selection
5. Model building and summary
6. Diagnostic checks
7. Forecasting results
8. Model evaluation metrics
9. Conclusion and business impact

**Key Metrics to Look For:**
- **ADF p-value:** Should be < 0.05 after differencing (stationary)
- **MAPE:** Should be < 10% for excellent accuracy
- **Residual ACF:** Should show no significant autocorrelation

### Creating PDF Report

**Option 1: Convert Markdown to PDF**
```bash
# Using pandoc (if installed)
pandoc REPORT.md -o Airline_Forecasting_Report.pdf

# Or use online converter: https://www.markdowntopdf.com/
```

**Option 2: Manual Assembly**
1. Open REPORT.md in any markdown viewer
2. Print to PDF or export as PDF
3. Include the 5 PNG visualization files

**Option 3: Jupyter Notebook**
```bash
# Convert script to notebook format
jupyter nbconvert --to notebook --execute airline_forecasting_arima.py
```

### Customization

**Change forecast horizon:**
```python
# In airline_forecasting_arima.py, line ~450
future_steps = 24  # Change from 12 to 24 months
```

**Modify ARIMA parameters:**
```python
# In airline_forecasting_arima.py, line ~380
model = ARIMA(train_data, order=(2, 1, 2))  # Try different p, d, q
```

**Adjust train/test split:**
```python
# In airline_forecasting_arima.py, line ~370
train_size = int(len(df) * 0.80)  # Change from 0.85 to 0.80
```

### Troubleshooting

**Issue: ModuleNotFoundError**
```bash
# Solution: Install missing package
pip install <package_name>
```

**Issue: Plots not displaying**
```bash
# Solution: Check if files are saved
dir *.png  # Windows
ls *.png   # Mac/Linux
```

**Issue: Memory error**
```bash
# Solution: Close other applications
# The script uses minimal memory (~100MB)
```

### Next Steps

1. **Review the output** - Check console output and visualizations
2. **Read REPORT.md** - Comprehensive explanation of methodology
3. **Experiment** - Try different ARIMA parameters
4. **Extend** - Add your own data or implement SARIMA

### Support

For questions or issues:
- Check README.md for detailed documentation
- Review REPORT.md for methodology explanation
- Examine code comments in airline_forecasting_arima.py

### Project Structure

```
.
├── airline_forecasting_arima.py    # Main analysis script
├── requirements.txt                 # Python dependencies
├── README.md                        # Full documentation
├── REPORT.md                        # PDF-ready report
├── QUICKSTART.md                    # This file
└── outputs/                         # Generated visualizations
    ├── 01_original_timeseries.png
    ├── 02_differencing.png
    ├── 03_acf_pacf.png
    ├── 04_diagnostics.png
    └── 05_forecast.png
```

---

**Total Time: 3 minutes from installation to results!**
