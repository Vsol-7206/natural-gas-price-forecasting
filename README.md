# Natural Gas Price Forecasting

When might it make sense to inject gas into storage and withdraw it later? This case study explores whether a monthly price model can help an analyst identify candidate months for a closer look. It builds on a forecasting exercise from the J.P. Morgan Quantitative Research job simulation on Forage.

## Approach

The model uses a degree-two polynomial regression with elapsed months, sine and cosine terms for annual seasonality, and calendar quarter. It compares the forecast with a seasonal baseline that uses the observed price from the same month a year earlier. The final 12 months are held out as a single forecast window. After evaluation, the model is refitted on the full series to produce the next 12 monthly estimates.

## Results on the simulation input

The evaluation used 36 monthly observations from October 2020 to September 2023 for training and 12 from October 2023 to September 2024 for testing. Errors are in the input price units.

| Model | MAE | RMSE |
| --- | ---: | ---: |
| Same month last year | 0.567 | 0.627 |
| Polynomial regression | 0.242 | 0.269 |

The model reduced MAE by about 57% in this holdout. One forecast window is too small to establish that the improvement holds across market regimes. The polynomial trend can also extrapolate poorly if fundamentals change. The output reports point forecasts because the original constant-width residual band was not calibrated for a 12-month forecast.

For a storage decision, an analyst would compare the estimated seasonal spread with storage fees, losses and the injection and withdrawal limits. The spread is a starting point for screening months. Valuing a contract would require a market forward curve and the specific contract terms.

## Run the project

```bash
python -m pip install -r requirements.txt
python forecast.py
python forecast.py /path/to/prices.csv
```

Running without a CSV uses a seeded synthetic series to demonstrate the workflow. For your own data, supply a CSV with `Dates` and `Prices` columns and one observation per month. The script prints holdout metrics and saves a forecast chart and CSV in `outputs/`. The original simulation data and its charts are excluded because public redistribution permission was not verified.

![Synthetic demo showing monthly observations and a twelve-month forecast](assets/forecast-demo.png)
