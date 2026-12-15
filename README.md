# Natural Gas Price Forecasting

When might it make sense to inject gas into storage and withdraw it later? This case study explores whether a monthly price model can help an analyst identify candidate months for a closer look. It builds on a forecasting exercise from the J.P. Morgan Quantitative Research job simulation on Forage.

## Approach

The forecast uses a linear time trend and one annual sine/cosine pair. Expanding training windows start with 24 monthly observations and compare the linear seasonal model with the original quadratic regression, the last observed price, and the price from the same month last year. Each forecast uses only observations available at its origin.

The script reports MAE, RMSE, and signed bias at 1, 3, 6, and 12 months. It fits the final model on all observations and issues 12 monthly point forecasts from the last observed month.

## Results on the simulation input

On 48 monthly observations from October 2020 through September 2024, the linear seasonal model had the lowest MAE and RMSE at each tested horizon. At 12 months, errors across 13 rolling origins were:

| Model | MAE | RMSE |
| --- | ---: | ---: |
| Linear seasonal | 0.161 | 0.210 |
| Quadratic regression | 0.276 | 0.344 |
| Last observed price | 0.577 | 0.633 |
| Same month last year | 0.577 | 0.633 |

The series covers four annual cycles, and the rolling windows overlap. These results describe this dataset. The forecast omits uncertainty bands because coverage was not independently calibrated.

For a storage decision, an analyst would compare the estimated seasonal spread with storage fees, losses and the injection and withdrawal limits. The spread is a starting point for screening months. Valuing a contract would require a market forward curve and the specific contract terms.

## Run the project

```bash
python -m pip install -r requirements.txt
python forecast.py
python forecast.py /path/to/prices.csv
```

Running without a CSV uses a seeded synthetic series to demonstrate the workflow. For your own data, supply a CSV with `Dates` and `Prices` columns and one observation per month. The script prints rolling forecast metrics and saves a forecast chart and CSV in `outputs/`. The original simulation data and its charts are excluded because public redistribution permission was not verified.
