"""Evaluate monthly natural gas price forecasts and plot a 12-month outlook."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures


def features(months, origin):
    elapsed = months.asi8 - origin.ordinal
    angle = 2 * np.pi * months.month / 12
    return np.column_stack((elapsed, np.sin(angle), np.cos(angle), months.quarter))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, help="Monthly CSV with Dates and Prices")
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    if args.csv:
        data = pd.read_csv(args.csv)
        months = pd.PeriodIndex(pd.to_datetime(data["Dates"], format="mixed"), freq="M")
        prices = pd.Series(pd.to_numeric(data["Prices"]).to_numpy(), index=months).sort_index()
        label = "Input series"
    else:
        months = pd.period_range("2018-01", periods=72, freq="M")
        t = np.arange(len(months))
        noise = np.random.default_rng(42).normal(0, 0.3, len(t))
        prices = pd.Series(8 + 0.035 * t + 0.8 * np.cos(2 * np.pi * t / 12) + noise, index=months)
        label = "Synthetic demo"

    if (len(prices) < 36 or prices.index.hasnans or not np.isfinite(prices).all()
            or not prices.index.equals(pd.period_range(prices.index[0], periods=len(prices), freq="M"))):
        parser.error("Provide at least 36 consecutive months with one finite price per month.")

    X = features(prices.index, prices.index[0])
    train, test = prices.iloc[:-12], prices.iloc[-12:]
    model = make_pipeline(PolynomialFeatures(degree=2, include_bias=False), LinearRegression())
    model.fit(X[:-12], train)
    predictions = {
        "Seasonal naive (same month last year)": train.iloc[-12:].to_numpy(),
        "Polynomial regression": model.predict(X[-12:]),
    }
    print(f"{label} | Train: {train.index[0]} to {train.index[-1]} | "
          f"Holdout: {test.index[0]} to {test.index[-1]}")
    for name, predicted in predictions.items():
        print(f"{name}: MAE {mean_absolute_error(test, predicted):.3f}, "
              f"RMSE {np.sqrt(mean_squared_error(test, predicted)):.3f}")

    future = pd.period_range(prices.index[-1] + 1, periods=12, freq="M")
    model.fit(X, prices)
    projected = model.predict(features(future, prices.index[0]))
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"month": future.astype(str), "forecast": projected}).to_csv(
        args.output / "forecast.csv", index=False
    )
    fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    ax.plot(prices.index.to_timestamp(), prices, label="Observed")
    ax.plot(future.to_timestamp(), projected, "--", label="12-month forecast")
    ax.axvline(test.index[0].start_time, color="gray", linestyle=":", label="Holdout start")
    ax.set(title=f"Monthly natural gas price outlook | {label}", ylabel="Price (input units)")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.savefig(args.output / "forecast.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
