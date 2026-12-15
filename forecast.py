"""Evaluate monthly natural gas price forecasts and plot a 12-month outlook."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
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
    print(f"{label} | Forecast origin: {prices.index[-1]}")
    print("Rolling evaluation starts with 24 training months. Positive bias means overprediction.")
    y = prices.to_numpy()
    horizons = (1, 3, 6, 12)
    errors = {horizon: [] for horizon in horizons}
    names = ("Linear seasonal", "Polynomial", "Last price", "Same month last year")
    for end in range(24, len(y)):
        linear = LinearRegression().fit(X[:end, :3], y[:end])
        polynomial = make_pipeline(PolynomialFeatures(degree=2, include_bias=False), LinearRegression())
        polynomial.fit(X[:end], y[:end])
        for horizon in horizons:
            target = end + horizon - 1
            if target >= len(y):
                break
            estimates = np.array([
                linear.predict(X[[target], :3])[0],
                polynomial.predict(X[[target]])[0],
                y[end - 1],
                y[target - 12],
            ])
            errors[horizon].append(estimates - y[target])

    for horizon, values in errors.items():
        print(f"\n{horizon}-month horizon ({len(values)} origins)")
        for name, residuals in zip(names, np.asarray(values).T):
            print(f"{name}: MAE {np.abs(residuals).mean():.3f}, "
                  f"RMSE {np.sqrt(np.square(residuals).mean()):.3f}, "
                  f"bias {residuals.mean():+.3f}")

    future = pd.period_range(prices.index[-1] + 1, periods=12, freq="M")
    model = LinearRegression().fit(X[:, :3], y)
    projected = model.predict(features(future, prices.index[0])[:, :3])
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"month": future.astype(str), "forecast": projected}).to_csv(
        args.output / "forecast.csv", index=False
    )
    fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    ax.plot(prices.index.to_timestamp(), prices, label="Observed")
    ax.plot(future.to_timestamp(), projected, "--", label="12-month forecast")
    ax.axvline(prices.index[-1].start_time, color="gray", linestyle=":", label="Forecast origin")
    ax.set(title=f"Monthly natural gas price outlook | {label}", ylabel="Price (input units)")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.savefig(args.output / "forecast.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
