# Crucible - GPU-Vectorized Monte Carlo Risk Engine

A multi-asset Monte Carlo risk simulation engine built in PyTorch, calibrated to real market data. Combines Cholesky-correlated asset simulation, antithetic variance reduction, Bayesian bootstrap parameter uncertainty, and a statistical backtest monitor for detecting model risk.

## What it does

- Simulates correlated price paths for a 3-stock portfolio (AAPL, MSFT, TSLA) using real historical data (2022–2024) to calibrate drift, volatility, and correlation
- Runs the simulation fully vectorized in PyTorch (no Python loops over paths), so it scales to 100,000+ paths quickly and can run on GPU
- Applies antithetic variates to reduce estimator variance
- Uses Bayesian bootstrap resampling to propagate parameter uncertainty (not just sampling uncertainty) into VaR/CVaR estimates
- Includes a rolling backtest monitor that statistically flags when realized breach frequency deviates from the model's stated confidence level

## Files

- crucible_dev.ipynb - main notebook, full pipeline (data, simulation, variance reduction, bootstrap, backtest). Runs on CPU by default.
- crucible_gpu_benchmark.ipynb - same core simulation run on Google Colab with a GPU enabled, confirming cuda execution and benchmarking 100,000 paths in ~0.32s.

## Notes

- Parameters (drift, volatility, correlation) are calibrated from real historical returns, not fixed placeholders.
- Variance reduction and speedup numbers reflect this specific setup (single-horizon, portfolio-level comparison) - gains vary with model complexity in general.
- This is an independent learning/portfolio project, not a production system.

## Stack

Python, PyTorch, NumPy, SciPy, yfinance
