# Machine Learning DAX Index

Rules-based, monthly-rebalanced stock-selection indices on the DAX 40 (German equity index), backtested walk-forward against an equal-weight and the actual (cap-weighted) DAX 40 benchmark.

Each month, every selection rule scores the current constituents; the **top 10** are held equal-weighted until the next rebalance, and transaction costs are charged on turnover. Three selection rules run through the identical methodology:

| Index | Selection rule |
| --- | --- |
| `ML DAX 10 (RandomForest)` | Random Forest predicting each stock's forward 21-trading-day return |
| `ML DAX 10 (XGBoost)` | XGBoost predicting each stock's forward 21-trading-day return |
| `DAX 10 (Momentum 12-1)` | Classic 12-1 momentum: return from 12 months ago to 1 month ago. No training; the non-ML baseline that answers "is machine learning adding anything?" |

## Results (Feb 2019 – Jul 2026)

| | Momentum 12-1 | Random Forest | XGBoost | Equal-weight DAX | DAX 40 |
| --- | --- | --- | --- | --- | --- |
| Annual return | 23.9% | 14.7% | 14.3% | 13.7% | 11.6% |
| Annual volatility | 20.4% | 22.8% | 21.7% | 18.9% | 19.4% |
| Sharpe (rf = 0) | 1.17 | 0.64 | 0.66 | 0.72 | 0.60 |
| Max drawdown | -41.3% | -39.2% | -43.5% | -39.9% | -38.8% |
| Information ratio vs DAX | 1.12 | 0.28 | 0.27 | 0.45 | – |
| Avg two-way turnover / month | 42% | 84% | 109% | – | – |

All figures are net of 10 bps transaction costs and measured over the same window. See the Q&A below for the caveats, especially survivorship bias, which flatters momentum in particular.

## How it works

1. **Data download**: daily OHLCV data for the DAX 40 constituents plus the `^GDAXI` index, pulled via `yfinance` from 2015-01-01 onward. Tickers that fail to download (usually because of Yahoo rate limits) are retried automatically.
2. **Feature engineering**: for each stock:
   - Trailing returns: `ret_21d`, `ret_63d`, `ret_126d`, `ret_252d`
   - Annualized rolling volatility: `vol_21d`, `vol_63d`, `vol_126d`, `vol_252d`
   - `beta_63d`: 63-day rolling beta vs. the DAX
   - `drawdown_252d`: drawdown from the trailing 252-day high
   - `volume_zscore`: 21-day volume z-score
3. **Target**: forward 21-trading-day return per stock (used by the ML models only).
4. **Purged walk-forward backtest**: at each month-end rebalance from 2019 onward:
   - The ML models are retrained from scratch on a trailing 4-year window. **The training data is purged.** A row dated *t* has a label that depends on the price at *t + 21*, so only rows with *t* at least 21 trading days before the rebalance date are used. Without the purge, the most recent labels overlap the holding period and leak future returns into the model. An earlier, unpurged version of this project reported a 72% annual return for XGBoost purely because of this leak.
   - The 10 highest-scoring stocks are selected and equal-weighted.
   - Transaction costs (10 bps on two-way turnover) are deducted on the rebalance day.
5. **Benchmarks**: an equal-weight portfolio of the universe (this separates the effect of selection from the effect of weighting) and the actual DAX 40.
6. **Output**: a €100 growth chart, a performance table (absolute and relative-to-DAX statistics), and per-strategy CSVs of daily returns and monthly selections.

## Code structure

| Class | Responsibility |
| --- | --- |
| `Config` | All tunable parameters |
| `MarketDataLoader` | Downloads price/volume data (with retries), reshapes to long format, computes rolling DAX beta |
| `FeatureEngineer` | Builds all model features and the forward-return target |
| `BaseModel` | Shared interface: `score()` each stock, `select()` the top N; trains first if `requires_training` |
| `RandomForestModel` / `XGBoostModel` | ML selection rules (`sklearn` / `xgboost` regressors) |
| `MomentumModel` | 12-1 momentum rule, with no training |
| `Backtester` | Purged walk-forward monthly rebalancing loop; works with **any** `BaseModel` |
| `BenchmarkBuilder` | Equal-weight benchmark |
| `PerformanceAnalyzer` | Return, risk, tracking error and information ratio on a common date window |
| `ResultsPlotter` | Wealth curves for any number of series on one chart |
| `MLDaxPipeline` | Orchestrates: data → features → backtest per model → benchmarks → stats → plot |

## Requirements

Python 3.9+ with `yfinance`, `pandas`, `numpy`, `matplotlib`, `scikit-learn` and `xgboost`:

```
pip install yfinance pandas numpy matplotlib scikit-learn xgboost
```

## Usage

```
python Index_analysis.py
```

To run a single model:

```python
from Index_analysis import Config, MLDaxPipeline, MomentumModel

config = Config()
pipeline = MLDaxPipeline(config)
results, selections = pipeline.run_model(MomentumModel(config.features, config.top_n))
```

## Outputs

All outputs are written next to the script.

| File | Description |
| --- | --- |
| `ml_dax_backtest.pdf` | €100 invested in each strategy vs. equal-weight DAX vs. actual DAX |
| `ml_dax_performance.csv` | Performance comparison table |
| `ml_dax_results_<Model>.csv` | Daily strategy, equal-weight and DAX returns (`Momentum`, `RandomForest`, `XGBoost`) |
| `ml_dax_selections_<Model>.csv` | The 10 stocks selected and the turnover at each monthly rebalance |

## Configuration

Parameters live in the `Config` class at the top of `Index_analysis.py`:

| Parameter | Default | Description |
| --- | --- | --- |
| `tickers` | 38 DAX 40 constituents | Universe (36 currently download; see the Q&A) |
| `benchmark_ticker` | `^GDAXI` | Benchmark index |
| `start_date` / `end_date` | `2015-01-01` / `2026-08-01` | Historical data range |
| `top_n` | `10` | Number of stocks held each month |
| `transaction_cost_bps` | `10` | Cost in basis points on two-way turnover |
| `min_train_date` | `2019-01-01` | First eligible rebalance date |
| `train_lookback_years` | `4` | Trailing training window for the ML models |
| `target_horizon` | `21` | Forward-return horizon in trading days; also sets the length of the purge |

Model hyperparameters live in each model's `_build_model()` and can be overridden with kwargs, e.g. `RandomForestModel(config.features, config.top_n, n_estimators=1000)`.

## Disclaimer

This project is for research and educational purposes only. It does not constitute financial advice, and past backtested performance is not indicative of future results.

## Q&A

**Q. Does this backtest suffer from survivorship bias?**

Yes. The ticker list is the *current* DAX 40, so the backtest only selects from companies that are in the index today, including at times before they joined. This flatters every strategy, and **momentum most of all**. Its two most-held stocks, Rheinmetall and Commerzbank, were not DAX constituents for much of 2019–2023 (Rheinmetall joined in 2023, and Commerzbank was out of the index from 2018 to 2023). Their later rallies are part of why they are in today's index. The momentum result should therefore be read as an upper bound. Fixing this properly needs point-in-time constituent data, which `yfinance` doesn't provide.

**Q. Why does the simple momentum rule beat the ML models?**

The ML models predict a noisy one-month return from 11 price-based features. Their edge over the equal-weight benchmark is small, and they trade twice as much as momentum. Their results are also sensitive to small specification changes: removing one redundant feature (`distance_52w_high`, which was exactly `-drawdown_252d`) moved XGBoost from about 16.6% to about 14.9% a year over the same window. Momentum is a single, stable, well-documented factor. Part of its lead also comes from survivorship bias (see above).

**Q. Can this be extended to other markets or indices?**

Yes. Swap `tickers` and `benchmark_ticker` (e.g. `^GSPC`, `^FTSE`), using the exchange suffix yfinance expects (`.PA`, `.L`, ...). Everything else is index-agnostic. Scale `top_n` with the size of the universe.

**Q. Can I add another selection rule?**

Subclass `BaseModel`. For an ML model, implement `_build_model()` to return any estimator with `.fit()` / `.predict()`. For a rule-based index, set `requires_training = False` and implement `score()`, as `MomentumModel` does. Then add an instance to the `models` list in `main()`.

**Q. Some stocks show a "no data" warning. Does it break the backtest?**

No. Failed tickers are retried twice; any still missing are excluded and listed. Currently `BRE.DE` (Brenntag) and `1COV.DE` (Covestro, taken over and delisted in 2025) don't resolve on Yahoo, so the effective universe is 36 stocks.

If you have any other questions, email me and I will get back to you.
