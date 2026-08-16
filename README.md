# Machine Learning DAX Index

A machine-learning stock selection strategy for the DAX 40 (German equity index), backtested against an equal-weight and the actual DAX 40 benchmark.

Each month, a Random Forest model is retrained on trailing return, volatility, beta, drawdown, and volume features to predict 21-trading-day forward returns for the DAX 40 constituents. The **top 10** predicted stocks are held equal-weighted until the next rebalance.

## How it works

1. **Data download** — Daily OHLCV data for all current DAX 40 constituents plus the `^GDAXI` index are pulled via `yfinance` from 2015-01-01 onward.
2. **Feature engineering** — For each stock, the following features are computed:
   - Trailing returns: `ret_21d`, `ret_63d`, `ret_126d`, `ret_252d`
   - Annualized rolling volatility: `vol_21d`, `vol_63d`, `vol_126d`, `vol_252d`
   - `beta_63d` — 63-day rolling beta vs. the DAX
   - `drawdown_252d` — drawdown from the trailing 252-day high
   - `distance_52w_high` — distance from the 52-week high
   - `volume_zscore` — 21-day volume z-score
3. **Target** — Forward 21-trading-day return per stock.
4. **Monthly backtest** — At each month-end rebalance date (starting 2019 since 2015-2019 is training data, using a trailing 4-year training window):
   - A `RandomForestRegressor` (500 trees, max depth 8) is trained on historical data.
   - The 10 stocks with the highest predicted return are selected and equal-weighted.
   - Transaction costs (10 bps, applied to portfolio turnover) are deducted on rebalance.
5. **Benchmarks** — The strategy is compared against:
   - An equal-weight portfolio of all DAX 40 constituents
   - The actual (cap-weighted) DAX 40 index
6. **Output** — Cumulative €100 growth chart, performance statistics (total/annual return, volatility, Sharpe ratio, max drawdown), and CSVs of results and monthly stock selections.

## Requirements

- Python 3.9+
- `yfinance`
- `pandas`
- `numpy`
- `matplotlib`
- `scikit-learn`

Install dependencies:

```bash
pip install yfinance pandas numpy matplotlib scikit-learn
```

## Usage

```bash
python Index_analysis.py
```

This will:
1. Download price/volume data for the DAX 40 tickers and the DAX index.
2. Engineer features and run the monthly walk-forward backtest.
3. Print performance statistics to the console.
4. Save a comparison chart and results to disk.

## Outputs

| File | Description |
|---|---|
| `ml_dax_backtest.pdf` | Chart of €100 invested in the ML strategy vs. equal-weight DAX 40 vs. actual DAX 40 |
| `ml_dax_results.csv` | Daily returns and cumulative portfolio values for all three series |
| `ml_dax_selections.csv` | The 10 stocks selected at each monthly rebalance date |

## Configuration

Key parameters can be adjusted at the top of `Index_analysis.py`:

| Parameter | Default | Description |
|---|---|---|
| `tickers` | 39 DAX 40 constituents | Universe of stocks used |
| `start_date` / `end_date` | `2015-01-01` / `2026-08-01` | Historical data range |
| `top_n` | `10` | Number of stocks held each month |
| `transaction_cost_bps` | `10` | Transaction cost in basis points, applied to turnover |
| `rebalance_frequency` | `"me"` (month-end) | Rebalance schedule |

## Disclaimer

This project is for research and educational purposes only. It does not constitute financial advice, and past backtested performance is not indicative of future results.

## Q&A

Q. Does this backtest suffer from survivorship bias?

Yes. The tickers list is the current DAX 40 composition, so the backtest only ever selects from companies that are still in the index today. Stocks that were delisted, went bankrupt, or were dropped from the index during the 2019–2026 backtest window (e.g. due to acquisition or falling market cap) never enter the training or selection universe, even during the years they were actually current constituents. In practice this means both the ML strategy and the "Equal Weight DAX 40" benchmark are somewhat flattered, since the worst-case outcomes (delistings, bankruptcies) are excluded by construction. A proper fix would require a point-in-time constituent list showing DAX 40 membership as of each historical date, which isn't available from yfinance and would need a separate data source.

Q. Can this be extended to other markets/indices?

Yes the structure is deliberately generic. To adapt it to another index (e.g. the S&P 500, FTSE 100, or CAC 40):

Swap the tickers list for the target index's constituents (using the correct exchange suffix yfinance expects, e.g. .PA for Paris, .L for London).
Replace the download_dax() ticker (^GDAXI) with the relevant benchmark index (e.g. ^GSPC for S&P 500, ^FTSE for FTSE 100).
The feature engineering, beta calculation, model training, and backtest logic are all index-agnostic and don't need to change.
Be mindful of top_n relative to universe size 10 out of 39 is a fairly concentrated ~26% selection; for a much larger index like the S&P 500 you may want to scale top_n up, or you'll be selecting an extremely small slice of the universe.
Same survivorship bias caveat applies to any market the constituent list is current, not historical.

Meanwhile I will work on extending this model further to a more complex model that can be applied without the survivorship bias concern.

Q. Some stocks show a "no data" warning during download what causes that, and does it break the backtest?

The download() function checks for tickers that come back empty or entirely missing from Yahoo Finance and prints a WARNING: no data for ... message rather than failing silently. This usually happens because:

A ticker changed its symbol (e.g. after a rename, spin-off, or relisting) and the old symbol no longer resolves.
Yahoo Finance has gaps or rate-limits the request for a particular ticker.
A constituent was only recently added to the DAX 40 and doesn't have data going back to start_date.

It doesn't break the run — data_transform() drops rows with missing Close prices, so affected tickers are simply excluded from that period rather than crashing the script. The trade-off is that the model's training/selection universe for those dates is smaller than the full 38-ticker list. If you see this warning, it's worth spot-checking the flagged ticker symbol directly on Yahoo Finance to confirm whether it's a temporary data gap or a permanently stale symbol that needs updating in the tickers list.

If you have any other questions that may not be answered, shoot me an email and I will get back to you.
