"""
ML DAX INDEX
============

Rules-based, monthly-rebalanced DAX 40 stock-selection indices, backtested
walk-forward against an equal-weight and the cap-weighted DAX 40.

Each month every selection model scores the current constituents, the top N
are held equal-weight until the next rebalance, and transaction costs are
charged on turnover. Three selection rules share the exact same methodology:

- RandomForestModel : ML model predicting the forward 21-day return
- XGBoostModel      : ML model predicting the forward 21-day return
- MomentumModel     : classic 12-1 momentum rule (no training) - the
                      "is ML adding anything?" baseline

Pipeline classes:

- Config              : all tunable parameters
- MarketDataLoader    : downloads & reshapes price/volume data, computes DAX beta
- FeatureEngineer     : builds features + target column
- BaseModel           : shared fit / score / select interface
- Backtester          : purged walk-forward monthly backtest (works with any BaseModel)
- BenchmarkBuilder    : equal-weight DAX 40 benchmark
- PerformanceAnalyzer : return / risk / relative statistics
- ResultsPlotter      : wealth-curve plotting for any number of series
- MLDaxPipeline       : orchestrates the full run
"""

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor


# ============================================================
# CONFIGURATION
# ============================================================

class Config:
    tickers = [
        "ADS.DE", "AIR.DE", "ALV.DE", "BAS.DE", "BAYN.DE", "BEI.DE", "BMW.DE",
        "BRE.DE", "CBK.DE", "CON.DE", "1COV.DE", "DB1.DE", "DBK.DE", "DHL.DE",
        "DTE.DE", "DTG.DE", "ENR.DE", "EOAN.DE", "FRE.DE", "HEI.DE", "HEN3.DE",
        "IFX.DE", "MBG.DE", "MRK.DE", "MTX.DE", "MUV2.DE", "PUM.DE", "QIA.DE",
        "RHM.DE", "RWE.DE", "SAP.DE", "SRT3.DE", "SHL.DE", "SIE.DE", "SY1.DE",
        "VNA.DE", "VOW3.DE", "ZAL.DE",
    ]
    benchmark_ticker = "^GDAXI"

    start_date = "2015-01-01"
    end_date = "2026-08-01"

    features = [
        "ret_21d", "ret_63d", "ret_126d", "ret_252d",
        "vol_21d", "vol_63d", "vol_126d", "vol_252d",
        "beta_63d",
        "drawdown_252d",
        "volume_zscore",
    ]

    top_n = 10
    transaction_cost_bps = 10
    min_train_date = pd.Timestamp("2019-01-01")   # first eligible rebalance
    train_lookback_years = 4

    # Forward-return horizon of the target (trading days). Training rows are
    # purged so that every training label is fully realised by the rebalance date.
    target_horizon = 21

    download_retries = 2
    output_dir = Path(__file__).resolve().parent


# ============================================================
# DATA LOADING
# ============================================================

class MarketDataLoader:
    """Downloads price/volume data for the universe + benchmark and reshapes to long format."""

    def __init__(self, tickers, start_date, end_date, benchmark_ticker="^GDAXI",
                 retries=2):
        self.tickers = tickers
        self.start_date = start_date
        self.end_date = end_date
        self.benchmark_ticker = benchmark_ticker
        self.retries = retries
        self.benchmark = None

    def _download(self, tickers):
        return yf.download(
            tickers,
            start=self.start_date,
            end=self.end_date,
            auto_adjust=True,
            progress=False,
            group_by="column",
            multi_level_index=True,
        )

    def _missing(self, data):
        if data.empty:
            return list(self.tickers)
        close = data["Close"]
        return [t for t in self.tickers if t not in close.columns or close[t].dropna().empty]

    def download_universe(self):
        """Downloads the universe, retrying tickers that fail transiently (Yahoo rate limits)."""
        print("Downloading data...")
        data = self._download(self.tickers)

        for attempt in range(self.retries):
            missing = self._missing(data)
            if not missing:
                break
            print(f"Retrying {len(missing)} ticker(s) (attempt {attempt + 1}): {', '.join(missing)}")
            time.sleep(2)
            retry = self._download(missing)
            if retry.empty:
                continue
            data = data.reindex(data.index.union(retry.index))
            for col in retry.columns:
                if col[1] in missing:
                    data[col] = retry[col]

        if data.empty:
            raise ValueError("No stock data was downloaded.")

        missing = self._missing(data)
        if missing:
            print(f"WARNING: no data for {', '.join(missing)} - excluded from the universe")

        return data.sort_index(axis=1)

    def download_benchmark(self):
        close = self._download(self.benchmark_ticker)["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]

        benchmark = close.rename("benchmark_close").to_frame()
        benchmark.index = pd.to_datetime(benchmark.index)
        benchmark["benchmark_return"] = benchmark["benchmark_close"].pct_change()

        self.benchmark = benchmark
        return benchmark

    @staticmethod
    def to_long_format(data):
        prices = data["Close"].stack().rename("Close")
        volumes = data["Volume"].stack().rename("Volume")

        df = pd.concat([prices, volumes], axis=1)
        df.index.names = ["Date", "Ticker"]
        df = df.dropna(subset=["Close"]).reset_index()
        df["Date"] = pd.to_datetime(df["Date"])

        df = df.sort_values(["Ticker", "Date"]).reset_index(drop=True)
        df["daily_return"] = df.groupby("Ticker")["Close"].pct_change()
        return df

    def add_beta(self, df, window=63):
        if self.benchmark is None:
            raise RuntimeError("Call download_benchmark() before add_beta().")

        df = df.merge(
            self.benchmark[["benchmark_return"]],
            left_on="Date", right_index=True, how="left",
        )
        df = df.sort_values(["Ticker", "Date"]).reset_index(drop=True)

        df[f"beta_{window}d"] = (
            df.groupby("Ticker")
            .apply(
                lambda g: g["daily_return"].rolling(window).cov(g["benchmark_return"])
                / g["benchmark_return"].rolling(window).var(),
                include_groups=False,
            )
            .reset_index(level=0, drop=True)
        )
        return df.drop(columns="benchmark_return")

    def load(self):
        """Downloads everything and returns the merged long dataframe."""
        raw = self.download_universe()
        self.download_benchmark()
        return self.add_beta(self.to_long_format(raw))


# ============================================================
# FEATURE ENGINEERING
# ============================================================

class FeatureEngineer:
    def __init__(self, features, target_horizon=21):
        self.features = features
        self.target_horizon = target_horizon

    def transform(self, df):
        """Adds features and the forward-return target.

        Rows are kept as long as their features exist. The target is NaN for the
        final `target_horizon` days, so those rows are dropped only at training
        time - they are still used for selection and holding-period returns.
        """
        df = df.sort_values(["Ticker", "Date"]).copy()
        grouped = df.groupby("Ticker", group_keys=False)

        def rolling(col, window, stat):
            return (
                getattr(grouped[col].rolling(window), stat)()
                .reset_index(level=0, drop=True)
            )

        for window in (21, 63, 126, 252):
            df[f"ret_{window}d"] = grouped["Close"].pct_change(window)
            df[f"vol_{window}d"] = rolling("daily_return", window, "std") * np.sqrt(252)

        df["drawdown_252d"] = df["Close"] / rolling("Close", 252, "max") - 1

        volume_std = rolling("Volume", 21, "std").replace(0, np.nan)
        df["volume_zscore"] = (df["Volume"] - rolling("Volume", 21, "mean")) / volume_std

        df["target"] = grouped["Close"].shift(-self.target_horizon) / df["Close"] - 1

        return df.dropna(subset=self.features).reset_index(drop=True)


# ============================================================
# SELECTION MODELS
# ============================================================

class BaseModel:
    """Shared interface for selection rules: score every stock, hold the top_n."""

    name = "base"
    label_prefix = "ML DAX"
    requires_training = True

    def __init__(self, features, top_n, **model_kwargs):
        self.features = features
        self.top_n = top_n
        self.model_kwargs = model_kwargs
        self.model = None

    @property
    def label(self):
        return f"{self.label_prefix} {self.top_n} ({self.name})"

    def _build_model(self):
        raise NotImplementedError

    def fit(self, train_df):
        self.model = self._build_model()   # fresh estimator for every rebalance
        self.model.fit(train_df[self.features], train_df["target"])
        return self

    def score(self, current_df):
        return self.model.predict(current_df[self.features])

    def select(self, train_df, current_df):
        """Fits on train_df (if needed) and returns the top_n rows of current_df by score."""
        if self.requires_training:
            self.fit(train_df)
        current_df = current_df.assign(score=self.score(current_df))
        return current_df.nlargest(self.top_n, "score")


class RandomForestModel(BaseModel):
    name = "RandomForest"

    def _build_model(self):
        params = dict(
            n_estimators=500,
            max_depth=8,
            min_samples_leaf=10,
            max_features="sqrt",
            n_jobs=-1,
            random_state=42,
        )
        params.update(self.model_kwargs)
        return RandomForestRegressor(**params)


class XGBoostModel(BaseModel):
    name = "XGBoost"

    def _build_model(self):
        params = dict(
            n_estimators=500,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=10,
            n_jobs=-1,
            random_state=42,
        )
        params.update(self.model_kwargs)
        return XGBRegressor(**params)


class MomentumModel(BaseModel):
    """Classic 12-1 momentum: return from t-252 to t-21, skipping the last month.

    The most recent month is skipped because short-term returns tend to reverse.
    (1 + ret_252d) / (1 + ret_21d) - 1 equals Close[t-21] / Close[t-252] - 1.
    No training - it is a fixed rule, used as the non-ML baseline.
    """

    name = "Momentum"
    label_prefix = "DAX"
    requires_training = False

    def score(self, current_df):
        return (1 + current_df["ret_252d"]) / (1 + current_df["ret_21d"]) - 1

    @property
    def label(self):
        return f"{self.label_prefix} {self.top_n} ({self.name} 12-1)"


# ============================================================
# BACKTESTING
# ============================================================

class Backtester:
    """Purged walk-forward monthly-rebalance backtest. Works with any BaseModel."""

    def __init__(self, model, top_n, transaction_cost_bps, min_train_date,
                 train_lookback_years, target_horizon=21):
        self.model = model
        self.top_n = top_n
        self.transaction_cost_bps = transaction_cost_bps
        self.min_train_date = min_train_date
        self.train_lookback_years = train_lookback_years
        self.target_horizon = target_horizon

    @staticmethod
    def get_rebalance_dates(trading_dates):
        """Last trading day of each month."""
        return trading_dates.to_series().groupby(trading_dates.to_period("M")).max().tolist()

    def training_window(self, df, trading_dates, rebalance_date):
        """Rows usable for training at rebalance_date.

        Purge: a row dated t is labelled with the close at t + horizon, so only
        rows with t <= the trading day `target_horizon` days before rebalance_date
        have labels fully known at rebalance time. Without this the most recent
        labels overlap the holding period and leak future returns into the model.
        """
        pos = trading_dates.get_loc(rebalance_date)
        if pos < self.target_horizon:
            return df.iloc[0:0]
        purge_cutoff = trading_dates[pos - self.target_horizon]
        window_start = rebalance_date - pd.DateOffset(years=self.train_lookback_years)

        mask = (df["Date"] >= window_start) & (df["Date"] <= purge_cutoff)
        return df[mask].dropna(subset=["target"])

    def run(self, df):
        trading_dates = pd.DatetimeIndex(df["Date"].drop_duplicates().sort_values())
        rebalance_dates = self.get_rebalance_dates(trading_dates)

        period_returns = []
        selections = []
        previous_weights = {}

        for rebalance_date, next_date in zip(rebalance_dates[:-1], rebalance_dates[1:]):
            if rebalance_date < self.min_train_date:
                continue

            current = df[df["Date"] == rebalance_date]
            if len(current) < self.top_n:
                continue

            train = None
            if self.model.requires_training:
                train = self.training_window(df, trading_dates, rebalance_date)
                if train.empty:
                    continue

            print(f"[{self.model.name}] Rebalance: {rebalance_date.date()} -> {next_date.date()}")
            selected_tickers = self.model.select(train, current)["Ticker"].tolist()

            weights = {t: 1 / self.top_n for t in selected_tickers}
            turnover = sum(
                abs(weights.get(t, 0) - previous_weights.get(t, 0))
                for t in set(previous_weights) | set(weights)
            )

            holding = df[
                (df["Date"] > rebalance_date)
                & (df["Date"] <= next_date)
                & (df["Ticker"].isin(selected_tickers))
            ]
            if holding.empty:
                continue

            # Equal-weight daily returns; costs charged on the first day of the period.
            daily = holding.pivot(index="Date", columns="Ticker", values="daily_return").mean(axis=1)
            daily.iloc[0] -= turnover * self.transaction_cost_bps / 10_000

            period_returns.append(daily.rename("strategy_return"))
            selections.append({"date": rebalance_date.date(), "turnover": turnover,
                               "tickers": selected_tickers})
            previous_weights = weights

        if not period_returns:
            raise ValueError("Backtest produced no periods - check date ranges and data availability.")

        return pd.concat(period_returns).to_frame(), pd.DataFrame(selections)


# ============================================================
# BENCHMARK
# ============================================================

class BenchmarkBuilder:
    @staticmethod
    def equal_weight(df):
        return df.groupby("Date")["daily_return"].mean().rename("equal_weight_return")


# ============================================================
# PERFORMANCE STATISTICS
# ============================================================

class PerformanceAnalyzer:
    @staticmethod
    def compute(returns, benchmark=None):
        """Absolute stats; relative stats too when a benchmark return series is given.

        Sharpe is annual return / annual volatility (risk-free rate taken as 0).
        """
        returns = returns.dropna()
        wealth = (1 + returns).cumprod()

        total_return = wealth.iloc[-1] - 1
        years = len(returns) / 252
        annual_return = (1 + total_return) ** (1 / years) - 1
        annual_vol = returns.std() * np.sqrt(252)

        stats = {
            "Total Return": total_return,
            "Annual Return": annual_return,
            "Annual Volatility": annual_vol,
            "Sharpe": annual_return / annual_vol if annual_vol else np.nan,
            "Max Drawdown": (wealth / wealth.cummax() - 1).min(),
        }

        if benchmark is not None:
            bench = benchmark.reindex(returns.index)
            bench_annual = (1 + bench).prod() ** (1 / years) - 1
            tracking_error = (returns - bench).std() * np.sqrt(252)
            excess = annual_return - bench_annual
            stats["Excess Return vs DAX"] = excess
            stats["Tracking Error vs DAX"] = tracking_error
            stats["Information Ratio"] = excess / tracking_error if tracking_error else np.nan

        return stats

    def compare(self, returns_dict, benchmark):
        """{label: return_series} -> comparison table, all aligned to a common window."""
        start = max(s.dropna().index.min() for s in returns_dict.values())
        end = min(s.dropna().index.max() for s in returns_dict.values())
        bench = benchmark[(benchmark.index >= start) & (benchmark.index <= end)]

        table = {
            label: self.compute(s[(s.index >= start) & (s.index <= end)], bench)
            for label, s in returns_dict.items()
        }
        return pd.DataFrame(table), start, end

    @staticmethod
    def format_table(table):
        ratio_rows = {"Sharpe", "Information Ratio"}
        formatted = table.copy().astype(object)
        for row in table.index:
            fmt = "{:.2f}" if row in ratio_rows else "{:.1%}"
            formatted.loc[row] = [fmt.format(v) if pd.notna(v) else "-" for v in table.loc[row]]
        return formatted


# ============================================================
# PLOTTING
# ============================================================

class ResultsPlotter:
    """Plots cumulative wealth curves for any number of strategies/benchmarks."""

    def __init__(self, starting_capital=100):
        self.starting_capital = starting_capital

    def plot(self, returns_dict, title, filename, show=True):
        start = max(s.dropna().index.min() for s in returns_dict.values())

        fig, ax = plt.subplots(figsize=(12, 6))
        for label, series in returns_dict.items():
            series = series[series.index >= start].fillna(0)
            ax.plot(series.index, (1 + series).cumprod() * self.starting_capital, label=label)

        ax.set_title(title)
        ax.set_xlabel("Year")
        ax.set_ylabel("Portfolio Value (€)")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(filename, dpi=200)

        if show and plt.get_backend().lower() != "agg":
            plt.show()
        plt.close(fig)


# ============================================================
# ORCHESTRATION
# ============================================================

class MLDaxPipeline:
    """data -> features -> backtest per model -> benchmarks -> stats -> plot."""

    def __init__(self, config: Config):
        self.config = config
        self.loader = MarketDataLoader(
            config.tickers, config.start_date, config.end_date,
            benchmark_ticker=config.benchmark_ticker, retries=config.download_retries,
        )
        self.feature_engineer = FeatureEngineer(config.features, config.target_horizon)
        self.analyzer = PerformanceAnalyzer()
        self.plotter = ResultsPlotter()
        self.df = None

    def output_path(self, filename):
        return self.config.output_dir / filename

    def prepare_data(self):
        print("\n==============================")
        print(" ML DAX INDEX")
        print("==============================\n")

        df = self.loader.load()
        print(f"Universe: {df['Ticker'].nunique()} stocks, "
              f"{df['Date'].min().date()} to {df['Date'].max().date()}")

        print("Building features...")
        self.df = self.feature_engineer.transform(df)
        print(f"Feature dataset: {len(self.df):,} rows")
        return self.df

    def run_model(self, model: BaseModel):
        """Runs a backtest for one model and returns (results_df, selections_df)."""
        if self.df is None:
            self.prepare_data()

        backtester = Backtester(
            model=model,
            top_n=self.config.top_n,
            transaction_cost_bps=self.config.transaction_cost_bps,
            min_train_date=self.config.min_train_date,
            train_lookback_years=self.config.train_lookback_years,
            target_horizon=self.config.target_horizon,
        )
        print(f"\nRunning {model.name} backtest...")
        return backtester.run(self.df)

    def run_all(self, models, show_plot=True):
        """Backtests every model, compares against both benchmarks, plots and saves outputs."""
        if self.df is None:
            self.prepare_data()

        equal_weight = BenchmarkBuilder.equal_weight(self.df)
        dax = self.loader.benchmark["benchmark_return"].rename("dax_return")

        series = {"Equal Weight DAX 40": equal_weight, "Actual DAX 40": dax}
        all_results = {}

        for model in models:
            strategy, selections = self.run_model(model)
            results = strategy.join(equal_weight, how="inner").join(dax, how="inner")

            series[model.label] = results["strategy_return"]
            all_results[model.name] = {"results": results, "selections": selections}

            results.to_csv(self.output_path(f"ml_dax_results_{model.name}.csv"))
            selections.to_csv(self.output_path(f"ml_dax_selections_{model.name}.csv"), index=False)
            print(f"Saved: ml_dax_results_{model.name}.csv, ml_dax_selections_{model.name}.csv "
                  f"(avg two-way turnover {selections['turnover'].iloc[1:].mean():.0%} per rebalance)")

        comparison, start, end = self.analyzer.compare(series, benchmark=dax)
        comparison.to_csv(self.output_path("ml_dax_performance.csv"))

        print("\n==============================")
        print(f" PERFORMANCE  {start.date()} to {end.date()}")
        print("==============================\n")
        print(self.analyzer.format_table(comparison).to_string())

        self.plotter.plot(
            series,
            title=f"€100 Investment: DAX {self.config.top_n} Selection Strategies",
            filename=self.output_path("ml_dax_backtest.pdf"),
            show=show_plot,
        )
        print("\nSaved: ml_dax_performance.csv, ml_dax_backtest.pdf")

        return all_results, comparison


# ============================================================
# MAIN
# ============================================================

def main():
    config = Config()
    pipeline = MLDaxPipeline(config)

    models = [
        MomentumModel(config.features, config.top_n),
        RandomForestModel(config.features, config.top_n),
        XGBoostModel(config.features, config.top_n),
    ]
    pipeline.run_all(models)


if __name__ == "__main__":
    main()
