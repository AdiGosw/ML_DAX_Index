"""
ML DAX INDEX - Class-based refactor
====================================

- MarketDataLoader   : downloads & reshapes price/volume data, computes DAX beta
- FeatureEngineer     : builds features + target column
- BaseModel           : shared training/prediction/selection logic
- RandomForestModel   : RandomForestRegressor implementation
- XGBoostModel        : XGBoost implementation
- Backtester          : walk-forward monthly rebalancing backtest (works with any BaseModel)
- BenchmarkBuilder    : equal-weight DAX 40 benchmark
- PerformanceAnalyzer : return/risk statistics
- ResultsPlotter      : wealth-curve plotting (compatible with any number of strategies)

Run at the bottom via main().
"""

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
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
        "VNA.DE", "VOW3.DE", "ZAL.DE"
    ]

    start_date = "2015-01-01"
    end_date = "2026-08-01"

    features = [
        "ret_21d", "ret_63d", "ret_126d", "ret_252d",
        "vol_21d", "vol_63d", "vol_126d", "vol_252d",
        "beta_63d",
        "drawdown_252d",
        "volume_zscore",
        "distance_52w_high",
    ]

    top_n = 10
    transaction_cost_bps = 10
    rebalance_frequency = "me"
    min_train_date = pd.Timestamp("2019-01-01")
    train_lookback_years = 4


# ============================================================
# DATA LOADING
# ============================================================

class MarketDataLoader:
    """Downloads price/volume data for the universe + DAX index and reshapes to long format."""

    def __init__(self, tickers, start_date, end_date):
        self.tickers = tickers
        self.start_date = start_date
        self.end_date = end_date
        self.dax = None

    def download_universe(self):
        print("Downloading Data")

        data = yf.download(
            self.tickers,
            start=self.start_date,
            end=self.end_date,
            auto_adjust=True,
            progress=False,
            group_by="column"
        )

        if data.empty:
            raise ValueError("No stock data was downloaded.")

        if "Close" in data.columns.get_level_values(0):
            close_cols = data["Close"].columns
            missing = [
                t for t in self.tickers
                if t not in close_cols or data["Close"][t].dropna().empty
            ]
            if missing:
                print(f"WARNING: no data for {', '.join(missing)}")

        return data

    def download_dax(self):
        dax = yf.download(
            "^GDAXI",
            start=self.start_date,
            end=self.end_date,
            auto_adjust=True,
            progress=False
        )

        dax = dax["Close"].copy()

        if isinstance(dax, pd.DataFrame):
            dax = dax.iloc[:, 0]

        dax = dax.rename("DAX_Close").to_frame()
        dax["dax_return"] = dax["DAX_Close"].pct_change()

        self.dax = dax
        return dax

    @staticmethod
    def to_long_format(data):
        prices = data["Close"].copy()
        volumes = data["Volume"].copy()

        prices = prices.stack()
        prices.index.names = ["Date", "Ticker"]
        prices.name = "Close"

        volumes = volumes.stack()
        volumes.index.names = ["Date", "Ticker"]
        volumes.name = "Volume"

        df = pd.concat([prices, volumes], axis=1)
        df = df.dropna(subset=["Close"])
        df = df.reset_index()

        df = df.sort_values(["Ticker", "Date"])
        df["daily_return"] = df.groupby("Ticker")["Close"].pct_change()

        return df.reset_index(drop=True)

    def compute_dax_beta(self, df):
        if self.dax is None:
            raise RuntimeError("Call download_dax() before compute_dax_beta().")

        df = df.copy()
        df["Date"] = pd.to_datetime(df["Date"])

        dax = self.dax.copy()
        dax.index = pd.to_datetime(dax.index)

        df = df.merge(
            dax[["dax_return"]],
            left_on="Date",
            right_index=True,
            how="left"
        )

        df = df.sort_values(["Ticker", "Date"]).reset_index(drop=True)

        beta = (
            df.groupby("Ticker")
            .apply(
                lambda g: (
                    g["daily_return"].rolling(63).cov(g["dax_return"])
                    / g["dax_return"].rolling(63).var()
                ),
                include_groups=False
            )
            .reset_index(level=0, drop=True)
        )

        df["beta_63d"] = beta
        return df

    def load(self):
        """Convenience method: downloads everything and returns the merged long dataframe."""
        raw = self.download_universe()
        self.download_dax()

        df = self.to_long_format(raw)
        df = self.compute_dax_beta(df)
        return df


# ============================================================
# FEATURE ENGINEERING
# ============================================================

class FeatureEngineer:
    def __init__(self, features):
        self.features = features

    def transform(self, df):
        df = df.sort_values(["Ticker", "Date"]).copy()
        grouped = df.groupby("Ticker", group_keys=False)

        # Returns
        df["ret_21d"] = grouped["Close"].pct_change(21)
        df["ret_63d"] = grouped["Close"].pct_change(63)
        df["ret_126d"] = grouped["Close"].pct_change(126)
        df["ret_252d"] = grouped["Close"].pct_change(252)

        df["daily_return"] = grouped["Close"].pct_change()

        # Volatility
        for window in (21, 63, 126, 252):
            df[f"vol_{window}d"] = (
                grouped["daily_return"]
                .rolling(window)
                .std()
                .reset_index(level=0, drop=True)
                * np.sqrt(252)
            )

        # Drawdown / distance from 52w high
        rolling_high = (
            grouped["Close"]
            .rolling(252)
            .max()
            .reset_index(level=0, drop=True)
        )

        df["drawdown_252d"] = df["Close"] / rolling_high - 1
        df["distance_52w_high"] = 1 - df["Close"] / rolling_high

        # Volume z-score
        volume_mean = (
            grouped["Volume"]
            .rolling(21)
            .mean()
            .reset_index(level=0, drop=True)
        )
        volume_std = (
            grouped["Volume"]
            .rolling(21)
            .std()
            .reset_index(level=0, drop=True)
        )
        df["volume_zscore"] = (
            (df["Volume"] - volume_mean) / volume_std.replace(0, np.nan)
        )

        # Target: forward 21-trading-day return
        df["target"] = (
            grouped["Close"].shift(-21) / df["Close"] - 1
        )

        df = df.dropna(subset=self.features + ["target"])
        return df


# ============================================================
# MODELS
# ============================================================

class BaseModel:
    """Shared interface for stock-selection models. Subclasses set self.model."""

    name = "base"

    def __init__(self, features, top_n, **model_kwargs):
        self.features = features
        self.top_n = top_n
        self.model_kwargs = model_kwargs
        self.model = self._build_model()

    def _build_model(self):
        raise NotImplementedError

    def fit(self, train_df):
        X_train = train_df[self.features]
        y_train = train_df["target"]
        self.model.fit(X_train, y_train)
        return self

    def predict(self, prediction_df):
        X_pred = prediction_df[self.features]
        prediction_df = prediction_df.copy()
        prediction_df["predicted_return"] = self.model.predict(X_pred)
        return prediction_df

    def select_top(self, prediction_df):
        prediction_df = prediction_df.sort_values(
            "predicted_return", ascending=False
        )
        return prediction_df.head(self.top_n)

    def train_and_select(self, train_df, prediction_df):
        """Fits a fresh model on train_df and returns the top_n selections for prediction_df.

        A new underlying estimator is built each call so each rebalance date
        trains independently (matching the original walk-forward behaviour).
        """
        self.model = self._build_model()
        self.fit(train_df)
        predicted = self.predict(prediction_df)
        return self.select_top(predicted)


class RandomForestModel(BaseModel):
    name = "RandomForest"

    def _build_model(self):
        defaults = dict(
            n_estimators=500,
            max_depth=8,
            min_samples_leaf=10,
            max_features="sqrt",
            n_jobs=-1,
            random_state=42,
        )
        defaults.update(self.model_kwargs)
        return RandomForestRegressor(**defaults)


class XGBoostModel(BaseModel):
    name = "XGBoost"

    def _build_model(self):
        defaults = dict(
            n_estimators=500,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=10,
            n_jobs=-1,
            random_state=42,
        )
        defaults.update(self.model_kwargs)
        return XGBRegressor(**defaults)


# ============================================================
# BACKTESTING
# ============================================================

class Backtester:
    """Walk-forward monthly-rebalance backtest. Works with any BaseModel subclass."""

    def __init__(self, model, top_n, transaction_cost_bps, min_train_date,
                 train_lookback_years):
        self.model = model
        self.top_n = top_n
        self.transaction_cost_bps = transaction_cost_bps
        self.min_train_date = min_train_date
        self.train_lookback_years = train_lookback_years

    @staticmethod
    def get_rebalance_dates(df):
        dates = df["Date"].drop_duplicates().sort_values()
        monthly_dates = dates.groupby(dates.dt.to_period("M")).max()
        return monthly_dates.tolist()

    def run(self, df):
        dates = self.get_rebalance_dates(df)

        portfolio_returns = []
        selections = []
        previous_weights = {}

        for i in range(len(dates) - 1):
            rebalance_date = dates[i]
            next_date = dates[i + 1]

            if rebalance_date < self.min_train_date:
                continue

            print(f"[{self.model.name}] Rebalance: {rebalance_date.date()} -> {next_date.date()}")

            train = df[df["Date"] < rebalance_date].copy()
            train = train[
                train["Date"] >= rebalance_date - pd.DateOffset(years=self.train_lookback_years)
            ]

            current = df[df["Date"] == rebalance_date].copy()

            if len(current) < self.top_n:
                continue

            selected = self.model.train_and_select(train, current)
            selected_tickers = selected["Ticker"].tolist()

            selections.append({"date": rebalance_date, "tickers": selected_tickers})

            new_weight = 1 / self.top_n
            current_weights = {t: new_weight for t in selected_tickers}

            all_tickers = set(previous_weights) | set(current_weights)
            turnover = sum(
                abs(current_weights.get(t, 0) - previous_weights.get(t, 0))
                for t in all_tickers
            )
            transaction_cost = turnover * self.transaction_cost_bps / 10_000

            period = df[
                (df["Date"] > rebalance_date)
                & (df["Date"] <= next_date)
                & (df["Ticker"].isin(selected_tickers))
            ].copy()

            if period.empty:
                continue

            returns = period.pivot(index="Date", columns="Ticker", values="daily_return")
            portfolio_daily = returns.mean(axis=1)

            if len(portfolio_daily) > 0:
                portfolio_daily.iloc[0] -= transaction_cost

            temp = portfolio_daily.to_frame(name="strategy_return")
            portfolio_returns.append(temp)

            previous_weights = current_weights

        if not portfolio_returns:
            raise ValueError(
                "Backtest produced no periods - check date ranges and data availability."
            )

        results = pd.concat(portfolio_returns)
        return results, selections


# ============================================================
# BENCHMARK
# ============================================================

class BenchmarkBuilder:
    @staticmethod
    def equal_weight_dax40(df):
        return (
            df.groupby("Date")["daily_return"]
            .mean()
            .rename("equal_weight_return")
            .to_frame()
        )


# ============================================================
# PERFORMANCE STATISTICS
# ============================================================

class PerformanceAnalyzer:
    @staticmethod
    def compute(returns):
        returns = returns.dropna()
        cumulative = (1 + returns).cumprod()

        total_return = cumulative.iloc[-1] - 1
        years = len(returns) / 252
        annual_return = (1 + total_return) ** (1 / years) - 1
        annual_vol = returns.std() * np.sqrt(252)
        sharpe = annual_return / annual_vol if annual_vol != 0 else np.nan

        running_max = cumulative.cummax()
        drawdown = cumulative / running_max - 1
        max_drawdown = drawdown.min()

        return {
            "Total Return": total_return,
            "Annual Return": annual_return,
            "Annual Volatility": annual_vol,
            "Sharpe": sharpe,
            "Max Drawdown": max_drawdown,
        }

    def compare(self, returns_dict):
        """returns_dict: {label: return_series} -> comparison DataFrame."""
        stats = {label: self.compute(series) for label, series in returns_dict.items()}
        return pd.DataFrame(stats)


# ============================================================
# PLOTTING
# ============================================================

class ResultsPlotter:
    """Plots cumulative €100 wealth curves for any number of strategies/benchmarks."""


    def __init__(self, starting_capital=100):
        self.starting_capital = starting_capital
 
    def wealth_curve(self, return_series):
        return (1 + return_series).cumprod() * self.starting_capital
 
    def plot(self, returns_dict, title="Investment Growth", filename="ml_dax_backtest.pdf",
             align_start=True):
 
        plt.figure(figsize=(12, 6))
 
        if align_start:
            common_start = max(series.dropna().index.min() for series in returns_dict.values())
            returns_dict = {
                label: series[series.index >= common_start]
                for label, series in returns_dict.items()
            }
 
        for label, series in returns_dict.items():
            wealth = self.wealth_curve(series)
            plt.plot(wealth.index, wealth, label=label)
 
        plt.title(title)
        plt.xlabel("Year")
        plt.ylabel(f"Portfolio Value (€)")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(filename, dpi=200)
        plt.show()



# ============================================================
# ORCHESTRATION
# ============================================================

class MLDaxPipeline:
    """Ties everything together: data -> features -> backtest(s) -> benchmark -> stats -> plot."""

    def __init__(self, config: Config):
        self.config = config
        self.loader = MarketDataLoader(config.tickers, config.start_date, config.end_date)
        self.feature_engineer = FeatureEngineer(config.features)
        self.analyzer = PerformanceAnalyzer()
        self.plotter = ResultsPlotter()
        self.df = None

    def prepare_data(self):
        print("\n==============================")
        print(" ML DAX INDEX")
        print("==============================\n")

        df = self.loader.load()
        print("\nData downloaded:")
        print(df.head())

        print("\nBuilding features...")
        df = self.feature_engineer.transform(df)
        print(f"Feature dataset: {df.shape[0]:,} rows")

        self.df = df
        return df

    def run_model(self, model: BaseModel):
        """Runs a backtest for a single model and returns (results_df, selections)."""
        if self.df is None:
            self.prepare_data()

        backtester = Backtester(
            model=model,
            top_n=self.config.top_n,
            transaction_cost_bps=self.config.transaction_cost_bps,
            min_train_date=self.config.min_train_date,
            train_lookback_years=self.config.train_lookback_years,
        )

        print(f"\nRunning {model.name} backtest...\n")
        strategy, selections = backtester.run(self.df)
        return strategy, selections

    def run_all(self, models):
        """
        Runs the backtest for every model in `models`, builds the DAX/equal-weight
        benchmarks, prints a comparison table, plots all wealth curves together,
        and saves CSVs per model.

        models: list of BaseModel instances (e.g. [RandomForestModel(...), XGBoostModel(...)])
        """
        if self.df is None:
            self.prepare_data()

        benchmark = BenchmarkBuilder.equal_weight_dax40(self.df)
        dax_returns = self.loader.dax["dax_return"]

        returns_for_plot = {
            "Equal Weight DAX 40": benchmark["equal_weight_return"],
            "Actual DAX 40": dax_returns,
        }
        returns_for_stats = dict(returns_for_plot)

        all_results = {}

        for model in models:
            strategy, selections = self.run_model(model)

            results = strategy.join(benchmark, how="inner").join(dax_returns, how="inner")

            label = f"ML DAX 10 ({model.name})"
            returns_for_plot[label] = results["strategy_return"]
            returns_for_stats[label] = results["strategy_return"]

            all_results[model.name] = {
                "results": results,
                "selections": selections,
            }

            results.to_csv(f"ml_dax_results_{model.name}.csv")
            pd.DataFrame(selections).to_csv(f"ml_dax_selections_{model.name}.csv", index=False)
            print(f"\nSaved: ml_dax_results_{model.name}.csv, ml_dax_selections_{model.name}.csv")

        print("\n==============================")
        print("PERFORMANCE")
        print("==============================\n")

        comparison = self.analyzer.compare(returns_for_stats)
        print(comparison)

        self.plotter.plot(
            returns_for_plot,
            title="€100 Investment: ML DAX Strategies",
            filename="ml_dax_backtest.pdf",
        )
        print("\nSaved: ml_dax_backtest.pdf")

        return all_results, comparison


# ============================================================
# MAIN
# ============================================================

def main():
    config = Config()
    pipeline = MLDaxPipeline(config)

    models = [
        RandomForestModel(config.features, config.top_n),
        XGBoostModel(config.features, config.top_n)
    ]


    pipeline.run_all(models)


if __name__ == "__main__":
    main()