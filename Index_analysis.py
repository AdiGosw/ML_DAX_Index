# LIBRARIES

import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor


# CONFIGURATION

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
    "ret_21d",
    "ret_63d",
    "ret_126d",
    "ret_252d",

    "vol_21d",
    "vol_63d",
    "vol_126d",
    "vol_252d",

    "beta_63d",

    "drawdown_252d",

    "volume_zscore",

    "distance_52w_high"
]

top_n = 10

transaction_cost_bps = 10

rebalance_frequency = "me"


# DOWNLOAD DATA

def download():
    print("Downloading Data")

    data = yf.download(
        tickers,
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=False,
        group_by="column"
    )

    if data.empty:
        raise ValueError("No stock data was downloaded.")

    # Warn about tickers that came back empty
    if "Close" in data.columns.get_level_values(0):
        close_cols = data["Close"].columns
        missing = [
            t for t in tickers
            if t not in close_cols or data["Close"][t].dropna().empty
        ]
        if missing:
            print(f"WARNING: no data for {', '.join(missing)}")

    return data


def download_dax():

    dax = yf.download(
        "^GDAXI",
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=False
    )

    dax = dax["Close"].copy()

    # Handle yfinance's possible MultiIndex
    if isinstance(dax, pd.DataFrame):
        dax = dax.iloc[:, 0]

    dax = dax.rename("DAX_Close").to_frame()

    dax["dax_return"] = dax["DAX_Close"].pct_change()

    return dax


# CONVERT TO LONG FORMAT

def data_transform(data):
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


# CREATE BETA BASED ON DAX 40

def calculate_dax_beta(df, dax):

    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])

    dax = dax.copy()
    dax.index = pd.to_datetime(dax.index)

    # Add DAX returns to each stock observation
    df = df.merge(
        dax[["dax_return"]],
        left_on="Date",
        right_index=True,
        how="left"
    )

    # Make sure observations are ordered correctly
    df = df.sort_values(["Ticker", "Date"]).reset_index(drop=True)

    # Calculate 63-day rolling beta for each stock.
    # Returned as a plain Series (not via apply-and-return-a-frame) so the
    # "Ticker" column is never dropped from df.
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


# FEATURE ENGINEERING

def create_features(df):

    df = df.sort_values(["Ticker", "Date"]).copy()

    grouped = df.groupby("Ticker", group_keys=False)

    # --------------------------
    # Returns
    # --------------------------

    df["ret_21d"] = grouped["Close"].pct_change(21)
    df["ret_63d"] = grouped["Close"].pct_change(63)
    df["ret_126d"] = grouped["Close"].pct_change(126)
    df["ret_252d"] = grouped["Close"].pct_change(252)

    # --------------------------
    # Daily return
    # --------------------------

    df["daily_return"] = grouped["Close"].pct_change()

    # --------------------------
    # Volatility
    # --------------------------

    df["vol_21d"] = (
        grouped["daily_return"]
        .rolling(21)
        .std()
        .reset_index(level=0, drop=True)
        * np.sqrt(252)
    )

    df["vol_63d"] = (
        grouped["daily_return"]
        .rolling(63)
        .std()
        .reset_index(level=0, drop=True)
        * np.sqrt(252)
    )

    df["vol_126d"] = (
        grouped["daily_return"]
        .rolling(126)
        .std()
        .reset_index(level=0, drop=True)
        * np.sqrt(252)
    )

    df["vol_252d"] = (
        grouped["daily_return"]
        .rolling(252)
        .std()
        .reset_index(level=0, drop=True)
        * np.sqrt(252)
    )

    # --------------------------
    # Drawdown
    # --------------------------

    rolling_high = (
        grouped["Close"]
        .rolling(252)
        .max()
        .reset_index(level=0, drop=True)
    )

    df["drawdown_252d"] = (
        df["Close"] / rolling_high - 1
    )

    # --------------------------
    # Distance from 52-week high
    # (0 = at the high, larger = further below it)
    # --------------------------

    df["distance_52w_high"] = (
        1 - df["Close"] / rolling_high
    )

    # --------------------------
    # Volume z-score
    # --------------------------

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

    # ========================================================
    # TARGET
    # ========================================================

    # Future 21-trading-day return
    df["target"] = (
        grouped["Close"]
        .shift(-21) / df["Close"] - 1
    )

    # Remove rows where features are not available
    df = df.dropna(
        subset=features + ["target"]
    )

    return df


# REBALANCING DATES

def get_rebalance_dates(df):

    dates = (
        df["Date"]
        .drop_duplicates()
        .sort_values()
    )

    monthly_dates = (
        dates
        .groupby(dates.dt.to_period("M"))
        .max()
    )

    return monthly_dates.tolist()


# TRAIN MODEL AND GET STOCKS

def train_and_select(train_df, prediction_df):

    X_train = train_df[features]
    y_train = train_df["target"]

    X_pred = prediction_df[features]

    model = RandomForestRegressor(
        n_estimators=500,
        max_depth=8,
        min_samples_leaf=10,
        max_features="sqrt",
        n_jobs=-1,
        random_state=42
    )

    model.fit(X_train, y_train)

    prediction_df = prediction_df.copy()

    prediction_df["predicted_return"] = model.predict(X_pred)

    prediction_df = prediction_df.sort_values(
        "predicted_return",
        ascending=False
    )

    selected = prediction_df.head(top_n)

    return selected, model


# BACKTESTING

def run_backtest(df):

    dates = get_rebalance_dates(df)

    portfolio_returns = []
    selections = []

    # Need sufficient historical training data
    min_train_date = pd.Timestamp("2019-01-01")

    previous_weights = {}

    for i in range(len(dates) - 1):

        rebalance_date = dates[i]
        next_date = dates[i + 1]

        if rebalance_date < min_train_date:
            continue

        print(
            f"Rebalance: {rebalance_date.date()} "
            f"-> {next_date.date()}"
        )

        # --------------------------------------------
        # Training data
        # --------------------------------------------

        train = df[
            (df["Date"] < rebalance_date)
        ].copy()

        # Keep recent history to avoid an enormous training set
        train = train[
            train["Date"] >= rebalance_date - pd.DateOffset(years=4)
        ]

        # --------------------------------------------
        # Current universe
        # --------------------------------------------

        current = df[
            df["Date"] == rebalance_date
        ].copy()

        if len(current) < top_n:
            continue

        # --------------------------------------------
        # Train + predict
        # --------------------------------------------

        selected, model = train_and_select(
            train,
            current
        )

        selected_tickers = selected["Ticker"].tolist()

        selections.append({
            "date": rebalance_date,
            "tickers": selected_tickers
        })

        # --------------------------------------------
        # Equal weights
        # --------------------------------------------

        new_weight = 1 / top_n

        current_weights = {
            ticker: new_weight
            for ticker in selected_tickers
        }

        # --------------------------------------------
        # Transaction costs
        # --------------------------------------------

        all_tickers = set(previous_weights) | set(current_weights)

        turnover = sum(
            abs(
                current_weights.get(ticker, 0)
                - previous_weights.get(ticker, 0)
            )
            for ticker in all_tickers
        )

        transaction_cost = (
            turnover * transaction_cost_bps / 10_000
        )

        # --------------------------------------------
        # Next month's daily returns
        # --------------------------------------------

        period = df[
            (df["Date"] > rebalance_date)
            & (df["Date"] <= next_date)
            & (df["Ticker"].isin(selected_tickers))
        ].copy()

        if period.empty:
            continue

        returns = period.pivot(
            index="Date",
            columns="Ticker",
            values="daily_return"
        )

        # Equal-weight portfolio
        portfolio_daily = returns.mean(axis=1)

        # Apply transaction cost on first day
        if len(portfolio_daily) > 0:
            portfolio_daily.iloc[0] -= transaction_cost

        temp = portfolio_daily.to_frame(
            name="strategy_return"
        )

        portfolio_returns.append(temp)

        previous_weights = current_weights

    if not portfolio_returns:
        raise ValueError(
            "Backtest produced no periods - check date ranges "
            "and data availability."
        )

    results = pd.concat(portfolio_returns)

    return results, selections


# CREATING EQUAL WEIGHT DAX 40 BENCHMARK
# STOCKS IN DAX 40 ALL HAVE EQUAL WEIGHTS
def create_equal_weight_benchmark(df):

    benchmark = (
        df.groupby("Date")["daily_return"]
        .mean()
        .rename("equal_weight_return")
        .to_frame()
    )

    return benchmark


# PERFORMANCE STATISTICS

def performance_stats(returns):

    returns = returns.dropna()

    cumulative = (1 + returns).cumprod()

    total_return = cumulative.iloc[-1] - 1

    years = len(returns) / 252

    annual_return = (
        (1 + total_return) ** (1 / years) - 1
    )

    annual_vol = returns.std() * np.sqrt(252)

    sharpe = (
        annual_return / annual_vol
        if annual_vol != 0 else np.nan
    )

    running_max = cumulative.cummax()

    drawdown = cumulative / running_max - 1

    max_drawdown = drawdown.min()

    return {
        "Total Return": total_return,
        "Annual Return": annual_return,
        "Annual Volatility": annual_vol,
        "Sharpe": sharpe,
        "Max Drawdown": max_drawdown
    }


# MAIN PRINT BLOCK

def main():
    print("\n==============================")
    print(" ML DAX INDEX")
    print("==============================\n")

    # Download
    raw = download()
    dax = download_dax()

    # Prepare
    df = data_transform(raw)
    df = calculate_dax_beta(df, dax)

    print("\nData downloaded:")
    print(df.head())

    # Features
    print("\nBuilding features...")

    df = create_features(df)

    print(
        f"Feature dataset: {df.shape[0]:,} rows"
    )

    # Backtest
    print("\nRunning ML backtest...\n")

    strategy, selections = run_backtest(df)

    # ========================================================
    # BENCHMARKS
    # ========================================================

    # Equal-weight DAX 40
    benchmark = create_equal_weight_benchmark(df)

    # Combine ML strategy + equal-weight DAX
    results = strategy.join(
        benchmark,
        how="inner"
    )

    # Add actual DAX 40
    results = results.join(
        dax["dax_return"],
        how="inner"
    )

    print("\nResult columns:")
    print(results.columns.tolist())

    # ========================================================
    # €100 CUMULATIVE WEALTH
    # ========================================================

    results["ML_DAX_10"] = (
        1 + results["strategy_return"]
    ).cumprod() * 100

    results["Equal_Weight_DAX_40"] = (
        1 + results["equal_weight_return"]
    ).cumprod() * 100

    results["Actual_DAX_40"] = (
        1 + results["dax_return"]
    ).cumprod() * 100

    # ========================================================
    # RESULTS
    # ========================================================

    print("\n==============================")
    print("PERFORMANCE")
    print("==============================\n")

    strategy_stats = performance_stats(
        results["strategy_return"]
    )

    benchmark_stats = performance_stats(
        results["equal_weight_return"]
    )

    dax_stats = performance_stats(
        results["dax_return"]
    )

    comparison = pd.DataFrame({
        "ML DAX 10": strategy_stats,
        "Equal Weight DAX 40": benchmark_stats,
        "Actual DAX 40": dax_stats
    })

    print(comparison)

    # ========================================================
    # PLOT
    # ========================================================

    plt.figure(figsize=(12, 6))

    plt.plot(
        results.index,
        results["ML_DAX_10"],
        label="ML DAX 10"
    )

    plt.plot(
        results.index,
        results["Equal_Weight_DAX_40"],
        label="Equal Weight DAX 40"
    )

    plt.plot(
        results.index,
        results["Actual_DAX_40"],
        label="DAX 40"
    )

    plt.title(
        "€100 Investment: ML DAX Strategy"
    )

    plt.xlabel("Year")
    plt.ylabel("Portfolio Value (€)")

    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        "ml_dax_backtest.pdf",
        dpi=200
    )

    plt.show()

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    results.to_csv(
        "ml_dax_results.csv"
    )

    selections_df = pd.DataFrame(selections)

    selections_df.to_csv(
        "ml_dax_selections.csv",
        index=False
    )

    print("\nResults saved:")
    print("  ml_dax_results.csv")
    print("  ml_dax_selections.csv")
    print("  ml_dax_backtest.pdf")


if __name__ == "__main__":
    main()