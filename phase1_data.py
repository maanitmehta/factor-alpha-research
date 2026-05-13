"""
FA-05: Phase 1 Data Pipeline
Factor Alpha Research — Maanit Mehta
Pulls: FF5 factors, S&P 500 stock returns (point-in-time), macro surprise data
Sample: 2010-01 to 2024-12, monthly frequency
Custom factor: Macro Surprise Sensitivity
"""

import os
import pandas as pd
import numpy as np
import yfinance as yf
import pandas_datareader.data as web
from fredapi import Fred
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

FRED_API_KEY = os.getenv("FRED_API_KEY")
START = "2009-01-01"   # pull extra year for rolling windows
END   = "2024-12-31"
DATA_DIR = "data"
os.makedirs(DATA_DIR, exist_ok=True)

print("=" * 60)
print("FA-05: Phase 1 Data Pipeline")
print("=" * 60)

# ─────────────────────────────────────────────────────────────
# 1. FAMA-FRENCH 5 FACTORS
# ─────────────────────────────────────────────────────────────
print("\n[1/4] Downloading Fama-French 5 factors...")

ff5 = web.DataReader(
    "F-F_Research_Data_5_Factors_2x3",
    "famafrench",
    start=START,
    end=END
)[0]

# Convert from percent to decimal
ff5 = ff5 / 100
ff5.index = pd.to_datetime(ff5.index.to_timestamp())
ff5.index.name = "date"
ff5.columns = ["MKT", "SMB", "HML", "RMW", "CMA", "RF"]

ff5.to_csv(f"{DATA_DIR}/ff5_factors.csv")
print(f"  Saved {len(ff5)} monthly observations → data/ff5_factors.csv")
print(f"  Columns: {list(ff5.columns)}")
print(f"  Date range: {ff5.index[0].date()} → {ff5.index[-1].date()}")

# ─────────────────────────────────────────────────────────────
# 2. POINT-IN-TIME S&P 500 UNIVERSE
# ─────────────────────────────────────────────────────────────
print("\n[2/4] Building point-in-time S&P 500 universe...")

constituents_path = f"{DATA_DIR}/sp500_constituents.csv"
if not os.path.exists(constituents_path):
    raise FileNotFoundError(
        "sp500_constituents.csv not found in data/. Complete FA-04 first."
    )

raw = pd.read_csv(constituents_path)

# The fja05680 dataset has columns: date, tickers
# Each row = a date and the full list of tickers on that date
raw["date"] = pd.to_datetime(raw["date"])
raw = raw.sort_values("date")

# Get the set of tickers that were ever in the index 2010-2024
mask = (raw["date"] >= "2010-01-01") & (raw["date"] <= "2024-12-31")
all_tickers = set()
for _, row in raw[mask].iterrows():
    tickers = str(row["tickers"]).split(",")
    all_tickers.update([t.strip() for t in tickers])

# Remove known bad tickers
all_tickers.discard("")
all_tickers.discard("nan")
all_tickers = sorted(all_tickers)
print(f"  Found {len(all_tickers)} unique tickers in universe 2010-2024")

# Build a monthly membership matrix (True if stock was in index that month)
# Resample constituent list to month-end
raw_monthly = raw.set_index("date").resample("ME").last().ffill()
membership = {}
for dt, row in raw_monthly.iterrows():
    tickers_this_month = set(str(row["tickers"]).replace(" ", "").split(","))
    membership[dt] = tickers_this_month

membership_df = pd.DataFrame(
    {dt: {t: (t in tickers) for t in all_tickers}
     for dt, tickers in membership.items()}
).T
membership_df.index.name = "date"
membership_df.to_csv(f"{DATA_DIR}/sp500_membership.csv")
print(f"  Saved membership matrix → data/sp500_membership.csv")

# ─────────────────────────────────────────────────────────────
# 3. STOCK MONTHLY RETURNS
# ─────────────────────────────────────────────────────────────
print("\n[3/4] Downloading monthly stock returns (this may take a few minutes)...")

# Download in batches of 100 to avoid yfinance timeouts
BATCH_SIZE = 100
all_prices = []
tickers_list = list(all_tickers)
n_batches = (len(tickers_list) + BATCH_SIZE - 1) // BATCH_SIZE

for i in range(n_batches):
    batch = tickers_list[i * BATCH_SIZE: (i + 1) * BATCH_SIZE]
    print(f"  Batch {i+1}/{n_batches} ({len(batch)} tickers)...", end=" ")
    try:
        prices = yf.download(
            batch,
            start=START,
            end=END,
            interval="1mo",
            auto_adjust=True,
            progress=False,
            threads=True
        )["Close"]
        all_prices.append(prices)
        print("done")
    except Exception as e:
        print(f"error: {e}")

# Combine batches
prices_df = pd.concat(all_prices, axis=1)
prices_df.index = pd.to_datetime(prices_df.index)
prices_df.index = prices_df.index.to_period("M").to_timestamp("M")  # month-end
prices_df.index.name = "date"

# Compute simple monthly returns
returns_df = prices_df.pct_change()

# Apply point-in-time membership mask — only keep a stock's return
# in months when it was actually in the index
membership_df.index = pd.to_datetime(membership_df.index)
common_dates = returns_df.index.intersection(membership_df.index)
common_tickers = returns_df.columns.intersection(membership_df.columns)

returns_masked = returns_df.loc[common_dates, common_tickers].copy()
mask_aligned = membership_df.loc[common_dates, common_tickers]
returns_masked[~mask_aligned] = np.nan

# Filter to 2010 onwards
returns_masked = returns_masked[returns_masked.index >= "2010-01-31"]

# Drop columns (stocks) with >80% missing data
threshold = 0.8
returns_masked = returns_masked.dropna(axis=1, thresh=int(len(returns_masked) * (1 - threshold)))

returns_masked.to_csv(f"{DATA_DIR}/stock_returns.csv")
print(f"\n  Saved returns matrix: {returns_masked.shape[0]} months × {returns_masked.shape[1]} stocks")
print(f"  → data/stock_returns.csv")

# Also save excess returns (subtract risk-free rate)
rf_monthly = ff5["RF"].reindex(returns_masked.index)
excess_returns = returns_masked.subtract(rf_monthly, axis=0)
excess_returns.to_csv(f"{DATA_DIR}/excess_returns.csv")
print(f"  Saved excess returns → data/excess_returns.csv")

# ─────────────────────────────────────────────────────────────
# 4. MACRO SURPRISE DATA (for custom factor in Phase 3)
# ─────────────────────────────────────────────────────────────
print("\n[4/4] Downloading macro surprise data from FRED...")

fred = Fred(api_key=FRED_API_KEY)

# Citi Economic Surprise Index — US (FRED series: CSUSHPISA doesn't have it,
# so we proxy macro surprises using deviations from trend in key macro series)
# We use: Nonfarm Payrolls, ISM Manufacturing PMI, CPI
# Surprise = actual - 3-month rolling mean (simple nowcast proxy)

macro_series = {
    "NFP":  "PAYEMS",       # Nonfarm payrolls (thousands)
    "CPI":  "CPIAUCSL",     # CPI all urban consumers
    "ISM":  "MANEMP",       # Manufacturing employment (proxy for ISM)
    "IP":   "INDPRO",       # Industrial production index
}

macro_data = {}
for name, series_id in macro_series.items():
    print(f"  Pulling {name} ({series_id})...", end=" ")
    try:
        s = fred.get_series(series_id, observation_start=START, observation_end=END)
        s.index = pd.to_datetime(s.index)
        s = s.resample("ME").last()
        macro_data[name] = s
        print("done")
    except Exception as e:
        print(f"error: {e}")

macro_df = pd.DataFrame(macro_data)
macro_df.index.name = "date"

# Compute surprise = month-over-month change minus 6-month rolling average of MoM changes
# This gives: "did the economy accelerate faster than its recent trend?"
macro_surprises = pd.DataFrame(index=macro_df.index)
for col in macro_df.columns:
    mom = macro_df[col].pct_change()                    # month-on-month growth
    rolling_avg = mom.rolling(6).mean().shift(1)        # lagged 6m avg (no look-ahead)
    macro_surprises[f"{col}_surprise"] = mom - rolling_avg

# Composite macro surprise score = equal-weighted average of individual surprises
# Standardise each series first
from scipy.stats import zscore
surprise_cols = [c for c in macro_surprises.columns]
standardised = macro_surprises[surprise_cols].apply(
    lambda x: (x - x.rolling(36).mean()) / x.rolling(36).std()
)
macro_surprises["composite_surprise"] = standardised.mean(axis=1)

# Lag by 1 month so we never use data before it's published
macro_surprises = macro_surprises.shift(1)

macro_surprises = macro_surprises[macro_surprises.index >= "2010-01-31"]
macro_surprises.to_csv(f"{DATA_DIR}/macro_surprises.csv")
print(f"\n  Saved macro surprises → data/macro_surprises.csv")
print(f"  Columns: {list(macro_surprises.columns)}")

# ─────────────────────────────────────────────────────────────
# SUMMARY
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("PHASE 1 COMPLETE — Files saved to data/:")
print(f"  ff5_factors.csv          {len(ff5)} rows")
print(f"  sp500_membership.csv     {membership_df.shape}")
print(f"  stock_returns.csv        {returns_masked.shape}")
print(f"  excess_returns.csv       {excess_returns.shape}")
print(f"  macro_surprises.csv      {macro_surprises.shape}")
print("\nNext step: FA-06 — run phase2_ff5.py")
print("=" * 60)
