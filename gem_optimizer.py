import itertools
import warnings
import numpy as np
import pandas as pd
import yfinance as yf

warnings.filterwarnings("ignore")

# ---------------------------------------------------------
# 1. CONFIGURATION & SUCCESS DEFINITION
# ---------------------------------------------------------
# Replace with your full NSE watchlist (append '.NS' for Yahoo Finance)
SYMBOLS = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "LT.NS", "SBIN.NS", "BHARTIARTL.NS", "AXISBANK.NS", "TITAN.NS",
    "TRENT.NS", "BEL.NS", "HAL.NS", "ZOMATO.NS", "DIXON.NS",
    "POLYCAB.NS", "PERSISTENT.NS", "SUZLON.NS", "RVNL.NS", "IRFC.NS"
]

START_DATE = "2018-01-01"
LOOKAHEAD_MONTHS = 6     # Evaluate the 6 succeeding months after the signal month
MIN_GREEN_MONTHS = 5     # Success = at least 5 out of 6 green monthly candles
MIN_TRADES = 5           # Minimum signals required for a parameter combo to be valid

# ---------------------------------------------------------
# 2. DATA DOWNLOAD & MONTHLY RESAMPLING
# ---------------------------------------------------------
def fetch_monthly_data(symbols, start_date):
    data = {}
    print(f"Downloading data for {len(symbols)} symbols...")
    raw = yf.download(symbols, start=start_date, progress=False, group_by="ticker")

    for sym in symbols:
        try:
            df = raw[sym].dropna() if len(symbols) > 1 else raw.dropna()
            m_df = df.resample("ME").agg({
                "Open": "first",
                "High": "max",
                "Low": "min",
                "Close": "last",
                "Volume": "sum"
            }).dropna()

            if len(m_df) > 35:
                # Standard indicators
                m_df["EMA_6"] = m_df["Close"].ewm(span=6, adjust=False).mean()
                m_df["EMA_12"] = m_df["Close"].ewm(span=12, adjust=False).mean()
                m_df["EMA_24"] = m_df["Close"].ewm(span=24, adjust=False).mean()
                m_df["VOL_SMA_6"] = m_df["Volume"].rolling(6).mean()

                # 14-Month ATR (Wilder's smoothing)
                prev_close = m_df["Close"].shift(1)
                tr = pd.concat([
                    m_df["High"] - m_df["Low"],
                    (m_df["High"] - prev_close).abs(),
                    (m_df["Low"] - prev_close).abs()
                ], axis=1).max(axis=1)
                m_df["ATR_14"] = tr.ewm(alpha=1/14, adjust=False).mean()

                # 20-Month Bollinger Upper Band (2 StdDev)
                bb_mid = m_df["Close"].rolling(20).mean()
                bb_std = m_df["Close"].rolling(20).std()
                m_df["BB_UPPER"] = bb_mid + 2 * bb_std

                # Green candle check (Close > Open) for each month
                is_green = (m_df["Close"] > m_df["Open"]).astype(int)

                # Count green candles in the NEXT 6 months (t+1 through t+6)
                next_6_green = sum(
                    is_green.shift(-i) for i in range(1, LOOKAHEAD_MONTHS + 1)
                )
                m_df["NEXT_6_GREEN_COUNT"] = next_6_green

                # Track 6-month cumulative return as a secondary tie-breaker
                m_df["FWD_6M_RET"] = (
                    m_df["Close"].shift(-LOOKAHEAD_MONTHS) / m_df["Close"] - 1.0
                )

                data[sym] = m_df
        except Exception:
            continue
    return data

# ---------------------------------------------------------
# 3. GEM SCANNER LOGIC (PARAMETERIZED)
# ---------------------------------------------------------
def run_gem_scan(data_dict, params):
    signals = []
    lb = params["breakout_months"]
    vol_mult = params["vol_surge_mult"]
    acc_mult = params["vol_accum_mult"]
    atr_ratio = params["atr_contraction"]
    bb_buffer = params["bb_buffer"]
    min_turnover = params["min_turnover"]

    for sym, df in data_dict.items():
        prior_max_high = df["High"].shift(1).rolling(lb).max()
        prev_prior_max_high = df["High"].shift(2).rolling(lb).max()

        cond = (
            # 1. Breakout above prior N-month high
            (df["Close"] > prior_max_high) &
            # 2. Freshness check
            (df["Close"].shift(1) <= prev_prior_max_high) &
            # 3. Volume surge vs prior 6M SMA
            (df["Volume"] > df["VOL_SMA_6"].shift(1) * vol_mult) &
            # 4. Trend alignment (Close > EMA12 > EMA24)
            (df["Close"] > df["EMA_12"]) &
            (df["EMA_12"] > df["EMA_24"]) &
            # 5. Prior accumulation
            (df["VOL_SMA_6"].shift(1) > df["VOL_SMA_6"].shift(7) * acc_mult) &
            # 6. Base / Pullback check 3 months ago
            (df["Close"].shift(3) <= df["EMA_6"].shift(3) * 1.015) &
            # 7. Volatility contraction
            (df["ATR_14"].shift(2) <= df["ATR_14"].shift(5) * atr_ratio) &
            # 8. Anti-overextension against Upper Bollinger Band
            (df["Close"] <= df["BB_UPPER"] * bb_buffer) &
            # 9. Minimum monthly turnover filter (INR)
            ((df["Close"] * df["Volume"]) > min_turnover) &
            # Ensure all 6 future months exist in history
            (df["NEXT_6_GREEN_COUNT"].notna())
        )

        matched = df[cond]
        for dt, row in matched.iterrows():
            green_cnt = int(row["NEXT_6_GREEN_COUNT"])
            signals.append({
                "Date": dt,
                "Symbol": sym,
                "Entry": row["Close"],
                "Green_Months": green_cnt,
                "Fwd_6M_Ret": row["FWD_6M_RET"],
                "Win": int(green_cnt >= MIN_GREEN_MONTHS)
            })

    return pd.DataFrame(signals)

# ---------------------------------------------------------
# 4. ITERATIVE GRID SEARCH OPTIMIZER
# ---------------------------------------------------------
def optimize_scanner(data_dict):
    param_grid = {
        "breakout_months": [12, 18, 24, 36],        # Original: 24
        "vol_surge_mult":  [1.5, 1.8, 2.2],         # Original: 1.8
        "vol_accum_mult":  [1.15, 1.25],            # Original: 1.25
        "atr_contraction": [0.90, 0.95, 1.00],      # Original: 0.95
        "bb_buffer":       [1.01, 1.03, 1.05],      # Original: 1.01
        "min_turnover":    [1_000_000, 50_000_000]  # Original: 10L vs 5Cr
    }

    keys, values = zip(*param_grid.items())
    combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]
    print(f"Testing {len(combinations)} parameter combinations...\n")

    results = []
    for params in combinations:
        sig_df = run_gem_scan(data_dict, params)
        total = len(sig_df)
        if total < MIN_TRADES:
            continue

        win_rate = sig_df["Win"].mean() * 100
        avg_green = sig_df["Green_Months"].mean()
        avg_ret = sig_df["Fwd_6M_Ret"].mean() * 100

        results.append({
            **params,
            "Signals": total,
            "Win_Rate_%": round(win_rate, 2),
            "Avg_Green_Mos": round(avg_green, 2),
            "Avg_6M_Ret_%": round(avg_ret, 2)
        })

    # Rank primarily by Win_Rate_%, then Avg_Green_Mos, then Avg_6M_Ret_%
    res_df = pd.DataFrame(results).sort_values(
        by=["Win_Rate_%", "Avg_Green_Mos", "Avg_6M_Ret_%"],
        ascending=False
    )
    return res_df

if __name__ == "__main__":
    market_data = fetch_monthly_data(SYMBOLS, START_DATE)
    leaderboard = optimize_scanner(market_data)

    if leaderboard.empty:
        print("No combinations met MIN_TRADES. Try expanding SYMBOLS or lowering MIN_TRADES.")
    else:
        print(f"=== TOP 10 SETTINGS (TARGET: >= {MIN_GREEN_MONTHS}/6 GREEN MONTHS) ===")
        print(leaderboard.head(10).to_string(index=False))
