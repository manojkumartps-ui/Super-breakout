import itertools
import warnings
import pandas as pd
import streamlit as st
import yfinance as yf

warnings.filterwarnings("ignore")

st.set_page_config(page_title="GEM Scanner Optimizer", layout="wide")
st.title("GEM Breakout Scanner — Iterative Optimizer")

# ---------------------------------------------------------
# SIDEBAR CONFIGURATION
# ---------------------------------------------------------
st.sidebar.header("Backtest Settings")
default_symbols = (
    "RELIANCE.NS, TCS.NS, HDFCBANK.NS, INFY.NS, ICICIBANK.NS, "
    "LT.NS, SBIN.NS, BHARTIARTL.NS, AXISBANK.NS, TITAN.NS, "
    "TRENT.NS, BEL.NS, HAL.NS, ZOMATO.NS, DIXON.NS, "
    "POLYCAB.NS, PERSISTENT.NS, SUZLON.NS, RVNL.NS, IRFC.NS"
)
symbols_input = st.sidebar.text_area("NSE Tickers (comma-separated)", default_symbols, height=130)
start_date = st.sidebar.text_input("Start Date (YYYY-MM-DD)", "2018-01-01")
min_green = st.sidebar.slider("Min Green Months (out of next 6)", 1, 6, 5)
min_trades = st.sidebar.number_input("Min Signals Required", min_value=1, value=5)

# ---------------------------------------------------------
# DATA FETCHING (CACHED)
# ---------------------------------------------------------
@st.cache_data(show_spinner=False)
def fetch_monthly_data(symbols, start_date):
    data = {}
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
                m_df["EMA_6"] = m_df["Close"].ewm(span=6, adjust=False).mean()
                m_df["EMA_12"] = m_df["Close"].ewm(span=12, adjust=False).mean()
                m_df["EMA_24"] = m_df["Close"].ewm(span=24, adjust=False).mean()
                m_df["VOL_SMA_6"] = m_df["Volume"].rolling(6).mean()

                prev_close = m_df["Close"].shift(1)
                tr = pd.concat([
                    m_df["High"] - m_df["Low"],
                    (m_df["High"] - prev_close).abs(),
                    (m_df["Low"] - prev_close).abs()
                ], axis=1).max(axis=1)
                m_df["ATR_14"] = tr.ewm(alpha=1/14, adjust=False).mean()

                bb_mid = m_df["Close"].rolling(20).mean()
                bb_std = m_df["Close"].rolling(20).std()
                m_df["BB_UPPER"] = bb_mid + 2 * bb_std

                is_green = (m_df["Close"] > m_df["Open"]).astype(int)
                m_df["NEXT_6_GREEN_COUNT"] = sum(is_green.shift(-i) for i in range(1, 7))
                m_df["FWD_6M_RET"] = m_df["Close"].shift(-6) / m_df["Close"] - 1.0
                data[sym] = m_df
        except Exception:
            continue
    return data

# ---------------------------------------------------------
# SCANNER & GRID SEARCH
# ---------------------------------------------------------
def run_gem_scan(data_dict, params, min_green_target):
    signals = []
    lb = int(params["breakout_months"])
    for sym, df in data_dict.items():
        prior_max_high = df["High"].shift(1).rolling(lb).max()
        prev_prior_max_high = df["High"].shift(2).rolling(lb).max()

        cond = (
            (df["Close"] > prior_max_high) &
            (df["Close"].shift(1) <= prev_prior_max_high) &
            (df["Volume"] > df["VOL_SMA_6"].shift(1) * params["vol_surge_mult"]) &
            (df["Close"] > df["EMA_12"]) &
            (df["EMA_12"] > df["EMA_24"]) &
            (df["VOL_SMA_6"].shift(1) > df["VOL_SMA_6"].shift(7) * params["vol_accum_mult"]) &
            (df["Close"].shift(3) <= df["EMA_6"].shift(3) * 1.015) &
            (df["ATR_14"].shift(2) <= df["ATR_14"].shift(5) * params["atr_contraction"]) &
            (df["Close"] <= df["BB_UPPER"] * params["bb_buffer"]) &
            ((df["Close"] * df["Volume"]) > params["min_turnover"]) &
            (df["NEXT_6_GREEN_COUNT"].notna())
        )

        for dt, row in df[cond].iterrows():
            green_cnt = int(row["NEXT_6_GREEN_COUNT"])
            signals.append({
                "Date": dt.strftime("%Y-%m-%d"),
                "Symbol": sym,
                "Entry": round(row["Close"], 2),
                "Green_Months": green_cnt,
                "Fwd_6M_Ret_%": round(row["FWD_6M_RET"] * 100, 2),
                "Win": int(green_cnt >= min_green_target)
            })
    return pd.DataFrame(signals)

if st.button("Run Iterative Optimizer", type="primary"):
    symbols = [s.strip().upper() for s in symbols_input.split(",") if s.strip()]
    with st.spinner(f"Downloading data for {len(symbols)} symbols..."):
        market_data = fetch_monthly_data(symbols, start_date)

    param_grid = {
        "breakout_months": [12, 18, 24, 36],
        "vol_surge_mult":  [1.5, 1.8, 2.2],
        "vol_accum_mult":  [1.15, 1.25],
        "atr_contraction": [0.90, 0.95, 1.00],
        "bb_buffer":       [1.01, 1.03, 1.05],
        "min_turnover":    [1_000_000, 50_000_000]
    }
    keys, values = zip(*param_grid.items())
    combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]

    results = []
    progress = st.progress(0)
    for idx, params in enumerate(combinations):
        sig_df = run_gem_scan(market_data, params, min_green)
        if len(sig_df) >= min_trades:
            results.append({
                **params,
                "Signals": len(sig_df),
                "Win_Rate_%": round(sig_df["Win"].mean() * 100, 2),
                "Avg_Green_Mos": round(sig_df["Green_Months"].mean(), 2),
                "Avg_6M_Ret_%": round(sig_df["Fwd_6M_Ret_%"].mean(), 2)
            })
        progress.progress((idx + 1) / len(combinations))

    if not results:
        st.warning("No parameter combinations met the minimum signals threshold. Add more symbols or lower Min Signals.")
    else:
        leaderboard = pd.DataFrame(results).sort_values(
            by=["Win_Rate_%", "Avg_Green_Mos", "Avg_6M_Ret_%"], ascending=False
        )
        st.subheader(f"Top Parameter Combinations (Target: >= {min_green}/6 Green Months)")
        st.dataframe(leaderboard, use_container_width=True)

        best_params = leaderboard.iloc[0].to_dict()
        st.subheader("Individual Signals for #1 Ranked Setting")
        best_signals = run_gem_scan(market_data, best_params, min_green)
        st.dataframe(best_signals, use_container_width=True)
