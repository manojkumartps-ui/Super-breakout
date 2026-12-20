import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import io

st.set_page_config(page_title="Institutional Multi-Year Breakout & 4-Candle Matrix", layout="wide")
st.title("Institutional Multi-Year Breakout Scanner & 4-Candle Matrix (S vs. F)")
st.markdown(
    "Combines the full **Institutional Stage-2 Multi-Year VCP Breakout Scanner** with a "
    "**45-Metric 4-Candle Matrix (T-3 to T0)** comparing **S (6+ Mo Holding Prior Month Low)** vs. **F**, "
    "complete with **one-click CSV / Excel exports**."
)

STOCKS = {
    "Large Cap": [
        "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS", "BHARTIARTL.NS",
        "INFY.NS", "SBIN.NS", "LT.NS", "TRENT.NS", "BEL.NS", "HAL.NS", "NTPC.NS",
        "SUNPHARMA.NS", "M&M.NS", "BAJFINANCE.NS", "TITAN.NS", "ADANIPORTS.NS", "ZOMATO.NS",
        "DIXON.NS", "PERSISTENT.NS", "BAJAJ-AUTO.NS", "INDHOTEL.NS"
    ],
    "Mid Cap": [
        "POLYCAB.NS", "COFORGE.NS", "KPITTECH.NS", "SUZLON.NS", "RVNL.NS",
        "MAZDOCK.NS", "CUMMINSIND.NS", "ASTRAL.NS", "SUPREMEIND.NS", "CGPOWER.NS",
        "PRESTIGE.NS", "OBEROIRLTY.NS", "BSE.NS", "CDSL.NS", "KAYNES.NS", "APARINDS.NS"
    ],
    "Small Cap": [
        "DATAPATTNS.NS", "INOXWIND.NS", "ELECON.NS", "ACTIONCONST.NS", "GRAVITA.NS",
        "NEULANDLAB.NS", "ANANTRAJ.NS", "GVT&D.NS", "TITAGARH.NS", "JWL.NS",
        "TEJASNET.NS", "TARIL.NS", "CENTUM.NS", "PGEL.NS", "SHAKTIPUMP.NS", "HBLENGINE.NS"
    ]
}

# --- Sidebar: Full Institutional Controls ---
st.sidebar.header("1. Universe & History")
caps = st.sidebar.multiselect("Market Cap Categories", list(STOCKS.keys()), default=list(STOCKS.keys()))
yrs = st.sidebar.slider("Backtest History (Years)", 3, 10, 6)
uploaded_csv = st.sidebar.file_uploader("Upload NSE EQUITY_L.csv (Optional)", type=["csv"])

st.sidebar.header("2. Institutional Breakout Rules")
bo_mos = st.sidebar.selectbox("Breakout High Lookback (Months)", [12, 24, 36], index=1)
vcp_days = st.sidebar.slider("Tight Coil Window (Days)", 10, 40, 20)
coil_pct = st.sidebar.slider("Max Coil Range (%)", 5, 35, 18) / 100.0
vol_x = st.sidebar.slider("Breakout Volume Surge (x 50-DMA)", 1.5, 6.0, 2.5, 0.5)
min_updown_vol = st.sidebar.slider("Min 20D Up/Down Volume Ratio", 0.8, 2.5, 1.2, 0.1)
use_stage2 = st.sidebar.checkbox("Require Stage 2 Trend (50 > 150 > 200 SMA)", value=True)
min_rs_pct = st.sidebar.slider("Min 6M Outperformance vs Nifty 500 (%)", -10, 30, 5)
min_turnover_cr = st.sidebar.slider("Min Daily Turnover (INR Crores)", 0.5, 10.0, 1.5, 0.5)

st.sidebar.header("3. Success (S vs F) & Trailing Rules")
req_hl_mos = st.sidebar.slider("Success Rule: Months Holding Prior Month Low", 3, 12, 6)
trail_ema_weeks = st.sidebar.selectbox("Daily Chart Trailing Stop Line", [10, 20, 30], index=1, format_func=lambda x: f"{x}-Week EMA")

@st.cache_data(ttl=3600)
def get_data(tickers, start, end):
    all_t = list(set(tickers + ["^CRSLDX"]))
    return yf.download(all_t, start=start, end=end, group_by="ticker", progress=False)

def compute_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/period, adjust=False).mean()
    rs = gain / (loss + 1e-10)
    return 100 - (100 / (1 + rs))

def compute_adx(df, period=14):
    high, low, close = df["High"], df["Low"], df["Close"]
    plus_dm = high.diff().clip(lower=0)
    minus_dm = (-low.diff()).clip(lower=0)
    plus_dm = np.where(plus_dm > minus_dm, plus_dm, 0.0)
    minus_dm = np.where(minus_dm > high.diff().clip(lower=0), minus_dm, 0.0)
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/period, adjust=False).mean()
    plus_di = 100 * (pd.Series(plus_dm, index=df.index).ewm(alpha=1/period, adjust=False).mean() / (atr + 1e-10))
    minus_di = 100 * (pd.Series(minus_dm, index=df.index).ewm(alpha=1/period, adjust=False).mean() / (atr + 1e-10))
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-10)
    return dx.ewm(alpha=1/period, adjust=False).mean(), atr

def compute_indicator_matrices(df, nifty_6m):
    m = pd.DataFrame(index=df.index)

    df["SMA20"] = df["Close"].rolling(20).mean()
    df["SMA50"] = df["Close"].rolling(50).mean()
    df["SMA150"] = df["Close"].rolling(150).mean()
    df["SMA200"] = df["Close"].rolling(200).mean()
    df["SMA200_1M_AGO"] = df["SMA200"].shift(21)
    df["Vol50"] = df["Volume"].shift(1).rolling(50).mean()
    df["RSI14"] = compute_rsi(df["Close"], 14)
    df["ADX14"], df["ATR14"] = compute_adx(df, 14)

    ema12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema26 = df["Close"].ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_Sig"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_Hist"] = df["MACD"] - df["MACD_Sig"]

    bb_std = df["Close"].rolling(20).std()
    df["BB_Upper"] = df["SMA20"] + 2 * bb_std
    df["BB_Lower"] = df["SMA20"] - 2 * bb_std
    df["BB_Width"] = (df["BB_Upper"] - df["BB_Lower"]) / (df["SMA20"] + 1e-10) * 100

    up_vol = np.where(df["Close"] > df["Close"].shift(1), df["Volume"], 0)
    down_vol = np.where(df["Close"] < df["Close"].shift(1), df["Volume"], 0)
    df["UpDown_Ratio"] = pd.Series(up_vol, index=df.index).shift(1).rolling(20).sum() / (pd.Series(down_vol, index=df.index).shift(1).rolling(20).sum() + 1)
    df["RS_6M"] = (df["Close"].pct_change(126) - nifty_6m.reindex(df.index).ffill()) * 100

    # --- 1. PRICE ACTION & CANDLE STRUCTURE ---
    body = (df["Close"] - df["Open"]).abs()
    rng = (df["High"] - df["Low"]) + 1e-10
    m["Price | 1. Dist from 20D High (%)"] = ((df["Close"] - df["High"].shift(1).rolling(20).max()) / (df["High"].shift(1).rolling(20).max() + 1e-10)) * 100
    m["Price | 2. Body Size (% of ATR)"] = (body / (df["ATR14"] + 1e-10)) * 100
    m["Price | 3. Internal Close Pos (0-100%)"] = ((df["Close"] - df["Low"]) / rng) * 100
    m["Price | 4. 3-Candle Net Gain (%)"] = ((df["Close"] - df["Close"].shift(3)) / (df["Close"].shift(3) + 1e-10)) * 100
    m["Price | 5. Pre-3C Avg Close Pos (%)"] = m["Price | 3. Internal Close Pos (0-100%)"].shift(1).rolling(3).mean()

    # --- 2. VOLUME & INSTITUTIONAL ACCUMULATION ---
    vol_ratio = df["Volume"] / (df["Vol50"] + 1e-10)
    vol_min50 = df["Volume"].rolling(50).min()
    vol_max50 = df["Volume"].rolling(50).max()
    m["Volume | 1. Dist vs 50DMA Vol (x)"] = vol_ratio
    m["Volume | 2. 20D Up/Down Vol Ratio"] = df["UpDown_Ratio"]
    m["Volume | 3. Rel Pos in 50D Vol (0-100%)"] = ((df["Volume"] - vol_min50) / (vol_max50 - vol_min50 + 1e-10)) * 100
    m["Volume | 4. 3-Candle Vol Expansion (x)"] = df["Volume"] / (df["Volume"].shift(1).rolling(3).mean() + 1e-10)
    m["Volume | 5. Pre-3C Avg Vol (x50DMA)"] = vol_ratio.shift(1).rolling(3).mean()

    # --- 3. INSTITUTIONAL RELATIVE STRENGTH (VS NIFTY 500) ---
    rs_min50 = df["RS_6M"].rolling(50).min()
    rs_max50 = df["RS_6M"].rolling(50).max()
    high_52w = df["High"].shift(1).rolling(252).max()
    m["RS_Nifty | 1. Dist from 52W High (%)"] = ((df["Close"] - high_52w) / (high_52w + 1e-10)) * 100
    m["RS_Nifty | 2. 6M Outperformance Size (%)"] = df["RS_6M"]
    m["RS_Nifty | 3. Rel Pos in 50D RS (0-100%)"] = ((df["RS_6M"] - rs_min50) / (rs_max50 - rs_min50 + 1e-10)) * 100
    m["RS_Nifty | 4. 3-Candle RS Thrust (%)"] = df["RS_6M"] - df["RS_6M"].shift(3)
    m["RS_Nifty | 5. Pre-3C Avg 6M RS (%)"] = df["RS_6M"].shift(1).rolling(3).mean()

    # --- 4. MOVING AVERAGES (STAGE 2 ALIGNMENT) ---
    ext50 = ((df["Close"] - df["SMA50"]) / (df["SMA50"] + 1e-10)) * 100
    ma_spread = ((df["SMA50"] - df["SMA200"]) / (df["SMA200"] + 1e-10)) * 100
    ext50_min = ext50.rolling(50).min()
    ext50_max = ext50.rolling(50).max()
    m["MA | 1. Dist Above 50-DMA (%)"] = ext50
    m["MA | 2. 50-200 DMA Spread Size (%)"] = ma_spread
    m["MA | 3. Rel Pos in 50D Ext (0-100%)"] = ((ext50 - ext50_min) / (ext50_max - ext50_min + 1e-10)) * 100
    m["MA | 4. 3-Candle Ext50 Shift (%)"] = ext50 - ext50.shift(3)
    m["MA | 5. Pre-3C Avg Dist 50-DMA (%)"] = ext50.shift(1).rolling(3).mean()

    # --- 5. RSI (14) ---
    rsi_min50 = df["RSI14"].rolling(50).min()
    rsi_max50 = df["RSI14"].rolling(50).max()
    m["RSI | 1. Dist from 50 Neutral Line"] = df["RSI14"] - 50.0
    m["RSI | 2. Single-Bar RSI Jump"] = df["RSI14"] - df["RSI14"].shift(1)
    m["RSI | 3. Rel Pos in 50D RSI (0-100%)"] = ((df["RSI14"] - rsi_min50) / (rsi_max50 - rsi_min50 + 1e-10)) * 100
    m["RSI | 4. 3-Candle RSI Slope"] = df["RSI14"] - df["RSI14"].shift(3)
    m["RSI | 5. Pre-3C Avg RSI Level"] = df["RSI14"].shift(1).rolling(3).mean()

    # --- 6. BOLLINGER BANDS (20, 2) ---
    pct_b = ((df["Close"] - df["BB_Lower"]) / (df["BB_Upper"] - df["BB_Lower"] + 1e-10)) * 100
    bbw_min50 = df["BB_Width"].rolling(50).min()
    bbw_max50 = df["BB_Width"].rolling(50).max()
    m["BB | 1. Dist Above Upper Band (%)"] = ((df["Close"] - df["BB_Upper"]) / (df["BB_Upper"] + 1e-10)) * 100
    m["BB | 2. Band Width Size (%)"] = df["BB_Width"]
    m["BB | 3. Internal %B Position (0-100%+)"] = pct_b
    m["BB | 4. 3-Candle Band Expansion (%)"] = df["BB_Width"] - df["BB_Width"].shift(3)
    m["BB | 5. Pre-3C Squeeze Rank (0-100%)"] = (((df["BB_Width"] - bbw_min50) / (bbw_max50 - bbw_min50 + 1e-10)) * 100).shift(1).rolling(3).mean()

    # --- 7. ATR & VOLATILITY CONTRACTION ---
    atr_pct = (df["ATR14"] / (df["Close"] + 1e-10)) * 100
    atr_sma50 = atr_pct.shift(1).rolling(50).mean()
    atr_min50 = atr_pct.rolling(50).min()
    atr_max50 = atr_pct.rolling(50).max()
    m["ATR | 1. Dist vs 50D Avg ATR (%)"] = ((atr_pct - atr_sma50) / (atr_sma50 + 1e-10)) * 100
    m["ATR | 2. Normalized ATR Size (% Price)"] = atr_pct
    m["ATR | 3. Rel Pos in 50D ATR (0-100%)"] = ((atr_pct - atr_min50) / (atr_max50 - atr_min50 + 1e-10)) * 100
    m["ATR | 4. 3-Candle Bar Range Ratio"] = rng / (rng.shift(1).rolling(3).mean() + 1e-10)
    m["ATR | 5. Pre-3C Avg Range (% ATR)"] = (rng / (df["ATR14"] + 1e-10) * 100).shift(1).rolling(3).mean()

    # --- 8. MACD (12, 26, 9) ---
    macd_norm = (df["MACD"] / (df["Close"] + 1e-10)) * 100
    hist_norm = (df["MACD_Hist"] / (df["Close"] + 1e-10)) * 100
    hist_min50 = hist_norm.rolling(50).min()
    hist_max50 = hist_norm.rolling(50).max()
    m["MACD | 1. Dist Above Zero Line (% Px)"] = macd_norm
    m["MACD | 2. Histogram Size (% Px)"] = hist_norm
    m["MACD | 3. Rel Pos in 50D Hist (0-100%)"] = ((hist_norm - hist_min50) / (hist_max50 - hist_min50 + 1e-10)) * 100
    m["MACD | 4. 3-Candle Hist Thrust (% Px)"] = hist_norm - hist_norm.shift(3)
    m["MACD | 5. Pre-3C Avg Hist (% Px)"] = hist_norm.shift(1).rolling(3).mean()

    # --- 9. ADX (14) TREND STRENGTH ---
    adx_min50 = df["ADX14"].rolling(50).min()
    adx_max50 = df["ADX14"].rolling(50).max()
    m["ADX | 1. Dist Above 20 Trend Threshold"] = df["ADX14"] - 20.0
    m["ADX | 2. Single-Bar ADX Step"] = df["ADX14"] - df["ADX14"].shift(1)
    m["ADX | 3. Rel Pos in 50D ADX (0-100%)"] = ((df["ADX14"] - adx_min50) / (adx_max50 - adx_min50 + 1e-10)) * 100
    m["ADX | 4. 3-Candle ADX Slope"] = df["ADX14"] - df["ADX14"].shift(3)
    m["ADX | 5. Pre-3C Avg ADX Level"] = df["ADX14"].shift(1).rolling(3).mean()

    return m

if uploaded_csv is not None:
    csv_df = pd.read_csv(uploaded_csv)
    sym_col = [c for c in csv_df.columns if "SYMBOL" in c.upper()][0]
    cap_map = {f"{s.strip()}.NS": "Custom NSE CSV" for s in csv_df[sym_col].dropna().unique()[:250]}
else:
    cap_map = {t: c for c in caps for t in STOCKS[c]}

if cap_map:
    bo_days = bo_mos * 21
    end_d = datetime.today()
    start_d = end_d - timedelta(days=yrs * 365 + bo_mos * 32 + 150)
    raw = get_data(list(cap_map.keys()), start_d.strftime("%Y-%m-%d"), end_d.strftime("%Y-%m-%d"))
    nifty_close = raw["^CRSLDX"]["Close"].dropna()
    nifty_6m = nifty_close.pct_change(126)

    trades = []
    live_signals = []
    monthly_charts = {}
    daily_charts = {}

    for t, cat in cap_map.items():
        if t not in raw.columns.levels[0]:
            continue
        df = raw[t].dropna().copy()
        if len(df) < bo_days + 50:
            continue

        mat_df = compute_indicator_matrices(df, nifty_6m)

        df["BO_Lvl"] = df["High"].shift(1).rolling(bo_days).max()
        df["Coil"] = (df["High"].shift(1).rolling(vcp_days).max() - df["Low"].shift(1).rolling(vcp_days).min()) / (df["Low"].shift(1).rolling(vcp_days).min() + 1e-10)
        weekly_ema = df["Close"].resample("W-FRI").last().ewm(span=trail_ema_weeks, adjust=False).mean()
        df["Trail_EMA"] = weekly_ema.reindex(df.index).ffill()

        cond_breakout = (df["Close"] > df["BO_Lvl"]) & (df["Close"].shift(1) <= df["BO_Lvl"])
        cond_coil = df["Coil"] <= coil_pct
        cond_vol = (df["Volume"] >= df["Vol50"] * vol_x) & (df["UpDown_Ratio"] >= min_updown_vol)
        cond_rs = df["RS_6M"] >= min_rs_pct
        cond_liq = (df["Close"] * df["Volume"]) >= (min_turnover_cr * 10_000_000)

        if use_stage2:
            cond_trend = (df["Close"] > df["SMA50"]) & (df["SMA50"] > df["SMA150"]) & (df["SMA150"] > df["SMA200"]) & (df["SMA200"] > df["SMA200_1M_AGO"])
        else:
            cond_trend = (df["Close"] > df["SMA50"]) & (df["SMA50"] > df["SMA200"])

        df["Sig"] = cond_breakout & cond_coil & cond_vol & cond_rs & cond_liq & cond_trend
        df["Daily_Buy_Marker"] = np.where(df["Sig"], df["Low"] * 0.96, np.nan)

        recent_sigs = df.tail(5)
        if recent_sigs["Sig"].any():
            last_row = recent_sigs[recent_sigs["Sig"]].iloc[-1]
            live_signals.append({
                "Ticker": t.replace(".NS", ""),
                "Category": cat,
                "Trigger Date": last_row.name.strftime("%Y-%m-%d"),
                "Trigger Close (INR)": round(last_row["Close"], 2),
                "Current Price (INR)": round(df["Close"].iloc[-1], 2),
                "Vol Surge (x)": round(last_row["Volume"] / (last_row["Vol50"] + 1e-10), 1),
                "Up/Down Vol (20D)": round(last_row["UpDown_Ratio"], 2),
                "6M RS vs Nifty (%)": round(last_row["RS_6M"], 1)
            })

        m_df = df.resample("ME").agg({
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum"
        }).dropna()
        m_df["Win_Marker"] = np.nan
        m_df["Fail_Marker"] = np.nan
        m_df["Win_Text"] = ""
        m_df["Fail_Text"] = ""

        sig_dates = df.index[df["Sig"]].tolist()
        last_trig_dt = None

        for s_dt in sig_dates:
            if last_trig_dt is not None and (s_dt - last_trig_dt).days < 180:
                continue
            last_trig_dt = s_dt

            s_loc = df.index.get_loc(s_dt)
            if s_loc < 4:
                continue

            entry_px = df["Close"].iloc[s_loc]
            m_pos = m_df.index.get_indexer([s_dt], method="bfill")[0]
            if m_pos < 1:
                continue

            hl_streak = 0
            for k in range(m_pos + 1, len(m_df)):
                if m_df["Low"].iloc[k] >= m_df["Low"].iloc[k - 1]:
                    hl_streak += 1
                else:
                    break

            months_available = len(m_df) - 1 - m_pos
            succeeded = hl_streak >= req_hl_mos

            end_m_idx = min(m_pos + max(hl_streak, 1), len(m_df) - 1)
            streak_exit_px = m_df["Close"].iloc[end_m_idx]
            streak_ret = ((streak_exit_px - entry_px) / entry_px) * 100

            fwd_window = m_df.iloc[m_pos:min(m_pos + 12, len(m_df))]
            peak_ret = ((fwd_window["High"].max() - entry_px) / entry_px) * 100

            m_low = m_df["Low"].iloc[m_pos]
            if succeeded:
                m_df.iloc[m_pos, m_df.columns.get_loc("Win_Marker")] = m_low * 0.92
                m_df.iloc[m_pos, m_df.columns.get_loc("Win_Text")] = f"S ({hl_streak}M)"
                outcome = "S"
            elif months_available < req_hl_mos and hl_streak == months_available:
                m_df.iloc[m_pos, m_df.columns.get_loc("Win_Marker")] = m_low * 0.92
                m_df.iloc[m_pos, m_df.columns.get_loc("Win_Text")] = f"ONGOING ({hl_streak}M)"
                outcome = "ONGOING"
            else:
                m_df.iloc[m_pos, m_df.columns.get_loc("Fail_Marker")] = m_low * 0.92
                m_df.iloc[m_pos, m_df.columns.get_loc("Fail_Text")] = f"F ({hl_streak}M)"
                outcome = "F"

            trade_record = {
                "Ticker": t.replace(".NS", ""),
                "Cap": cat,
                "Outcome": outcome,
                "Trigger Date": s_dt.strftime("%Y-%m-%d"),
                "HL Months": hl_streak,
                "Entry (INR)": round(entry_px, 1),
                "HL Return (%)": round(streak_ret, 1),
                "12M Peak (%)": round(peak_ret, 1)
            }

            t0_vals = mat_df.iloc[s_loc].to_dict()
            for k_name, v_val in t0_vals.items():
                trade_record[k_name] = round(float(v_val), 2) if pd.notna(v_val) else np.nan

            for lag in [1, 2, 3]:
                lag_vals = mat_df.iloc[s_loc - lag].to_dict()
                for k_name, v_val in lag_vals.items():
                    trade_record[f"T-{lag} | {k_name}"] = round(float(v_val), 2) if pd.notna(v_val) else np.nan

            trades.append(trade_record)

        monthly_charts[t.replace(".NS", "")] = m_df
        daily_charts[t.replace(".NS", "")] = df

    t_df = pd.DataFrame(trades)
    live_df = pd.DataFrame(live_signals)

    if t_df.empty:
        st.warning("No breakouts found with current settings. Try loosening Max Coil Range (%), Volume Surge, or Up/Down Volume Ratio in the sidebar.")
    else:
        eval_df = t_df[t_df["Outcome"].isin(["S", "F"])]
        s_df = eval_df[eval_df["Outcome"] == "S"]
        f_df = eval_df[eval_df["Outcome"] == "F"]

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Completed Signals (S + F)", len(eval_df))
        c2.metric(f"Success (S: {req_hl_mos}+ Mo HL)", len(s_df))
        c3.metric(f"Failure (F: <{req_hl_mos} Mo HL)", len(f_df))
        c4.metric("S Win Rate", f"{(len(s_df)/max(len(eval_df),1))*100:.1f}%")
        c5.metric("Avg Peak Gain (S)", f"{s_df['12M Peak (%)'].mean():.1f}%" if not s_df.empty else "0.0%")

        base_matrix_cols = [c for c in t_df.columns if " | " in c and not c.startswith("T-")]

        # Compute Separation Ranking DataFrame for display & export
        rank_df = pd.DataFrame()
        if not s_df.empty and not f_df.empty:
            rank_rows = []
            for col in base_matrix_cols:
                ind_name, metric_name = col.split(" | ", 1)
                s_med = s_df[col].median()
                f_med = f_df[col].median()
                combined_iqr = (eval_df[col].quantile(0.75) - eval_df[col].quantile(0.25)) + 1e-6
                sep_score = abs(s_med - f_med) / combined_iqr
                rank_rows.append({
                    "Indicator": ind_name,
                    "5-Matrix Dimension": metric_name,
                    f"S Median (n={len(s_df)})": round(s_med, 2),
                    f"F Median (n={len(f_df)})": round(f_med, 2),
                    "Gap (S - F)": round(s_med - f_med, 2),
                    "Separation Power": round(sep_score, 2)
                })
            rank_df = pd.DataFrame(rank_rows).sort_values(by="Separation Power", ascending=False)

        # --- ONE-CLICK EXPORT BAR AT TOP ---
        st.markdown("### Export Full Backtest & 4-Candle Matrix for Slice & Dice")
        exp_col1, exp_col2, exp_col3 = st.columns(3)
        with exp_col1:
            full_csv = t_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Download Full Trade + 4-Candle Matrix (CSV)",
                data=full_csv,
                file_name=f"breakout_4candle_matrix_{datetime.today().strftime('%Y%m%d')}.csv",
                mime="text/csv",
                use_container_width=True
            )
        with exp_col2:
            if not rank_df.empty:
                rank_csv = rank_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Download 45-Metric S vs F Ranking (CSV)",
                    data=rank_csv,
                    file_name=f"metric_separation_ranking_{datetime.today().strftime('%Y%m%d')}.csv",
                    mime="text/csv",
                    use_container_width=True
                )
        with exp_col3:
            # Multi-sheet Excel export
            excel_buf = io.BytesIO()
            with pd.ExcelWriter(excel_buf, engine="openpyxl") as writer:
                t_df.to_excel(writer, sheet_name="All_Signals_T0_to_T-3", index=False)
                if not rank_df.empty:
                    rank_df.to_excel(writer, sheet_name="45_Metric_Ranking", index=False)
                if not live_df.empty:
                    live_df.to_excel(writer, sheet_name="Live_5Day_Triggers", index=False)
            st.download_button(
                label="Download Multi-Sheet Workbook (Excel .xlsx)",
                data=excel_buf.getvalue(),
                file_name=f"institutional_breakout_study_{datetime.today().strftime('%Y%m%d')}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True
            )

        tab1, tab2, tab3, tab4 = st.tabs([
            "1. Master 45-Metric Ranking (S vs. F)",
            "2. Indicator 5-Matrix & T-3 to T0 Drilldown",
            "3. TradingView Charts (Monthly & Daily)",
            "4. Live Signals & Full Data Table"
        ])

        with tab1:
            st.subheader("Top Separating Metrics Across All 9 Indicators (Ranked by S vs. F Separation)")
            if not rank_df.empty:
                st.dataframe(rank_df, use_container_width=True, height=520)
            else:
                st.info("Need both S and F trades in the sample to compute side-by-side separation.")

        with tab2:
            st.subheader("Inspect 5 Matrices Across T-3, T-2, T-1, and T0 (Breakout Candle)")
            indicators = ["Price", "Volume", "RS_Nifty", "MA", "RSI", "BB", "ATR", "MACD", "ADX"]
            chosen_ind = st.selectbox("Select Indicator to View Its 5 Matrices Across T-3 to T0:", indicators)

            ind_cols = [c for c in base_matrix_cols if c.startswith(f"{chosen_ind} | ")]
            if not s_df.empty and not f_df.empty:
                candle_rows = []
                for col in ind_cols:
                    metric_label = col.split(" | ", 1)[1]
                    row_dict = {"Matrix Rule": metric_label}
                    for lag_lbl, prefix in [("T-3", "T-3 | "), ("T-2", "T-2 | "), ("T-1", "T-1 | "), ("T0 (Breakout)", "")]:
                        col_key = f"{prefix}{col}"
                        s_val = round(s_df[col_key].median(), 2)
                        f_val = round(f_df[col_key].median(), 2)
                        row_dict[f"{lag_lbl} [S vs F]"] = f"{s_val}  vs  {f_val}"
                    candle_rows.append(row_dict)
                st.dataframe(pd.DataFrame(candle_rows), use_container_width=True)

                chosen_metric = st.selectbox("Plot T-3 -> T0 Trajectory for Matrix:", ind_cols)
                traj_data = []
                for outcome_grp, grp_df in [("Success (S)", s_df), ("Failure (F)", f_df)]:
                    for step_name, pfx in [("T-3", "T-3 | "), ("T-2", "T-2 | "), ("T-1", "T-1 | "), ("T0 (Trigger)", "")]:
                        traj_data.append({
                            "Candle": step_name,
                            "Group": outcome_grp,
                            "Median Value": grp_df[f"{pfx}{chosen_metric}"].median()
                        })
                traj_df = pd.DataFrame(traj_data)
                fig_traj = go.Figure()
                for grp_name, color in [("Success (S)", "#00e676"), ("Failure (F)", "#ff9100")]:
                    sub = traj_df[traj_df["Group"] == grp_name]
                    fig_traj.add_trace(go.Scatter(
                        x=sub["Candle"], y=sub["Median Value"], mode="lines+markers+text",
                        text=sub["Median Value"].round(2), textposition="top center",
                        line=dict(color=color, width=3), marker=dict(size=10), name=grp_name
                    ))
                fig_traj.update_layout(
                    title=f"Pre-Breakout Evolution (T-3 to T0): {chosen_metric}",
                    template="plotly_dark", paper_bgcolor="#131722", plot_bgcolor="#131722", height=400
                )
                st.plotly_chart(fig_traj, use_container_width=True)

        with tab3:
            c_left, c_mid, c_right = st.columns([2, 2, 1])
            with c_left:
                filt = st.radio("Filter Stocks:", ["All", "Only S (Success)", "Only F (Failure)"], horizontal=True)
            f_sub = s_df if filt == "Only S (Success)" else (f_df if filt == "Only F (Failure)" else t_df)
            s_choices = sorted(f_sub["Ticker"].unique().tolist()) if not f_sub.empty else sorted(t_df["Ticker"].unique().tolist())
            with c_mid:
                pick = st.selectbox("Select Stock:", s_choices)
            with c_right:
                tf_choice = st.radio("Chart Timeframe:", ["Monthly (Higher-Lows)", "Daily (Entry & 20W EMA)"], horizontal=False)

            if pick in monthly_charts:
                st.dataframe(t_df[t_df["Ticker"] == pick][["Ticker", "Cap", "Outcome", "Trigger Date", "HL Months", "Entry (INR)", "HL Return (%)", "12M Peak (%)"]], use_container_width=True)
                if tf_choice == "Monthly (Higher-Lows)":
                    p_df = monthly_charts[pick].tail(60)
                    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.80, 0.20], vertical_spacing=0.02)
                    fig.add_trace(go.Candlestick(
                        x=p_df.index, open=p_df["Open"], high=p_df["High"], low=p_df["Low"], close=p_df["Close"],
                        increasing_line_color="#00e676", decreasing_line_color="#ff1744",
                        increasing_fillcolor="#00e676", decreasing_fillcolor="#ff1744", name="Monthly"
                    ), row=1, col=1)
                    wins = p_df[p_df["Win_Marker"].notna()]
                    if not wins.empty:
                        fig.add_trace(go.Scatter(x=wins.index, y=wins["Win_Marker"], mode="markers+text", marker=dict(symbol="triangle-up", size=18, color="#00e676"), text=wins["Win_Text"], textposition="bottom center", name="S (Success)"), row=1, col=1)
                    fails = p_df[p_df["Fail_Marker"].notna()]
                    if not fails.empty:
                        fig.add_trace(go.Scatter(x=fails.index, y=fails["Fail_Marker"], mode="markers+text", marker=dict(symbol="triangle-up", size=18, color="#ff9100"), text=fails["Fail_Text"], textposition="bottom center", name="F (Failure)"), row=1, col=1)
                    vol_colors = ["#00e676" if c >= o else "#ff1744" for c, o in zip(p_df["Close"], p_df["Open"])]
                    fig.add_trace(go.Bar(x=p_df.index, y=p_df["Volume"], marker_color=vol_colors, opacity=0.6, name="Monthly Vol"), row=2, col=1)
                    fig.update_layout(title=f"{pick} - Monthly Higher-Low Verification", template="plotly_dark", paper_bgcolor="#131722", plot_bgcolor="#131722", xaxis_rangeslider_visible=False, height=580)
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    d_df = daily_charts[pick].tail(500)
                    fig_d = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.80, 0.20], vertical_spacing=0.02)
                    fig_d.add_trace(go.Candlestick(
                        x=d_df.index, open=d_df["Open"], high=d_df["High"], low=d_df["Low"], close=d_df["Close"],
                        increasing_line_color="#26a69a", decreasing_line_color="#ef5350",
                        increasing_fillcolor="#26a69a", decreasing_fillcolor="#ef5350", name="Daily"
                    ), row=1, col=1)
                    fig_d.add_trace(go.Scatter(x=d_df.index, y=d_df["Trail_EMA"], line=dict(color="#2962ff", width=2), name=f"{trail_ema_weeks}W EMA"), row=1, col=1)
                    fig_d.add_trace(go.Scatter(x=d_df.index, y=d_df["BO_Lvl"], line=dict(color="#ab47bc", dash="dash"), name="Breakout Level"), row=1, col=1)
                    d_buys = d_df[d_df["Daily_Buy_Marker"].notna()]
                    if not d_buys.empty:
                        fig_d.add_trace(go.Scatter(x=d_buys.index, y=d_buys["Daily_Buy_Marker"], mode="markers+text", marker=dict(symbol="triangle-up", size=16, color="#00e676"), text=["BUY"]*len(d_buys), textposition="bottom center", name="Daily Trigger"), row=1, col=1)
                    vol_colors_d = ["#26a69a" if c >= o else "#ef5350" for c, o in zip(d_df["Close"], d_df["Open"])]
                    fig_d.add_trace(go.Bar(x=d_df.index, y=d_df["Volume"], marker_color=vol_colors_d, opacity=0.6, name="Daily Vol"), row=2, col=1)
                    fig_d.update_layout(title=f"{pick} - Daily Breakout & {trail_ema_weeks}-Week Trailing EMA", template="plotly_dark", paper_bgcolor="#131722", plot_bgcolor="#131722", xaxis_rangeslider_visible=False, height=580)
                    st.plotly_chart(fig_d, use_container_width=True)

        with tab4:
            st.subheader("Recent Live Triggers (Last 5 Trading Days)")
            if live_df.empty:
                st.info("No stocks triggered in the last 5 trading days under current settings.")
            else:
                st.dataframe(live_df, use_container_width=True)

            st.subheader("Complete Historical S vs. F Dataset (All 180+ Columns: T0, T-1, T-2, T-3)")
            st.dataframe(t_df, use_container_width=True)
