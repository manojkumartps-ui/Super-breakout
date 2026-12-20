import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta

st.set_page_config(page_title="Institutional Sharpshooter Scanner", layout="wide")
st.title("🎯 Institutional Multi-Year Breakout & Sharpshooter Engine")

STOCKS = {
    "Large Cap": [
        "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS", "BHARTIARTL.NS",
        "INFY.NS", "SBIN.NS", "LT.NS", "TRENT.NS", "BEL.NS", "HAL.NS", "NTPC.NS",
        "SUNPHARMA.NS", "M&M.NS", "BAJFINANCE.NS", "TITAN.NS", "ADANIPORTS.NS", "ZOMATO.NS",
        "DIXON.NS", "BAJAJ-AUTO.NS", "INDHOTEL.NS"
    ],
    "Mid Cap": [
        "POLYCAB.NS", "COFORGE.NS", "KPITTECH.NS", "SUZLON.NS", "RVNL.NS",
        "MAZDOCK.NS", "CUMMINSIND.NS", "ASTRAL.NS", "SUPREMEIND.NS", "CGPOWER.NS",
        "PRESTIGE.NS", "OBEROIRLTY.NS", "BSE.NS", "CDSL.NS", "KAYNES.NS", "APARINDS.NS",
        "PERSISTENT.NS"
    ],
    "Small Cap": [
        "DATAPATTNS.NS", "INOXWIND.NS", "ELECON.NS", "ACTIONCONST.NS", "GRAVITA.NS",
        "NEULANDLAB.NS", "ANANTRAJ.NS", "GVT&D.NS", "TITAGARH.NS", "JWL.NS",
        "TEJASNET.NS", "TARIL.NS", "CENTUM.NS", "PGEL.NS", "SHAKTIPUMP.NS", "HBLENGINE.NS"
    ]
}

# --- Sidebar Controls ---
st.sidebar.header("⚙️ Live Strategy Controls")
caps = st.sidebar.multiselect("Market Caps", list(STOCKS.keys()), default=list(STOCKS.keys()))
yrs = st.sidebar.slider("Backtest History (Years)", 3, 10, 6)
bo_mos = st.sidebar.selectbox("Breakout High Lookback (Months)", [12, 24, 36], index=1)
coil_pct = st.sidebar.slider("Max 20D Coil Range (%)", 5, 30, 16) / 100.0
vol_x = st.sidebar.slider("Volume Spike (x 50DMA)", 1.5, 6.0, 3.0, 0.5)
use_stage2 = st.sidebar.checkbox("Require Stage 2 Trend (50 > 150 > 200 SMA)", value=True)
min_rs_pct = st.sidebar.slider("Min 6M RS vs Nifty 500 (%)", -10, 30, 5) / 100.0
req_months = st.sidebar.slider("Success Rule: Min Months Holding Prior Low", 3, 12, 6)
trail_w = st.sidebar.selectbox("Daily Chart Trailing EMA (Weeks)", [10, 20, 30], index=1)

st.sidebar.markdown("---")
auto_sharpshoot = st.sidebar.checkbox("🎯 Auto-Apply Top Discovered Sharpshooter Filters", value=False)
uploaded_csv = st.sidebar.file_uploader("Optional: Upload NSE EQUITY_L.csv", type=["csv"])

@st.cache_data(ttl=3600)
def get_data(tickers, start, end):
    return yf.download(list(set(tickers + ["^CRSLDX"])), start=start, end=end, group_by="ticker", progress=False)

def compute_indicators(df, nifty_6m, bo_days, trail_w):
    c, h, l, o, v = df["Close"], df["High"], df["Low"], df["Open"], df["Volume"]
    
    # Core Moving Averages & Breakout Levels
    df["SMA50"] = c.rolling(50).mean()
    df["SMA150"] = c.rolling(150).mean()
    df["SMA200"] = c.rolling(200).mean()
    df["SMA200_1M"] = df["SMA200"].shift(21)
    df["BO_Lvl"] = h.shift(1).rolling(bo_days).max()
    df["Coil_20D"] = (h.shift(1).rolling(20).max() - l.shift(1).rolling(20).min()) / l.shift(1).rolling(20).min()
    df["Vol_SMA50"] = v.shift(1).rolling(50).mean()
    df["Trail_EMA"] = c.resample("W-FRI").last().ewm(span=trail_w, adjust=False).mean().reindex(df.index).ffill()

    # ATR
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    df["ATR14"] = tr.rolling(14).mean()

    # RSI (14)
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    df["RSI14"] = 100 - (100 / (1 + gain / (loss + 1e-9)))

    # Bollinger Bands (20, 2)
    bb_mid = c.rolling(20).mean()
    bb_std = c.rolling(20).std()
    bb_up = bb_mid + 2 * bb_std
    bb_lo = bb_mid - 2 * bb_std

    # MACD (12, 26, 9)
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_sig = macd.ewm(span=9, adjust=False).mean()
    macd_hist = macd - macd_sig

    # ADX (14)
    up_move = h.diff()
    dn_move = -l.diff()
    plus_dm = np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0)
    plus_di = 100 * pd.Series(plus_dm, index=df.index).ewm(alpha=1/14, adjust=False).mean() / (df["ATR14"] + 1e-9)
    minus_di = 100 * pd.Series(minus_dm, index=df.index).ewm(alpha=1/14, adjust=False).mean() / (df["ATR14"] + 1e-9)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-9)
    df["ADX14"] = dx.ewm(alpha=1/14, adjust=False).mean()

    # Accumulation Volume Ratio
    up_v = np.where(c > c.shift(1), v, 0.0)
    dn_v = np.where(c < c.shift(1), v, 0.0)
    ud_ratio = pd.Series(up_v, index=df.index).rolling(20).sum() / (pd.Series(dn_v, index=df.index).rolling(20).sum() + 1.0)

    # Relative Strength vs Nifty 500
    rs_6m = (c.pct_change(126) - nifty_6m.reindex(df.index).ffill()) * 100

    # --- 9 Indicators x 5 Structural Matrices (45 Metrics per Candle) ---
    # 1. Price Action
    df["Price | Dist from 20D High (%)"] = ((c - h.shift(1).rolling(20).max()) / (h.shift(1).rolling(20).max() + 1e-9)) * 100
    df["Price | Body Size (x ATR)"] = (c - o).abs() / (df["ATR14"] + 1e-9)
    df["Price | Bar Close Position (%)"] = ((c - l) / (h - l + 1e-9)) * 100
    df["Price | 3-Bar Momentum Thrust (%)"] = c.pct_change(3) * 100
    df["Price | 50D Range Percentile (%)"] = c.rolling(50).rank(pct=True) * 100

    # 2. Volume & Accumulation
    df["Volume | Spike vs 50DMA (x)"] = v / (df["Vol_SMA50"] + 1e-9)
    df["Volume | Up/Down 20D Ratio"] = ud_ratio
    df["Volume | 50D Rank Percentile (%)"] = v.rolling(50).rank(pct=True) * 100
    df["Volume | 3-Bar Vol Expansion (x)"] = v / (v.shift(1).rolling(3).mean() + 1e-9)
    df["Volume | Buying Pressure Ratio"] = (v * ((c - l) / (h - l + 1e-9))) / (df["Vol_SMA50"] + 1e-9)

    # 3. Relative Strength vs Nifty 500
    df["RelStrength | 6M Outperf vs Nifty (%)"] = rs_6m
    df["RelStrength | 20D Outperf vs Nifty (%)"] = (c.pct_change(20) - nifty_6m.reindex(df.index).ffill() * (20/126)) * 100
    df["RelStrength | 50D RS Percentile (%)"] = rs_6m.rolling(50).rank(pct=True) * 100
    df["RelStrength | 3-Bar RS Slope"] = rs_6m.diff(3)
    df["RelStrength | Dist from 52W High (%)"] = ((c - h.rolling(252).max()) / (h.rolling(252).max() + 1e-9)) * 100

    # 4. Moving Averages
    df["MA | Dist Above 50-DMA (%)"] = ((c - df["SMA50"]) / (df["SMA50"] + 1e-9)) * 100
    df["MA | Dist Above 200-DMA (%)"] = ((c - df["SMA200"]) / (df["SMA200"] + 1e-9)) * 100
    df["MA | 50-200 SMA Spread (%)"] = ((df["SMA50"] - df["SMA200"]) / (df["SMA200"] + 1e-9)) * 100
    df["MA | 50-DMA 3-Bar Slope (%)"] = df["SMA50"].pct_change(3) * 100
    df["MA | 50D Spread Percentile (%)"] = df["MA | 50-200 SMA Spread (%)"].rolling(50).rank(pct=True) * 100

    # 5. RSI (14)
    df["RSI | Dist Above 50 Level"] = df["RSI14"] - 50.0
    df["RSI | Raw Value (0-100)"] = df["RSI14"]
    df["RSI | 50D Rank Percentile (%)"] = df["RSI14"].rolling(50).rank(pct=True) * 100
    df["RSI | 3-Bar RSI Thrust"] = df["RSI14"].diff(3)
    df["RSI | Dist From 14D RSI High"] = df["RSI14"] - df["RSI14"].rolling(14).max()

    # 6. Bollinger Bands
    df["BB | Dist Above Midband (%)"] = ((c - bb_mid) / (bb_mid + 1e-9)) * 100
    df["BB | Band Width Squeeze (%)"] = ((bb_up - bb_lo) / (bb_mid + 1e-9)) * 100
    df["BB | %B Position (0-100%)"] = ((c - bb_lo) / (bb_up - bb_lo + 1e-9)) * 100
    df["BB | 3-Bar Bandwidth Change (%)"] = df["BB | Band Width Squeeze (%)"].diff(3)
    df["BB | 50D Squeeze Percentile (%)"] = df["BB | Band Width Squeeze (%)"].rolling(50).rank(pct=True) * 100

    # 7. ATR Volatility
    df["ATR | Normalized ATR (% of Price)"] = (df["ATR14"] / (c + 1e-9)) * 100
    df["ATR | True Range vs ATR14 (x)"] = tr / (df["ATR14"] + 1e-9)
    df["ATR | 50D Volatility Percentile (%)"] = df["ATR | Normalized ATR (% of Price)"].rolling(50).rank(pct=True) * 100
    df["ATR | 3-Bar ATR Expansion (%)"] = df["ATR14"].pct_change(3) * 100
    df["ATR | Coil-to-ATR Compression"] = (df["Coil_20D"] * c) / (df["ATR14"] + 1e-9)

    # 8. MACD
    df["MACD | Dist Above Zero (% Price)"] = (macd / (c + 1e-9)) * 100
    df["MACD | Histogram Size (% Price)"] = (macd_hist / (c + 1e-9)) * 100
    df["MACD | 50D Hist Percentile (%)"] = macd_hist.rolling(50).rank(pct=True) * 100
    df["MACD | 3-Bar Hist Acceleration"] = (macd_hist.diff(3) / (c + 1e-9)) * 100
    df["MACD | Signal Line Spread (% Price)"] = ((macd - macd_sig) / (c + 1e-9)) * 100

    # 9. ADX Trend Strength
    df["ADX | Dist Above 25 Threshold"] = df["ADX14"] - 25.0
    df["ADX | Raw ADX Value"] = df["ADX14"]
    df["ADX | DI+ minus DI- Spread"] = plus_di - minus_di
    df["ADX | 3-Bar ADX Slope"] = df["ADX14"].diff(3)
    df["ADX | 50D ADX Percentile (%)"] = df["ADX14"].rolling(50).rank(pct=True) * 100

    metric_cols = [col for col in df.columns if " | " in col]
    return df, metric_cols

def generate_layman_secrets(ranking_df, s_count, f_count):
    secrets = []
    if ranking_df.empty or s_count < 2 or f_count < 2:
        return ["Run with broader settings (e.g., 12-Month Breakout or higher Coil %) to gather at least 2 Winners (S) and 2 Failures (F) so the pattern detector can compare them."]

    top_rows = ranking_df.head(5)
    for _, r in top_rows.iterrows():
        metric = r["Metric"]
        candle = r["Best Candle"]
        s_val = r["S Median"]
        f_val = r["F Median"]
        direction = "HIGHER" if s_val > f_val else "LOWER"
        timing_txt = "on the exact breakout day (T0)" if candle == "T0" else f"{candle[1]} day(s) BEFORE the breakout ({candle})"

        if "Coil" in metric or "Band Width" in metric or "ATR" in metric:
            advice = f"**Quiet Before the Storm ({candle}):** Winners were much tighter and quieter {timing_txt} (`{s_val}` vs `{f_val}` in failures). **Rule:** Avoid stocks bouncing wildly before breakout—sharpshoot stocks coiled like a compressed spring."
        elif "Dist Above 50-DMA" in metric or "Dist Above 200-DMA" in metric or "Dist from 52W" in metric:
            if s_val < f_val:
                advice = f"**Don't Chase Stretched Stocks ({candle}):** Winners broke out closer to their moving average base (`{s_val}%` vs `{f_val}%` in failures). **Rule:** Skip stocks already extended far above their 50-DMA."
            else:
                advice = f"**Strong Leadership Cushion ({candle}):** Winners already carried stronger upward momentum above their base (`{s_val}%` vs `{f_val}%`). **Rule:** Favor stocks already firmly above key moving averages."
        elif "Volume" in metric or "Buying Pressure" in metric or "Up/Down" in metric:
            advice = f"**Institutional Footprint ({candle}):** Winners showed {direction.lower()} buying volume `{s_val}` vs `{f_val}` {timing_txt}. **Rule:** Demand heavy institutional volume backing the move, not thin retail spikes."
        elif "RSI" in metric or "ADX" in metric or "MACD" in metric:
            advice = f"**Momentum Sweet Spot ({candle}):** `{metric}` sat at `{s_val}` in winners vs `{f_val}` in failures {timing_txt}. **Rule:** Filter for stocks entering this exact momentum zone rather than exhausted extremes."
        elif "RelStrength" in metric:
            advice = f"**Market Leader Effect ({candle}):** Winners were outperforming the Nifty 500 by `{s_val}%` vs `{f_val}%` {timing_txt}. **Rule:** Only pick stocks beating the broader market before they break out."
        else:
            advice = f"**{metric} ({candle}):** Winners averaged `{s_val}` compared to `{f_val}` in failures {timing_txt}. **Rule:** Look for `{metric}` to be {direction.lower()} than `{round((s_val + f_val)/2, 2)}`."

        secrets.append(advice)
    return secrets

# --- Build Universe ---
if uploaded_csv is not None:
    csv_df = pd.read_csv(uploaded_csv)
    sym_col = [c for c in csv_df.columns if "SYMBOL" in c.upper()][0]
    cap_map = {f"{s.strip()}.NS": "Custom NSE" for s in csv_df[sym_col].dropna().unique()[:250]}
else:
    cap_map = {t: c for c in caps for t in STOCKS[c]}

if not cap_map:
    st.warning("Select at least one Market Cap segment in the sidebar.")
else:
    bo_days = bo_mos * 21
    end_d = datetime.today()
    start_d = end_d - timedelta(days=yrs * 365 + bo_mos * 32 + 120)

    with st.spinner("Scanning NSE history & analyzing 45 technical matrices across T-3 to T0..."):
        raw = get_data(list(cap_map.keys()), start_d.strftime("%Y-%m-%d"), end_d.strftime("%Y-%m-%d"))
        nifty_6m = raw["^CRSLDX"]["Close"].dropna().pct_change(126)

        all_trades = []
        monthly_dfs = {}
        daily_dfs = {}
        metric_cols = []

        for t, cat in cap_map.items():
            if t not in raw.columns.levels[0]:
                continue
            df = raw[t].dropna().copy()
            if len(df) < bo_days + 60:
                continue

            df, metric_cols = compute_indicators(df, nifty_6m, bo_days, trail_w)

            cond_bo = (df["Close"] > df["BO_Lvl"]) & (df["Close"].shift(1) <= df["BO_Lvl"])
            cond_coil = df["Coil_20D"] <= coil_pct
            cond_vol = (df["Volume"] >= df["Vol_SMA50"] * vol_x) & (df["Volume | Up/Down 20D Ratio"] >= 1.2)
            cond_rs = (df["RelStrength | 6M Outperf vs Nifty (%)"] / 100.0) >= min_rs_pct
            cond_liq = (df["Close"] * df["Volume"]) >= 15_000_000
            cond_trend = ((df["Close"] > df["SMA50"]) & (df["SMA50"] > df["SMA150"]) & (df["SMA150"] > df["SMA200"]) & (df["SMA200"] > df["SMA200_1M"])) if use_stage2 else (df["Close"] > df["SMA200"])

            df["Sig"] = cond_bo & cond_coil & cond_vol & cond_rs & cond_liq & cond_trend
            df["Buy_M"] = np.nan

            # Monthly OHLCV for Higher-Low Streak Verification
            m_df = df.resample("ME").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna()
            m_df["S_Marker"] = np.nan
            m_df["F_Marker"] = np.nan
            m_df["Label"] = ""

            sig_indices = [df.index.get_loc(dt) for dt in df.index[df["Sig"]]]
            last_sig_dt = None

            for idx in sig_indices:
                if idx < 4:
                    continue
                s_dt = df.index[idx]
                if last_sig_dt is not None and (s_dt - last_sig_dt).days < 180:
                    continue
                last_sig_dt = s_dt
                df.iloc[idx, df.columns.get_loc("Buy_M")] = df["Low"].iloc[idx] * 0.96

                entry_px = df["Close"].iloc[idx]
                m_pos = m_df.index.get_indexer([s_dt], method="bfill")[0]
                if m_pos == -1:
                    continue

                # Count consecutive months holding prior month's low
                hl_streak = 0
                for k in range(m_pos + 1, len(m_df)):
                    if m_df["Low"].iloc[k] >= m_df["Low"].iloc[k - 1]:
                        hl_streak += 1
                    else:
                        break

                months_avail = len(m_df) - 1 - m_pos
                if hl_streak >= req_months:
                    outcome = "S"
                    m_df.iloc[m_pos, m_df.columns.get_loc("S_Marker")] = m_df["Low"].iloc[m_pos] * 0.92
                    m_df.iloc[m_pos, m_df.columns.get_loc("Label")] = f"S ({hl_streak}M)"
                elif months_avail < req_months and hl_streak == months_avail:
                    outcome = "ONGOING"
                    m_df.iloc[m_pos, m_df.columns.get_loc("S_Marker")] = m_df["Low"].iloc[m_pos] * 0.92
                    m_df.iloc[m_pos, m_df.columns.get_loc("Label")] = f"LIVE ({hl_streak}M)"
                else:
                    outcome = "F"
                    m_df.iloc[m_pos, m_df.columns.get_loc("F_Marker")] = m_df["Low"].iloc[m_pos] * 0.92
                    m_df.iloc[m_pos, m_df.columns.get_loc("Label")] = f"F ({hl_streak}M)"

                end_m_idx = min(m_pos + max(hl_streak, 1), len(m_df) - 1)
                streak_ret = ((m_df["Close"].iloc[end_m_idx] - entry_px) / entry_px) * 100
                peak_12m = ((m_df.iloc[m_pos:min(m_pos + 12, len(m_df))]["High"].max() - entry_px) / entry_px) * 100

                row_record = {
                    "Ticker": t.replace(".NS", ""),
                    "Cap": cat,
                    "Outcome": outcome,
                    "Trigger Date": s_dt.strftime("%Y-%m-%d"),
                    "Months Held Higher-Low": hl_streak,
                    "Entry (₹)": round(entry_px, 1),
                    "Streak Return (%)": round(streak_ret, 1),
                    "12M Peak Gain (%)": round(peak_12m, 1)
                }

                for m_col in metric_cols:
                    for lag, tag in [(0, "T0"), (1, "T-1"), (2, "T-2"), (3, "T-3")]:
                        row_record[f"{m_col} [{tag}]"] = df[m_col].iloc[idx - lag]

                all_trades.append(row_record)

            monthly_dfs[t.replace(".NS", "")] = m_df
            daily_dfs[t.replace(".NS", "")] = df

    trades_df = pd.DataFrame(all_trades)

    if trades_df.empty:
        st.warning("No breakouts triggered under these settings. Try lowering Volume Spike or increasing Max 20D Coil Range (%) in the sidebar.")
    else:
        sf_df = trades_df[trades_df["Outcome"].isin(["S", "F"])]
        s_df = sf_df[sf_df["Outcome"] == "S"]
        f_df = sf_df[sf_df["Outcome"] == "F"]

        ranking_rows = []
        if len(s_df) >= 1 and len(f_df) >= 1:
            for m_col in metric_cols:
                best_sep, best_tag, best_s, best_f = -1, "T0", 0, 0
                for tag in ["T0", "T-1", "T-2", "T-3"]:
                    col_name = f"{m_col} [{tag}]"
                    s_med = s_df[col_name].median()
                    f_med = f_df[col_name].median()
                    iqr = sf_df[col_name].quantile(0.75) - sf_df[col_name].quantile(0.25)
                    sep = abs(s_med - f_med) / (iqr + 1e-6)
                    if sep > best_sep:
                        best_sep, best_tag, best_s, best_f = sep, tag, s_med, f_med

                ranking_rows.append({
                    "Indicator": m_col.split(" | ")[0],
                    "Metric": m_col,
                    "Best Candle": best_tag,
                    "S Median": round(best_s, 2),
                    "F Median": round(best_f, 2),
                    "Gap (S - F)": round(best_s - best_f, 2),
                    "Separation Power": round(best_sep, 2)
                })

        ranking_df = pd.DataFrame(ranking_rows).sort_values("Separation Power", ascending=False) if ranking_rows else pd.DataFrame()

        if auto_sharpshoot and not ranking_df.empty and len(s_df) >= 2:
            top3 = ranking_df.head(3)
            mask = pd.Series(True, index=trades_df.index)
            applied_rules = []
            for _, r in top3.iterrows():
                c_name = f"{r['Metric']} [{r['Best Candle']}]"
                thresh = (r["S Median"] + r["F Median"]) / 2.0
                if r["S Median"] > r["F Median"]:
                    mask &= trades_df[c_name] >= thresh
                    applied_rules.append(f"`{c_name} >= {round(thresh, 2)}`")
                else:
                    mask &= trades_df[c_name] <= thresh
                    applied_rules.append(f"`{c_name} <= {round(thresh, 2)}`")
            trades_df = trades_df[mask]
            st.success(f"🎯 **Sharpshooter Mode Active** — Filtered using: {' AND '.join(applied_rules)}")

        closed_eval = trades_df[trades_df["Outcome"].isin(["S", "F"])]
        s_wins = int((closed_eval["Outcome"] == "S").sum())
        total_eval = len(closed_eval)
        win_rate = (s_wins / total_eval * 100) if total_eval > 0 else 0.0
        avg_s_peak = closed_eval[closed_eval["Outcome"] == "S"]["12M Peak Gain (%)"].mean() if s_wins > 0 else 0.0

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Evaluated Signals (S + F)", total_eval)
        c2.metric(f"Winners (S: {req_months}+ Mos Low Held)", f"{s_wins} / {total_eval}")
        c3.metric("S Win Rate", f"{win_rate:.1f}%")
        c4.metric("Avg 12M Peak Gain (S)", f"{avg_s_peak:.1f}%")

        with st.expander("💡 SHARPSHOOTER SECRETS (Plain-English Insights from Your S vs. F Data)", expanded=True):
            secrets_list = generate_layman_secrets(ranking_df, len(s_df), len(f_df))
            for idx_s, sec in enumerate(secrets_list, 1):
                st.markdown(f"**{idx_s}.** {sec}")

        tab1, tab2, tab3 = st.tabs([
            "🏆 Top Separating Metrics (S vs. F)",
            "🔬 T-3 to T0 Candle Drilldown",
            "📊 TradingView Charts & Trade Log"
        ])

        with tab1:
            if ranking_df.empty:
                st.info("Need at least 1 S and 1 F trade to rank metrics.")
            else:
                st.dataframe(ranking_df, use_container_width=True)

        with tab2:
            if not ranking_df.empty and len(s_df) >= 1 and len(f_df) >= 1:
                ind_list = sorted(ranking_df["Indicator"].unique().tolist())
                sel_ind = st.selectbox("Select Indicator to Inspect T-3 → T0 Behavior:", ind_list)
                ind_metrics = [m for m in metric_cols if m.startswith(sel_ind + " | ")]
                sel_metric = st.selectbox("Select Specific Matrix:", ind_metrics)

                candles = ["T-3", "T-2", "T-1", "T0"]
                s_traj = [s_df[f"{sel_metric} [{c}]"].median() for c in candles]
                f_traj = [f_df[f"{sel_metric} [{c}]"].median() for c in candles]

                fig_traj = go.Figure()
                fig_traj.add_trace(go.Scatter(x=candles, y=s_traj, mode="lines+markers+text", text=[round(v, 2) for v in s_traj], textposition="top center", line=dict(color="#00e676", width=3), name="S (Winners: 6M+ Trend)"))
                fig_traj.add_trace(go.Scatter(x=candles, y=f_traj, mode="lines+markers+text", text=[round(v, 2) for v in f_traj], textposition="bottom center", line=dict(color="#ff5252", width=3, dash="dash"), name="F (Failures: Reversed Early)"))
                fig_traj.update_layout(title=f"{sel_metric} — Evolution from T-3 to Breakout (T0)", template="plotly_dark", height=400)
                st.plotly_chart(fig_traj, use_container_width=True)

        with tab3:
            col_a, col_b = st.columns(2)
            with col_a:
                chart_tf = st.radio("Chart Timeframe:", ["Monthly (Verify Higher-Low Streak)", "Daily (Verify Breakout + Trailing EMA)"], horizontal=True)
            with col_b:
                pick = st.selectbox("Select Stock Chart:", sorted(trades_df["Ticker"].unique().tolist()))

            st.dataframe(trades_df[trades_df["Ticker"] == pick][["Ticker", "Cap", "Outcome", "Trigger Date", "Months Held Higher-Low", "Entry (₹)", "Streak Return (%)", "12M Peak Gain (%)"]], use_container_width=True)

            if "Monthly" in chart_tf:
                p_df = monthly_dfs[pick].tail(60)
                fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.80, 0.20], vertical_spacing=0.02)
                fig.add_trace(go.Candlestick(x=p_df.index, open=p_df["Open"], high=p_df["High"], low=p_df["Low"], close=p_df["Close"], name="Monthly"), row=1, col=1)
                s_pts = p_df[p_df["S_Marker"].notna()]
                f_pts = p_df[p_df["F_Marker"].notna()]
                fig.add_trace(go.Scatter(x=s_pts.index, y=s_pts["S_Marker"], mode="markers+text", marker=dict(symbol="triangle-up", size=16, color="#00e676"), text=s_pts["Label"], textposition="bottom center", name="S (Win)"), row=1, col=1)
                fig.add_trace(go.Scatter(x=f_pts.index, y=f_pts["F_Marker"], mode="markers+text", marker=dict(symbol="triangle-up", size=16, color="#ff9100"), text=f_pts["Label"], textposition="bottom center", name="F (Fail)"), row=1, col=1)
                fig.add_trace(go.Bar(x=p_df.index, y=p_df["Volume"], marker_color="#26a69a", opacity=0.6, name="Vol"), row=2, col=1)
            else:
                p_df = daily_dfs[pick].tail(450)
                fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.80, 0.20], vertical_spacing=0.02)
                fig.add_trace(go.Candlestick(x=p_df.index, open=p_df["Open"], high=p_df["High"], low=p_df["Low"], close=p_df["Close"], name="Daily"), row=1, col=1)
                fig.add_trace(go.Scatter(x=p_df.index, y=p_df["Trail_EMA"], line=dict(color="#2962ff", width=2), name=f"{trail_w}W EMA"), row=1, col=1)
                fig.add_trace(go.Scatter(x=p_df.index, y=p_df["BO_Lvl"], line=dict(color="#ab47bc", dash="dash"), name="Breakout Lvl"), row=1, col=1)
                b_pts = p_df[p_df["Buy_M"].notna()]
                fig.add_trace(go.Scatter(x=b_pts.index, y=b_pts["Buy_M"], mode="markers+text", marker=dict(symbol="triangle-up", size=16, color="#00e676"), text=["BUY"]*len(b_pts), textposition="bottom center", name="BUY"), row=1, col=1)
                fig.add_trace(go.Bar(x=p_df.index, y=p_df["Volume"], marker_color="#26a69a", opacity=0.6, name="Vol"), row=2, col=1)

            fig.update_layout(template="plotly_dark", xaxis_rangeslider_visible=False, height=600, margin=dict(l=10, r=10, t=30, b=10))
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("All Triggered Trades")
        st.dataframe(trades_df[["Ticker", "Cap", "Outcome", "Trigger Date", "Months Held Higher-Low", "Entry (₹)", "Streak Return (%)", "12M Peak Gain (%)"]].sort_values("12M Peak Gain (%)", ascending=False), use_container_width=True)
