import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta

st.set_page_config(page_title="Monthly Breakout Sharpshooter (All 9 Indicators)", layout="wide")
st.title("🎯 Full-Spectrum Monthly Breakout & M-3 to M0 Sharpshooter")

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

# --- Sidebar Controls (All in Months) ---
st.sidebar.header("⚙️ Monthly Strategy Controls")
caps = st.sidebar.multiselect("Market Caps", list(STOCKS.keys()), default=list(STOCKS.keys()))
yrs = st.sidebar.slider("Backtest History (Years)", 4, 15, 8)
bo_mos = st.sidebar.selectbox("Monthly Breakout Lookback", [12, 24, 36], index=1, format_func=lambda x: f"{x}-Month High")
coil_mos = st.sidebar.slider("Pre-Breakout Base Window (Months)", 3, 12, 6)
max_coil_pct = st.sidebar.slider("Max Base Range (%)", 15, 60, 35) / 100.0
vol_x = st.sidebar.slider("Breakout Month Volume Surge (x 12M Avg)", 1.2, 4.0, 1.8, 0.2)
req_months = st.sidebar.slider("Success Rule: Min Months Holding Prior Low", 3, 12, 6)

st.sidebar.markdown("---")
num_auto_rules = st.sidebar.slider("Number of Top Rules to Auto-Apply", 2, 9, 4)
auto_sharpshoot = st.sidebar.checkbox("🎯 Auto-Apply Top Discovered Monthly Filters", value=False)
uploaded_csv = st.sidebar.file_uploader("Optional: Upload NSE EQUITY_L.csv", type=["csv"])

@st.cache_data(ttl=3600)
def get_data(tickers, start, end):
    return yf.download(list(set(tickers + ["^CRSLDX"])), start=start, end=end, group_by="ticker", progress=False)

def compute_monthly_indicators(m_df, nifty_m_6m, bo_mos, coil_mos):
    c, h, l, o, v = m_df["Close"], m_df["High"], m_df["Low"], m_df["Open"], m_df["Volume"]

    # Monthly Moving Averages & Base Levels
    m_df["EMA6"] = c.ewm(span=6, adjust=False).mean()
    m_df["EMA12"] = c.ewm(span=12, adjust=False).mean()
    m_df["EMA24"] = c.ewm(span=24, adjust=False).mean()
    m_df["BO_Lvl"] = h.shift(1).rolling(bo_mos).max()
    m_df["Base_Range"] = (h.shift(1).rolling(coil_mos).max() - l.shift(1).rolling(coil_mos).min()) / (l.shift(1).rolling(coil_mos).min() + 1e-9)
    m_df["Vol_Avg12"] = v.shift(1).rolling(12).mean()

    # Monthly ATR (14 Months)
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    m_df["ATR14"] = tr.rolling(14).mean()

    # Monthly RSI (14 Months)
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    m_df["RSI14"] = 100 - (100 / (1 + gain / (loss + 1e-9)))

    # Monthly Bollinger Bands (20 Months, 2 SD)
    bb_mid = c.rolling(20).mean()
    bb_std = c.rolling(20).std()
    bb_up = bb_mid + 2 * bb_std
    bb_lo = bb_mid - 2 * bb_std

    # Monthly MACD (12, 26, 9 Months)
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    macd_sig = macd.ewm(span=9, adjust=False).mean()
    macd_hist = macd - macd_sig

    # Monthly ADX (14 Months)
    up_move = h.diff()
    dn_move = -l.diff()
    plus_dm = np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0)
    plus_di = 100 * pd.Series(plus_dm, index=m_df.index).ewm(alpha=1/14, adjust=False).mean() / (m_df["ATR14"] + 1e-9)
    minus_di = 100 * pd.Series(minus_dm, index=m_df.index).ewm(alpha=1/14, adjust=False).mean() / (m_df["ATR14"] + 1e-9)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-9)
    m_df["ADX14"] = dx.ewm(alpha=1/14, adjust=False).mean()

    # Monthly Up/Down Accumulation Ratio (6 Months)
    up_v = np.where(c > c.shift(1), v, 0.0)
    dn_v = np.where(c < c.shift(1), v, 0.0)
    ud_ratio = pd.Series(up_v, index=m_df.index).rolling(6).sum() / (pd.Series(dn_v, index=m_df.index).rolling(6).sum() + 1.0)

    # Monthly Relative Strength vs Nifty 500 (6-Month Outperformance)
    rs_6m = (c.pct_change(6) - nifty_m_6m.reindex(m_df.index).ffill()) * 100

    # --- 9 Monthly Indicators x 5 Matrices (45 Monthly Metrics per Candle) ---
    # 1. Price Action (Monthly)
    m_df["Price | Dist from 6M High (%)"] = ((c - h.shift(1).rolling(6).max()) / (h.shift(1).rolling(6).max() + 1e-9)) * 100
    m_df["Price | Monthly Body Size (x ATR)"] = (c - o).abs() / (m_df["ATR14"] + 1e-9)
    m_df["Price | Monthly Close Position (%)"] = ((c - l) / (h - l + 1e-9)) * 100
    m_df["Price | 3-Month Thrust (%)"] = c.pct_change(3) * 100
    m_df["Price | 24M Range Percentile (%)"] = c.rolling(24).rank(pct=True) * 100

    # 2. Volume & Accumulation (Monthly)
    m_df["Volume | Surge vs 12M Avg (x)"] = v / (m_df["Vol_Avg12"] + 1e-9)
    m_df["Volume | 6M Up/Down Vol Ratio"] = ud_ratio
    m_df["Volume | 24M Rank Percentile (%)"] = v.rolling(24).rank(pct=True) * 100
    m_df["Volume | 3-Month Vol Expansion (x)"] = v / (v.shift(1).rolling(3).mean() + 1e-9)
    m_df["Volume | Monthly Buying Pressure"] = (v * ((c - l) / (h - l + 1e-9))) / (m_df["Vol_Avg12"] + 1e-9)

    # 3. Relative Strength vs Nifty 500 (Monthly)
    m_df["RelStrength | 6M Outperf vs Nifty (%)"] = rs_6m
    m_df["RelStrength | 3M Outperf vs Nifty (%)"] = (c.pct_change(3) - nifty_m_6m.reindex(m_df.index).ffill() * 0.5) * 100
    m_df["RelStrength | 24M RS Percentile (%)"] = rs_6m.rolling(24).rank(pct=True) * 100
    m_df["RelStrength | 3-Month RS Slope"] = rs_6m.diff(3)
    m_df["RelStrength | Dist from 12M High (%)"] = ((c - h.rolling(12).max()) / (h.rolling(12).max() + 1e-9)) * 100

    # 4. Monthly Moving Averages
    m_df["MA | Dist Above 6-Month EMA (%)"] = ((c - m_df["EMA6"]) / (m_df["EMA6"] + 1e-9)) * 100
    m_df["MA | Dist Above 12-Month EMA (%)"] = ((c - m_df["EMA12"]) / (m_df["EMA12"] + 1e-9)) * 100
    m_df["MA | 6M-24M EMA Spread (%)"] = ((m_df["EMA6"] - m_df["EMA24"]) / (m_df["EMA24"] + 1e-9)) * 100
    m_df["MA | 6M EMA 3-Month Slope (%)"] = m_df["EMA6"].pct_change(3) * 100
    m_df["MA | 24M Spread Percentile (%)"] = m_df["MA | 6M-24M EMA Spread (%)"].rolling(24).rank(pct=True) * 100

    # 5. Monthly RSI (14)
    m_df["RSI | Dist Above 50 Level"] = m_df["RSI14"] - 50.0
    m_df["RSI | Monthly RSI Value"] = m_df["RSI14"]
    m_df["RSI | 24M Rank Percentile (%)"] = m_df["RSI14"].rolling(24).rank(pct=True) * 100
    m_df["RSI | 3-Month RSI Thrust"] = m_df["RSI14"].diff(3)
    m_df["RSI | Dist From 12M RSI High"] = m_df["RSI14"] - m_df["RSI14"].rolling(12).max()

    # 6. Monthly Bollinger Bands
    m_df["BB | Dist Above 20M Midband (%)"] = ((c - bb_mid) / (bb_mid + 1e-9)) * 100
    m_df["BB | Monthly Band Width Squeeze (%)"] = ((bb_up - bb_lo) / (bb_mid + 1e-9)) * 100
    m_df["BB | Monthly %B Position (%)"] = ((c - bb_lo) / (bb_up - bb_lo + 1e-9)) * 100
    m_df["BB | 3-Month Bandwidth Change (%)"] = m_df["BB | Monthly Band Width Squeeze (%)"].diff(3)
    m_df["BB | 24M Squeeze Percentile (%)"] = m_df["BB | Monthly Band Width Squeeze (%)"].rolling(24).rank(pct=True) * 100

    # 7. Monthly ATR Volatility
    m_df["ATR | Monthly ATR (% of Price)"] = (m_df["ATR14"] / (c + 1e-9)) * 100
    m_df["ATR | Monthly Range vs ATR14 (x)"] = tr / (m_df["ATR14"] + 1e-9)
    m_df["ATR | 24M Volatility Percentile (%)"] = m_df["ATR | Monthly ATR (% of Price)"].rolling(24).rank(pct=True) * 100
    m_df["ATR | 3-Month ATR Expansion (%)"] = m_df["ATR14"].pct_change(3) * 100
    m_df["ATR | Base-to-ATR Compression"] = (m_df["Base_Range"] * c) / (m_df["ATR14"] + 1e-9)

    # 8. Monthly MACD
    m_df["MACD | Dist Above Zero (% Price)"] = (macd / (c + 1e-9)) * 100
    m_df["MACD | Histogram Size (% Price)"] = (macd_hist / (c + 1e-9)) * 100
    m_df["MACD | 24M Hist Percentile (%)"] = macd_hist.rolling(24).rank(pct=True) * 100
    m_df["MACD | 3-Month Hist Acceleration"] = (macd_hist.diff(3) / (c + 1e-9)) * 100
    m_df["MACD | Signal Spread (% Price)"] = ((macd - macd_sig) / (c + 1e-9)) * 100

    # 9. Monthly ADX
    m_df["ADX | Dist Above 25 Threshold"] = m_df["ADX14"] - 25.0
    m_df["ADX | Monthly ADX Value"] = m_df["ADX14"]
    m_df["ADX | DI+ minus DI- Spread"] = plus_di - minus_di
    m_df["ADX | 3-Month ADX Slope"] = m_df["ADX14"].diff(3)
    m_df["ADX | 24M ADX Percentile (%)"] = m_df["ADX14"].rolling(24).rank(pct=True) * 100

    metric_cols = [col for col in m_df.columns if " | " in col]
    return m_df, metric_cols

def explain_single_metric(r):
    ind = r["Indicator"]
    metric = r["Metric"].split(" | ")[1]
    candle = r["Best Candle"]
    s_val = r["S Median"]
    f_val = r["F Median"]
    sep = r["Separation Power"]
    is_higher = s_val > f_val
    comp_word = "HIGHER" if is_higher else "LOWER"
    op_sign = ">=" if is_higher else "<="
    midpoint = round((s_val + f_val) / 2.0, 2)

    when_txt = (
        "during the **Breakout Month (M0)**" if candle == "M0"
        else f"**{candle[2]} month(s) BEFORE the breakout ({candle})**"
    )

    if sep >= 0.75:
        strength_badge = "🔥 **STRONG EDGE**"
    elif sep >= 0.40:
        strength_badge = "✅ **MODERATE EDGE**"
    else:
        strength_badge = "⚪ **WEAK / NOISY** (Does not strongly separate S from F)"

    if ind == "Volume":
        why = "Institutions were quietly accumulating shares before the breakout." if is_higher else "Supply dried up to ultra-low volume before erupting."
    elif ind == "RelStrength":
        why = "The stock was already leading the Nifty 500 before breaking out." if is_higher else "The stock had NOT yet over-extended ahead of the index—leaving fresh room for a 6+ month run."
    elif ind in ["BB", "ATR"]:
        why = "Monthly volatility expanded decisively as buyers overwhelmed resistance." if is_higher else "Monthly price swings compressed into a tight spring before launching."
    elif ind == "MA":
        why = "The monthly trend structure was already firmly established above key EMAs." if is_higher else "The stock launched right off its moving-average base instead of chasing far above it."
    elif ind in ["RSI", "MACD", "ADX"]:
        why = "Multi-month trend momentum was actively accelerating rather than flat." if is_higher else "Momentum was resetting from a cool, uncrowded zone instead of overbought exhaustion."
    else:
        why = "Stronger monthly price thrust separated sustained trends from weak breakouts." if is_higher else "Tighter, controlled monthly price action prevented early blow-off reversals."

    return {
        "Indicator": ind,
        "Strength": strength_badge,
        "Best Metric & Month": f"{metric} [{candle}]",
        "S vs F": f"Winners: `{s_val}` vs Failures: `{f_val}` ({comp_word} {when_txt})",
        "Meaning & Rule": f"{why} **Rule:** `{metric} [{candle}] {op_sign} {midpoint}`"
    }

# --- Universe Setup ---
if uploaded_csv is not None:
    csv_df = pd.read_csv(uploaded_csv)
    sym_col = [c for c in csv_df.columns if "SYMBOL" in c.upper()][0]
    cap_map = {f"{s.strip()}.NS": "Custom NSE" for s in csv_df[sym_col].dropna().unique()[:250]}
else:
    cap_map = {t: c for c in caps for t in STOCKS[c]}

if not cap_map:
    st.warning("Select at least one Market Cap segment in the sidebar.")
else:
    end_d = datetime.today()
    start_d = end_d - timedelta(days=(yrs + 3) * 365)

    with st.spinner("Downloading history & evaluating all 9 Monthly Indicators across M-3 to M0..."):
        raw = get_data(list(cap_map.keys()), start_d.strftime("%Y-%m-%d"), end_d.strftime("%Y-%m-%d"))
        nifty_m = raw["^CRSLDX"]["Close"].dropna().resample("ME").last()
        nifty_m_6m = nifty_m.pct_change(6)

        all_trades = []
        monthly_dfs = {}
        metric_cols = []

        for t, cat in cap_map.items():
            if t not in raw.columns.levels[0]:
                continue
            d_df = raw[t].dropna()
            if len(d_df) < 400:
                continue

            m_df = d_df.resample("ME").agg({
                "Open": "first",
                "High": "max",
                "Low": "min",
                "Close": "last",
                "Volume": "sum"
            }).dropna()

            if len(m_df) < bo_mos + 10:
                continue

            m_df, metric_cols = compute_monthly_indicators(m_df, nifty_m_6m, bo_mos, coil_mos)

            cond_bo = (m_df["Close"] > m_df["BO_Lvl"]) & (m_df["Close"].shift(1) <= m_df["BO_Lvl"])
            cond_base = m_df["Base_Range"] <= max_coil_pct
            cond_vol = m_df["Volume"] >= (m_df["Vol_Avg12"] * vol_x)
            cond_trend = (m_df["Close"] > m_df["EMA12"]) & (m_df["EMA12"] > m_df["EMA24"])

            m_df["Sig"] = cond_bo & cond_base & cond_vol & cond_trend
            m_df["S_Marker"] = np.nan
            m_df["F_Marker"] = np.nan
            m_df["Label"] = ""

            last_trig_idx = -99
            for idx in range(bo_mos + 4, len(m_df)):
                if not m_df["Sig"].iloc[idx]:
                    continue
                if idx - last_trig_idx < 6:
                    continue
                last_trig_idx = idx

                entry_px = m_df["Close"].iloc[idx]
                trig_date = m_df.index[idx]

                hl_streak = 0
                for k in range(idx + 1, len(m_df)):
                    if m_df["Low"].iloc[k] >= m_df["Low"].iloc[k - 1]:
                        hl_streak += 1
                    else:
                        break

                months_avail = len(m_df) - 1 - idx
                if hl_streak >= req_months:
                    outcome = "S"
                    m_df.iloc[idx, m_df.columns.get_loc("S_Marker")] = m_df["Low"].iloc[idx] * 0.92
                    m_df.iloc[idx, m_df.columns.get_loc("Label")] = f"S ({hl_streak}M)"
                elif months_avail < req_months and hl_streak == months_avail:
                    outcome = "ONGOING"
                    m_df.iloc[idx, m_df.columns.get_loc("S_Marker")] = m_df["Low"].iloc[idx] * 0.92
                    m_df.iloc[idx, m_df.columns.get_loc("Label")] = f"LIVE ({hl_streak}M)"
                else:
                    outcome = "F"
                    m_df.iloc[idx, m_df.columns.get_loc("F_Marker")] = m_df["Low"].iloc[idx] * 0.92
                    m_df.iloc[idx, m_df.columns.get_loc("Label")] = f"F ({hl_streak}M)"

                end_m_idx = min(idx + max(hl_streak, 1), len(m_df) - 1)
                streak_ret = ((m_df["Close"].iloc[end_m_idx] - entry_px) / entry_px) * 100
                peak_12m = ((m_df.iloc[idx:min(idx + 12, len(m_df))]["High"].max() - entry_px) / entry_px) * 100

                row_record = {
                    "Ticker": t.replace(".NS", ""),
                    "Cap": cat,
                    "Outcome": outcome,
                    "Breakout Month": trig_date.strftime("%Y-%m"),
                    "Months Held Higher-Low": hl_streak,
                    "Entry (₹)": round(entry_px, 1),
                    "Streak Return (%)": round(streak_ret, 1),
                    "12M Peak Gain (%)": round(peak_12m, 1)
                }

                for m_col in metric_cols:
                    for lag, tag in [(0, "M0"), (1, "M-1"), (2, "M-2"), (3, "M-3")]:
                        row_record[f"{m_col} [{tag}]"] = m_df[m_col].iloc[idx - lag]

                all_trades.append(row_record)

            monthly_dfs[t.replace(".NS", "")] = m_df

    trades_df = pd.DataFrame(all_trades)

    if trades_df.empty:
        st.warning("No monthly breakouts matched these settings. Try lowering Volume Surge or increasing Max Base Range (%) in the sidebar.")
    else:
        sf_df = trades_df[trades_df["Outcome"].isin(["S", "F"])]
        s_df = sf_df[sf_df["Outcome"] == "S"]
        f_df = sf_df[sf_df["Outcome"] == "F"]

        ranking_rows = []
        if len(s_df) >= 1 and len(f_df) >= 1:
            for m_col in metric_cols:
                best_sep, best_tag, best_s, best_f = -1, "M0", 0, 0
                for tag in ["M0", "M-1", "M-2", "M-3"]:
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
            top_n = ranking_df.drop_duplicates(subset=["Indicator"]).head(num_auto_rules)
            mask = pd.Series(True, index=trades_df.index)
            applied_rules = []
            for _, r in top_n.iterrows():
                c_name = f"{r['Metric']} [{r['Best Candle']}]"
                thresh = (r["S Median"] + r["F Median"]) / 2.0
                if r["S Median"] > r["F Median"]:
                    mask &= trades_df[c_name] >= thresh
                    applied_rules.append(f"`{c_name} >= {round(thresh, 2)}`")
                else:
                    mask &= trades_df[c_name] <= thresh
                    applied_rules.append(f"`{c_name} <= {round(thresh, 2)}`")
            trades_df = trades_df[mask]
            st.success(f"🎯 **Sharpshooter Mode Active ({num_auto_rules} Rules)** — {' AND '.join(applied_rules)}")

        closed_eval = trades_df[trades_df["Outcome"].isin(["S", "F"])]
        s_wins = int((closed_eval["Outcome"] == "S").sum())
        total_eval = len(closed_eval)
        win_rate = (s_wins / total_eval * 100) if total_eval > 0 else 0.0
        avg_s_peak = closed_eval[closed_eval["Outcome"] == "S"]["12M Peak Gain (%)"].mean() if s_wins > 0 else 0.0

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Evaluated Monthly Signals", total_eval)
        c2.metric(f"Winners (S: {req_months}+ Mos Low Held)", f"{s_wins} / {total_eval}")
        c3.metric("S Win Rate", f"{win_rate:.1f}%")
        c4.metric("Avg 12M Peak Gain (S)", f"{avg_s_peak:.1f}%")

        # --- ALL 9 INDICATORS VERDICT (Complete Coverage) ---
        with st.expander("🧭 COMPLETE 9-INDICATOR VERDICT (Every Single Indicator Ranked & Explained)", expanded=True):
            if ranking_df.empty or len(s_df) < 2 or len(f_df) < 2:
                st.info("Need at least 2 Winners (S) and 2 Failures (F) to evaluate all 9 indicators.")
            else:
                all_9_df = ranking_df.drop_duplicates(subset=["Indicator"]).reset_index(drop=True)
                for rank_idx, r in all_9_df.iterrows():
                    info = explain_single_metric(r)
                    st.markdown(
                        f"**#{rank_idx+1} {info['Indicator']}** — {info['Strength']} *(Separation Score: `{r['Separation Power']}`)*  
"
                        f"• **Winning Setup:** `{info['Best Metric & Month']}` → {info['S vs F']}  
"
                        f"• **Takeaway:** {info['Meaning & Rule']}"
                    )
                    if rank_idx < len(all_9_df) - 1:
                        st.markdown("---")

        tab1, tab2, tab3 = st.tabs([
            "🏆 Full 45-Metric Ranking (All 9 x 5 Matrices)",
            "🔬 M-3 to M0 Monthly Candle Drilldown",
            "📊 TradingView Monthly Chart & Trade Log"
        ])

        with tab1:
            if ranking_df.empty:
                st.info("Need at least 1 S and 1 F trade to rank monthly metrics.")
            else:
                ind_filter = st.multiselect(
                    "Filter by Indicator Family:",
                    options=sorted(ranking_df["Indicator"].unique().tolist()),
                    default=sorted(ranking_df["Indicator"].unique().tolist())
                )
                st.dataframe(
                    ranking_df[ranking_df["Indicator"].isin(ind_filter)].rename(columns={"Best Candle": "Best Month"}),
                    use_container_width=True
                )

        with tab2:
            if not ranking_df.empty and len(s_df) >= 1 and len(f_df) >= 1:
                ind_list = sorted(ranking_df["Indicator"].unique().tolist())
                sel_ind = st.selectbox("Select Monthly Indicator:", ind_list)
                ind_metrics = [m for m in metric_cols if m.startswith(sel_ind + " | ")]
                sel_metric = st.selectbox("Select Specific Monthly Matrix:", ind_metrics)

                months_axis = ["M-3 (3 Mos Prior)", "M-2 (2 Mos Prior)", "M-1 (1 Mo Prior)", "M0 (Breakout Mo)"]
                tags = ["M-3", "M-2", "M-1", "M0"]
                s_traj = [s_df[f"{sel_metric} [{tg}]"].median() for tg in tags]
                f_traj = [f_df[f"{sel_metric} [{tg}]"].median() for tg in tags]

                fig_traj = go.Figure()
                fig_traj.add_trace(go.Scatter(x=months_axis, y=s_traj, mode="lines+markers+text", text=[round(v, 2) for v in s_traj], textposition="top center", line=dict(color="#00e676", width=3), name="S (Winners: 6M+ Trend)"))
                fig_traj.add_trace(go.Scatter(x=months_axis, y=f_traj, mode="lines+markers+text", text=[round(v, 2) for v in f_traj], textposition="bottom center", line=dict(color="#ff5252", width=3, dash="dash"), name="F (Failures: Reversed Early)"))
                fig_traj.update_layout(title=f"{sel_metric} — Monthly Evolution (M-3 to M0)", template="plotly_dark", height=400)
                st.plotly_chart(fig_traj, use_container_width=True)

                # Show all 5 matrices for the selected indicator side-by-side
                st.subheader(f"All 5 Matrices for {sel_ind} (Ranked by Separation Power)")
                st.dataframe(
                    ranking_df[ranking_df["Indicator"] == sel_ind].rename(columns={"Best Candle": "Best Month"}),
                    use_container_width=True
                )

        with tab3:
            pick = st.selectbox("Select Stock Monthly Chart:", sorted(trades_df["Ticker"].unique().tolist()))
            st.dataframe(trades_df[trades_df["Ticker"] == pick][["Ticker", "Cap", "Outcome", "Breakout Month", "Months Held Higher-Low", "Entry (₹)", "Streak Return (%)", "12M Peak Gain (%)"]], use_container_width=True)

            p_df = monthly_dfs[pick].tail(72)
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.80, 0.20], vertical_spacing=0.02)
            fig.add_trace(go.Candlestick(x=p_df.index, open=p_df["Open"], high=p_df["High"], low=p_df["Low"], close=p_df["Close"], name="Monthly"), row=1, col=1)
            fig.add_trace(go.Scatter(x=p_df.index, y=p_df["EMA6"], line=dict(color="#2962ff", width=2), name="6-Month EMA"), row=1, col=1)
            fig.add_trace(go.Scatter(x=p_df.index, y=p_df["BO_Lvl"], line=dict(color="#ab47bc", dash="dash"), name=f"{bo_mos}M High"), row=1, col=1)
            s_pts = p_df[p_df["S_Marker"].notna()]
            f_pts = p_df[p_df["F_Marker"].notna()]
            fig.add_trace(go.Scatter(x=s_pts.index, y=s_pts["S_Marker"], mode="markers+text", marker=dict(symbol="triangle-up", size=16, color="#00e676"), text=s_pts["Label"], textposition="bottom center", name="S (Win)"), row=1, col=1)
            fig.add_trace(go.Scatter(x=f_pts.index, y=f_pts["F_Marker"], mode="markers+text", marker=dict(symbol="triangle-up", size=16, color="#ff9100"), text=f_pts["Label"], textposition="bottom center", name="F (Fail)"), row=1, col=1)
            fig.add_trace(go.Bar(x=p_df.index, y=p_df["Volume"], marker_color="#26a69a", opacity=0.6, name="Monthly Vol"), row=2, col=1)
            fig.update_layout(template="plotly_dark", xaxis_rangeslider_visible=False, height=620, margin=dict(l=10, r=10, t=30, b=10))
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("All Monthly Breakout Triggers")
            st.dataframe(trades_df[["Ticker", "Cap", "Outcome", "Breakout Month", "Months Held Higher-Low", "Entry (₹)", "Streak Return (%)", "12M Peak Gain (%)"]].sort_values("12M Peak Gain (%)", ascending=False), use_container_width=True)
