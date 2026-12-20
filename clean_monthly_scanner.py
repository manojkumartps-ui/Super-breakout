import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta

st.set_page_config(page_title="Monthly Sharpshooter Scanner", layout="wide")
st.title("🎯 Monthly Sharpshooter Scanner")
st.caption("Clean, noise-free NSE monthly breakout scanner built on your discovered M-3 → M0 institutional blueprint.")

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

# --- Clean Sidebar Controls ---
st.sidebar.header("⚙️ Scanner Settings")
caps = st.sidebar.multiselect("Market Caps", list(STOCKS.keys()), default=list(STOCKS.keys()))
yrs = st.sidebar.slider("Backtest History (Years)", 4, 15, 8, step=1)
bo_mos = st.sidebar.selectbox("Breakout High Lookback", [12, 24, 36], index=1, format_func=lambda x: f"{x}-Month High")
max_base_pct = st.sidebar.slider("Max 6M Base Range (%)", 15.0, 60.0, 35.0, step=0.5) / 100.0
vol_x = st.sidebar.slider("Breakout Month Vol Surge (x 12M Avg)", 1.0, 4.0, 1.8, step=0.05)

st.sidebar.markdown("---")
st.sidebar.header("🎯 Sharpshooter Filters (M-3 → M0)")
apply_sharpshooter = st.sidebar.checkbox("Enable Discovered Sharpshooter Filters", value=True)
r1_ema_max = st.sidebar.slider("1. M-3 Max Dist Above 6M EMA (%)", -10.0, 15.0, 1.5, step=0.1)
r2_atr_max = st.sidebar.slider("2. M-2 Max 3M ATR Expansion (%)", -35.0, 15.0, -5.0, step=0.5)
r3_vol_min = st.sidebar.slider("3. M-1 Min 6M Up/Down Vol Ratio", 1.0, 8.0, 3.0, step=0.1)
r4_bb_max = st.sidebar.slider("4. M0 Max Monthly %B Position (%)", 75.0, 130.0, 102.0, step=0.5)

st.sidebar.markdown("---")
uploaded_csv = st.sidebar.file_uploader("Optional: Upload NSE EQUITY_L.csv", type=["csv"])

@st.cache_data(ttl=3600)
def get_data(tickers, start, end):
    return yf.download(tickers, start=start, end=end, group_by="ticker", progress=False)

def analyze_stock(m_df, bo_mos):
    c, h, l, v = m_df["Close"], m_df["High"], m_df["Low"], m_df["Volume"]

    # Core Trend & Breakout Levels
    m_df["EMA6"] = c.ewm(span=6, adjust=False).mean()
    m_df["EMA12"] = c.ewm(span=12, adjust=False).mean()
    m_df["EMA24"] = c.ewm(span=24, adjust=False).mean()
    m_df["BO_Lvl"] = h.shift(1).rolling(bo_mos).max()
    m_df["Base_Range"] = (h.shift(1).rolling(6).max() - l.shift(1).rolling(6).min()) / (l.shift(1).rolling(6).min() + 1e-9)
    m_df["Vol_Avg12"] = v.shift(1).rolling(12).mean()

    # 1. M-3 Reset: Distance above 6-Month EMA (%)
    m_df["Dist_EMA6"] = ((c - m_df["EMA6"]) / (m_df["EMA6"] + 1e-9)) * 100

    # 2. M-2 Volatility Squeeze: 3-Month ATR Expansion (%)
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()
    m_df["ATR_Exp3M"] = atr14.pct_change(3) * 100

    # 3. M-1 Stealth Accumulation: 6-Month Up/Down Volume Ratio
    up_v = np.where(c > c.shift(1), v, 0.0)
    dn_v = np.where(c < c.shift(1), v, 0.0)
    m_df["UD_Vol6M"] = pd.Series(up_v, index=m_df.index).rolling(6).sum() / (pd.Series(dn_v, index=m_df.index).rolling(6).sum() + 1.0)

    # 4. M0 Controlled Launch: Monthly Bollinger %B (20M, 2 SD)
    bb_mid = c.rolling(20).mean()
    bb_std = c.rolling(20).std()
    bb_up = bb_mid + 2 * bb_std
    bb_lo = bb_mid - 2 * bb_std
    m_df["BB_PctB"] = ((c - bb_lo) / (bb_up - bb_lo + 1e-9)) * 100

    return m_df

# --- Universe ---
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

    with st.spinner("Scanning monthly breakouts..."):
        raw = get_data(list(cap_map.keys()), start_d.strftime("%Y-%m-%d"), end_d.strftime("%Y-%m-%d"))

        live_hits = []
        history_hits = []
        monthly_charts = {}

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

            m_df = analyze_stock(m_df, bo_mos)

            # Base Monthly Breakout Rules
            base_bo = (m_df["Close"] > m_df["BO_Lvl"]) & (m_df["Close"].shift(1) <= m_df["BO_Lvl"])
            base_coil = m_df["Base_Range"] <= max_base_pct
            base_vol = m_df["Volume"] >= (m_df["Vol_Avg12"] * vol_x)
            base_trend = (m_df["Close"] > m_df["EMA12"]) & (m_df["EMA12"] > m_df["EMA24"])

            # Discovered M-3 -> M0 Sharpshooter Rules
            sharp_r1 = m_df["Dist_EMA6"].shift(3) <= r1_ema_max
            sharp_r2 = m_df["ATR_Exp3M"].shift(2) <= r2_atr_max
            sharp_r3 = m_df["UD_Vol6M"].shift(1) >= r3_vol_min
            sharp_r4 = m_df["BB_PctB"] <= r4_bb_max

            if apply_sharpshooter:
                m_df["Signal"] = base_bo & base_coil & base_vol & base_trend & sharp_r1 & sharp_r2 & sharp_r3 & sharp_r4
            else:
                m_df["Signal"] = base_bo & base_coil & base_vol & base_trend

            # --- 1. Check Live / Pre-Breakout Candidates Right Now ---
            curr = m_df.iloc[-1]
            dist_bo = ((curr["BO_Lvl"] - curr["Close"]) / (curr["BO_Lvl"] + 1e-9)) * 100
            trend_now = (curr["Close"] > curr["EMA12"]) and (curr["EMA12"] > curr["EMA24"])

            if trend_now and (-5.0 <= dist_bo <= 12.0) and (curr["Base_Range"] <= max_base_pct):
                r1_ok = m_df["Dist_EMA6"].iloc[-4] <= r1_ema_max
                r2_ok = m_df["ATR_Exp3M"].iloc[-3] <= r2_atr_max
                r3_ok = m_df["UD_Vol6M"].iloc[-2] >= r3_vol_min
                r4_ok = curr["BB_PctB"] <= r4_bb_max
                score = sum([r1_ok, r2_ok, r3_ok, r4_ok])

                if not apply_sharpshooter or score >= 3:
                    live_hits.append({
                        "Ticker": t.replace(".NS", ""),
                        "Cap": cat,
                        "Status": "🚀 BREAKOUT NOW" if dist_bo <= 0 else f"⚡ {round(dist_bo, 1)}% Below High",
                        "Sharpshooter Score": f"{score} / 4",
                        "Price (₹)": round(curr["Close"], 1),
                        f"{bo_mos}M High (₹)": round(curr["BO_Lvl"], 1),
                        "M-3 EMA Dist (%)": round(m_df["Dist_EMA6"].iloc[-4], 1),
                        "M-2 ATR Squeeze (%)": round(m_df["ATR_Exp3M"].iloc[-3], 1),
                        "M-1 U/D Vol (x)": round(m_df["UD_Vol6M"].iloc[-2], 2),
                        "M0 %B (%)": round(curr["BB_PctB"], 1)
                    })

            # --- 2. Historical Backtest & Chart Markers ---
            m_df["S_Marker"] = np.nan
            m_df["F_Marker"] = np.nan
            m_df["Tag"] = ""

            last_idx = -99
            for idx in range(bo_mos + 4, len(m_df)):
                if not m_df["Signal"].iloc[idx] or (idx - last_idx < 6):
                    continue
                last_idx = idx

                entry_px = m_df["Close"].iloc[idx]
                hl_months = 0
                for k in range(idx + 1, len(m_df)):
                    if m_df["Low"].iloc[k] >= m_df["Low"].iloc[k - 1]:
                        hl_months += 1
                    else:
                        break

                avail = len(m_df) - 1 - idx
                if hl_months >= 6:
                    status = "S (6M+)"
                    m_df.iloc[idx, m_df.columns.get_loc("S_Marker")] = m_df["Low"].iloc[idx] * 0.92
                    m_df.iloc[idx, m_df.columns.get_loc("Tag")] = f"S ({hl_months}M)"
                elif avail < 6 and hl_months == avail:
                    status = "ONGOING"
                    m_df.iloc[idx, m_df.columns.get_loc("S_Marker")] = m_df["Low"].iloc[idx] * 0.92
                    m_df.iloc[idx, m_df.columns.get_loc("Tag")] = f"LIVE ({hl_months}M)"
                else:
                    status = "F (<6M)"
                    m_df.iloc[idx, m_df.columns.get_loc("F_Marker")] = m_df["Low"].iloc[idx] * 0.92
                    m_df.iloc[idx, m_df.columns.get_loc("Tag")] = f"F ({hl_months}M)"

                end_i = min(idx + max(hl_months, 1), len(m_df) - 1)
                streak_ret = ((m_df["Close"].iloc[end_i] - entry_px) / entry_px) * 100
                peak_12m = ((m_df.iloc[idx:min(idx + 12, len(m_df))]["High"].max() - entry_px) / entry_px) * 100

                history_hits.append({
                    "Ticker": t.replace(".NS", ""),
                    "Cap": cat,
                    "Result": status,
                    "Breakout Month": m_df.index[idx].strftime("%Y-%m"),
                    "Months Held Prior Low": hl_months,
                    "Entry (₹)": round(entry_px, 1),
                    "Streak Return (%)": round(streak_ret, 1),
                    "12M Peak Gain (%)": round(peak_12m, 1)
                })

            monthly_charts[t.replace(".NS", "")] = m_df

    live_df = pd.DataFrame(live_hits)
    hist_df = pd.DataFrame(history_hits)

    # --- Top Summary Scoreboard ---
    eval_df = hist_df[hist_df["Result"].isin(["S (6M+)", "F (<6M)"])] if not hist_df.empty else pd.DataFrame()
    wins = int((eval_df["Result"] == "S (6M+)").sum()) if not eval_df.empty else 0
    total = len(eval_df)
    win_rate = (wins / total * 100) if total > 0 else 0.0
    avg_peak = eval_df[eval_df["Result"] == "S (6M+)"]["12M Peak Gain (%)"].mean() if wins > 0 else 0.0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Live Candidates Now", len(live_df))
    c2.metric("Historical Winners (6M+)", f"{wins} / {total}")
    c3.metric("Win Rate", f"{win_rate:.1f}%")
    c4.metric("Avg 12M Peak Gain (S)", f"{avg_peak:.1f}%")

    # --- Two Clean Tabs: Live Scanner & Historical Proof ---
    tab_live, tab_hist = st.tabs(["📡 Live Scanner (Actionable Now)", "📊 Historical Backtest & Monthly Chart"])

    with tab_live:
        if live_df.empty:
            st.info("No stocks currently meet the active scanner filters. Toggle off 'Enable Discovered Sharpshooter Filters' or slightly widen a slider in the sidebar.")
        else:
            st.dataframe(live_df.sort_values(by=["Sharpshooter Score", "M-1 U/D Vol (x)"], ascending=False), use_container_width=True)

    with tab_hist:
        if hist_df.empty:
            st.info("No historical breakouts matched these exact filters. Try relaxing one of the 4 Sharpshooter sliders in the sidebar.")
        else:
            pick = st.selectbox("Inspect Stock Monthly Chart:", sorted(hist_df["Ticker"].unique().tolist()))
            st.dataframe(hist_df[hist_df["Ticker"] == pick], use_container_width=True)

            p_df = monthly_charts[pick].tail(72)
            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.80, 0.20], vertical_spacing=0.02)
            fig.add_trace(go.Candlestick(x=p_df.index, open=p_df["Open"], high=p_df["High"], low=p_df["Low"], close=p_df["Close"], name="Monthly"), row=1, col=1)
            fig.add_trace(go.Scatter(x=p_df.index, y=p_df["EMA6"], line=dict(color="#2962ff", width=2), name="6M EMA"), row=1, col=1)
            fig.add_trace(go.Scatter(x=p_df.index, y=p_df["BO_Lvl"], line=dict(color="#ab47bc", dash="dash"), name=f"{bo_mos}M High"), row=1, col=1)
            s_pts = p_df[p_df["S_Marker"].notna()]
            f_pts = p_df[p_df["F_Marker"].notna()]
            fig.add_trace(go.Scatter(x=s_pts.index, y=s_pts["S_Marker"], mode="markers+text", marker=dict(symbol="triangle-up", size=16, color="#00e676"), text=s_pts["Tag"], textposition="bottom center", name="S (6M+)"), row=1, col=1)
            fig.add_trace(go.Scatter(x=f_pts.index, y=f_pts["F_Marker"], mode="markers+text", marker=dict(symbol="triangle-up", size=16, color="#ff9100"), text=f_pts["Tag"], textposition="bottom center", name="F (<6M)"), row=1, col=1)
            fig.add_trace(go.Bar(x=p_df.index, y=p_df["Volume"], marker_color="#26a69a", opacity=0.6, name="Monthly Vol"), row=2, col=1)
            fig.update_layout(template="plotly_dark", xaxis_rangeslider_visible=False, height=600, margin=dict(l=10, r=10, t=30, b=10))
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("All Historical Triggers")
            st.dataframe(hist_df.sort_values("12M Peak Gain (%)", ascending=False), use_container_width=True)
