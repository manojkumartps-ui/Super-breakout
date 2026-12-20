import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta

st.set_page_config(page_title="6-Green-Candle Breakout Backtester", layout="wide")
st.title("Multi-Year Breakout Scanner (6+ Green Monthly Candles)")

STOCKS = {
    "Large Cap": ["RELIANCE.NS", "TRENT.NS", "BEL.NS", "HAL.NS", "M&M.NS", "SUNPHARMA.NS", "BHARTIARTL.NS", "ZOMATO.NS", "DIXON.NS", "BAJAJ-AUTO.NS", "NTPC.NS", "SBIN.NS"],
    "Mid Cap": ["POLYCAB.NS", "SUZLON.NS", "RVNL.NS", "MAZDOCK.NS", "BSE.NS", "CDSL.NS", "KAYNES.NS", "APARINDS.NS", "CGPOWER.NS", "PERSISTENT.NS", "COFORGE.NS", "KPITTECH.NS"],
    "Small Cap": ["DATAPATTNS.NS", "INOXWIND.NS", "ELECON.NS", "GRAVITA.NS", "NEULANDLAB.NS", "TITAGARH.NS", "TARIL.NS", "PGEL.NS", "SHAKTIPUMP.NS", "HBLENGINE.NS", "ACTIONCONST.NS"]
}

st.sidebar.header("Live Strategy Controls")
caps = st.sidebar.multiselect("Market Caps", list(STOCKS.keys()), default=list(STOCKS.keys()))
yrs = st.sidebar.slider("Backtest History (Years)", 3, 10, 6)
bo_mos = st.sidebar.selectbox("Breakout High Lookback (Months)", [12, 24, 36], index=1)
coil_pct = st.sidebar.slider("Max 20D Coil Range (%)", 5, 30, 16) / 100.0
vol_x = st.sidebar.slider("Volume Spike (x 50DMA)", 1.5, 6.0, 3.0, 0.5)
req_green = st.sidebar.slider("Required Consecutive Green Monthly Candles", 3, 12, 6)

@st.cache_data(ttl=3600)
def get_data(tickers, start, end):
    return yf.download(tickers + ["^CRSLDX"], start=start, end=end, group_by="ticker", progress=False)

cap_map = {t: c for c in caps for t in STOCKS[c]}

if cap_map:
    bo_days = bo_mos * 21
    end_d = datetime.today()
    start_d = end_d - timedelta(days=yrs * 365 + bo_mos * 32 + 120)
    raw = get_data(list(cap_map.keys()), start_d.strftime("%Y-%m-%d"), end_d.strftime("%Y-%m-%d"))
    nifty_6m = raw["^CRSLDX"]["Close"].dropna().pct_change(126)

    trades = []
    monthly_charts = {}

    for t, cat in cap_map.items():
        if t not in raw.columns.levels[0]:
            continue
        df = raw[t].dropna().copy()
        if len(df) < bo_days + 50:
            continue

        df["SMA50"] = df["Close"].rolling(50).mean()
        df["SMA200"] = df["Close"].rolling(200).mean()
        df["BO_Lvl"] = df["High"].shift(1).rolling(bo_days).max()
        df["Coil"] = (df["High"].shift(1).rolling(20).max() - df["Low"].shift(1).rolling(20).min()) / df["Low"].shift(1).rolling(20).min()
        df["Vol50"] = df["Volume"].shift(1).rolling(50).mean()
        df["RS"] = df["Close"].pct_change(126) - nifty_6m.reindex(df.index).ffill()

        df["Sig"] = (
            (df["Close"] > df["BO_Lvl"]) &
            (df["Close"].shift(1) <= df["BO_Lvl"]) &
            (df["Coil"] <= coil_pct) &
            (df["Volume"] >= df["Vol50"] * vol_x) &
            (df["Close"] > df["SMA50"]) &
            (df["SMA50"] > df["SMA200"]) &
            (df["RS"] > 0.05)
        )

        m_df = df.resample("ME").agg({
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum"
        }).dropna()
        m_df["Is_Green"] = m_df["Close"] > m_df["Open"]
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

            entry_px = df.loc[s_dt, "Close"]
            m_pos = m_df.index.get_indexer([s_dt], method="bfill")[0]
            if m_pos == -1:
                continue

            green_streak = 0
            for k in range(m_pos + 1, len(m_df)):
                if m_df["Is_Green"].iloc[k]:
                    green_streak += 1
                else:
                    break

            months_available = len(m_df) - 1 - m_pos
            succeeded = green_streak >= req_green

            end_m_idx = min(m_pos + max(green_streak, 1), len(m_df) - 1)
            streak_exit_px = m_df["Close"].iloc[end_m_idx]
            streak_ret = ((streak_exit_px - entry_px) / entry_px) * 100

            fwd_window = m_df.iloc[m_pos:min(m_pos + 12, len(m_df))]
            peak_ret = ((fwd_window["High"].max() - entry_px) / entry_px) * 100

            m_low = m_df["Low"].iloc[m_pos]
            if succeeded:
                m_df.iloc[m_pos, m_df.columns.get_loc("Win_Marker")] = m_low * 0.92
                m_df.iloc[m_pos, m_df.columns.get_loc("Win_Text")] = f"WIN ({green_streak}G)"
                status_label = f"SUCCESS ({green_streak} Green)"
            elif months_available < req_green and green_streak == months_available:
                m_df.iloc[m_pos, m_df.columns.get_loc("Win_Marker")] = m_low * 0.92
                m_df.iloc[m_pos, m_df.columns.get_loc("Win_Text")] = f"ACTIVE ({green_streak}G)"
                status_label = f"ONGOING ({green_streak}/{req_green} Green)"
            else:
                m_df.iloc[m_pos, m_df.columns.get_loc("Fail_Marker")] = m_low * 0.92
                m_df.iloc[m_pos, m_df.columns.get_loc("Fail_Text")] = f"FAIL ({green_streak}G)"
                status_label = f"FAILED ({green_streak} Green)"

            trades.append({
                "Ticker": t.replace(".NS", ""),
                "Cap": cat,
                "Result": status_label,
                "Trigger Date": s_dt.strftime("%Y-%m-%d"),
                "Consecutive Green Mos": green_streak,
                "Succeeded": succeeded,
                "Entry (INR)": round(entry_px, 1),
                "Streak End (INR)": round(streak_exit_px, 1),
                "Streak Return (%)": round(streak_ret, 1),
                "12M Peak Gain (%)": round(peak_ret, 1)
            })

        monthly_charts[t.replace(".NS", "")] = m_df

    t_df = pd.DataFrame(trades)

    if t_df.empty:
        st.warning("No breakouts found with current settings. Try loosening Max 20D Coil Range (%) or Volume Spike in the sidebar.")
    else:
        total_sigs = len(t_df)
        total_wins = int(t_df["Succeeded"].sum())
        win_rate = (total_wins / total_sigs) * 100
        avg_win_ret = t_df[t_df["Succeeded"]]["Streak Return (%)"].mean() if total_wins > 0 else 0.0

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Signals", total_sigs)
        c2.metric(f"Succeeded ({req_green}+ Green Mos)", f"{total_wins} / {total_sigs}")
        c3.metric("Success Rate", f"{win_rate:.1f}%")
        c4.metric("Avg Return on Winners", f"{avg_win_ret:.1f}%")

        col1, col2 = st.columns(2)
        with col1:
            filter_choice = st.radio("Filter Stocks in Dropdown:", ["All Triggered Stocks", "Only Successful (6+ Green)", "Only Failed (<6 Green)"], horizontal=True)
        
        if filter_choice == "Only Successful (6+ Green)":
            filtered_df = t_df[t_df["Succeeded"]]
        elif filter_choice == "Only Failed (<6 Green)":
            filtered_df = t_df[~t_df["Succeeded"]]
        else:
            filtered_df = t_df

        stock_list = sorted(filtered_df["Ticker"].unique().tolist()) if not filtered_df.empty else sorted(t_df["Ticker"].unique().tolist())
        with col2:
            pick = st.selectbox("Select Stock to Count Monthly Candles:", stock_list)

        if pick and pick in monthly_charts:
            st.dataframe(t_df[t_df["Ticker"] == pick], use_container_width=True)
            p_df = monthly_charts[pick].tail(60)

            fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.80, 0.20], vertical_spacing=0.02)
            fig.add_trace(go.Candlestick(
                x=p_df.index, open=p_df["Open"], high=p_df["High"], low=p_df["Low"], close=p_df["Close"],
                increasing_line_color="#00e676", decreasing_line_color="#ff1744",
                increasing_fillcolor="#00e676", decreasing_fillcolor="#ff1744",
                name="Monthly Candle"
            ), row=1, col=1)

            wins = p_df[p_df["Win_Marker"].notna()]
            if not wins.empty:
                fig.add_trace(go.Scatter(
                    x=wins.index, y=wins["Win_Marker"], mode="markers+text",
                    marker=dict(symbol="triangle-up", size=18, color="#00e676", line=dict(width=1.5, color="white")),
                    text=wins["Win_Text"], textposition="bottom center",
                    textfont=dict(color="#00e676", size=12),
                    name=f"WIN ({req_green}+ Green Candles)"
                ), row=1, col=1)

            fails = p_df[p_df["Fail_Marker"].notna()]
            if not fails.empty:
                fig.add_trace(go.Scatter(
                    x=fails.index, y=fails["Fail_Marker"], mode="markers+text",
                    marker=dict(symbol="triangle-up", size=18, color="#ff9100", line=dict(width=1.5, color="white")),
                    text=fails["Fail_Text"], textposition="bottom center",
                    textfont=dict(color="#ff9100", size=12),
                    name=f"FAIL (<{req_green} Green Candles)"
                ), row=1, col=1)

            vol_colors = ["#00e676" if c >= o else "#ff1744" for c, o in zip(p_df["Close"], p_df["Open"])]
            fig.add_trace(go.Bar(x=p_df.index, y=p_df["Volume"], marker_color=vol_colors, opacity=0.6, name="Monthly Vol"), row=2, col=1)

            fig.update_layout(
                title=f"{pick} - Monthly Candles (Count Green Candles After Trigger Marker)",
                template="plotly_dark", paper_bgcolor="#131722", plot_bgcolor="#131722",
                xaxis_rangeslider_visible=False, height=620, margin=dict(l=10, r=10, t=45, b=10)
            )
            st.plotly_chart(fig, use_container_width=True)

        st.subheader("All Historical Triggers Breakdown")
        st.dataframe(t_df.sort_values(by=["Consecutive Green Mos", "12M Peak Gain (%)"], ascending=False), use_container_width=True)
