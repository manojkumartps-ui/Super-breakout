import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta

st.set_page_config(page_title="TradingView Style Breakout Backtester", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
    .stApp { background-color: #0e1117; color: #fafafa; }
</style>
""", unsafe_allow_html=True)

st.title("Institutional Multi-Year Breakout Scanner & Backtester")

UNIVERSE = {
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

st.sidebar.header("Live Strategy Controls")
selected_caps = st.sidebar.multiselect(
    "Market Cap Segments",
    ["Large Cap", "Mid Cap", "Small Cap"],
    default=["Large Cap", "Mid Cap", "Small Cap"]
)

years_back = st.sidebar.slider("Backtest History (Years)", 2, 10, 5)

st.sidebar.subheader("1. Breakout & Base Rules")
breakout_months = st.sidebar.selectbox(
    "Breakout High Lookback",
    [12, 24, 36],
    index=1,
    format_func=lambda x: f"{x} Months ({x * 21} Trading Days)"
)
vcp_days = st.sidebar.slider("Tight Coil Window (Days)", 10, 40, 20)
vcp_tightness = st.sidebar.slider("Max Coil Range (%)", 5, 30, 15) / 100.0

st.sidebar.subheader("2. Volume & Trend Rules")
vol_mult = st.sidebar.slider("Breakout Volume Surge (x 50-DMA)", 1.5, 6.0, 3.0, 0.5)
use_stage2 = st.sidebar.checkbox("Require Stage 2 Trend (50 > 150 > 200 SMA)", value=True)
min_rs_pct = st.sidebar.slider("Min 6M Outperformance vs Nifty 500 (%)", -10, 30, 5) / 100.0

st.sidebar.subheader("3. Exit & Trailing Rules (For 6M+ Runs)")
initial_sl_pct = st.sidebar.slider("Initial Hard Stop-Loss (%)", 5, 15, 8) / 100.0
trail_trigger_pct = st.sidebar.slider("Activate Trailing Stop After Gain (%)", 10, 50, 25) / 100.0
trail_ema_weeks = st.sidebar.selectbox(
    "Trailing Stop Line",
    [10, 20, 30],
    index=1,
    format_func=lambda x: f"{x}-Week EMA"
)

st.sidebar.markdown("---")
uploaded_csv = st.sidebar.file_uploader("Upload NSE EQUITY_L.csv (Optional)", type=["csv"])

@st.cache_data(ttl=3600)
def fetch_data(tickers, start_date, end_date):
    all_tickers = list(set(tickers + ["^CRSLDX"]))
    return yf.download(all_tickers, start=start_date, end=end_date, group_by="ticker", progress=False)

def run_backtest_and_scan(raw_data, cap_map, breakout_days, vcp_days, vcp_tightness, vol_mult, use_stage2, min_rs_pct, initial_sl_pct, trail_trigger_pct, trail_ema_weeks):
    trades = []
    live_signals = []
    stock_dfs = {}

    if "^CRSLDX" not in raw_data.columns.levels[0]:
        return pd.DataFrame(), pd.DataFrame(), {}

    nifty_ret_6m = raw_data["^CRSLDX"]["Close"].dropna().pct_change(126)

    for ticker, cap_cat in cap_map.items():
        if ticker not in raw_data.columns.levels[0]:
            continue
        df = raw_data[ticker].dropna().copy()
        min_bars = breakout_days + 50
        if len(df) < min_bars:
            continue

        df["SMA50"] = df["Close"].rolling(50).mean()
        df["SMA150"] = df["Close"].rolling(150).mean()
        df["SMA200"] = df["Close"].rolling(200).mean()
        df["SMA200_1M_AGO"] = df["SMA200"].shift(21)

        df["Breakout_Level"] = df["High"].shift(1).rolling(breakout_days).max()
        df["Coil_Range"] = (df["High"].shift(1).rolling(vcp_days).max() - df["Low"].shift(1).rolling(vcp_days).min()) / df["Low"].shift(1).rolling(vcp_days).min()
        df["Vol_SMA50"] = df["Volume"].shift(1).rolling(50).mean()

        up_vol = np.where(df["Close"] > df["Close"].shift(1), df["Volume"], 0)
        down_vol = np.where(df["Close"] < df["Close"].shift(1), df["Volume"], 0)
        df["Up_Down_Ratio"] = pd.Series(up_vol, index=df.index).shift(1).rolling(20).sum() / (pd.Series(down_vol, index=df.index).shift(1).rolling(20).sum() + 1)

        df["RS_6M"] = df["Close"].pct_change(126) - nifty_ret_6m.reindex(df.index).ffill()

        weekly_ema = df["Close"].resample("W-FRI").last().ewm(span=trail_ema_weeks, adjust=False).mean()
        df["Trail_EMA"] = weekly_ema.reindex(df.index).ffill()

        cond_breakout = (df["Close"] > df["Breakout_Level"]) & (df["Close"].shift(1) <= df["Breakout_Level"])
        cond_vcp = df["Coil_Range"] <= vcp_tightness
        cond_vol = (df["Volume"] >= df["Vol_SMA50"] * vol_mult) & (df["Up_Down_Ratio"] >= 1.2)
        cond_rs = df["RS_6M"] >= min_rs_pct
        cond_liq = (df["Close"] * df["Volume"]) >= 15_000_000

        if use_stage2:
            cond_trend = (df["Close"] > df["SMA50"]) & (df["SMA50"] > df["SMA150"]) & (df["SMA150"] > df["SMA200"]) & (df["SMA200"] > df["SMA200_1M_AGO"])
        else:
            cond_trend = df["Close"] > df["SMA200"]

        df["Signal"] = cond_breakout & cond_vcp & cond_vol & cond_rs & cond_liq & cond_trend
        df["Buy_Marker"] = np.nan
        df["Sell_Marker"] = np.nan

        recent_sigs = df.tail(5)
        if recent_sigs["Signal"].any():
            last_sig_row = recent_sigs[recent_sigs["Signal"]].iloc[-1]
            live_signals.append({
                "Ticker": ticker.replace(".NS", ""),
                "Category": cap_cat,
                "Trigger Date": last_sig_row.name.strftime("%Y-%m-%d"),
                "Trigger Close (INR)": round(last_sig_row["Close"], 2),
                "Current Price (INR)": round(df["Close"].iloc[-1], 2),
                "Volume Surge (x)": round(last_sig_row["Volume"] / last_sig_row["Vol_SMA50"], 1),
                "6M RS vs Nifty (%)": round(last_sig_row["RS_6M"] * 100, 1)
            })

        in_trade = False
        entry_date = None
        entry_price = 0.0
        stop_loss = 0.0
        max_price = 0.0

        for i in range(breakout_days + 1, len(df)):
            row = df.iloc[i]
            curr_date = df.index[i]

            if not in_trade and row["Signal"]:
                in_trade = True
                entry_date = curr_date
                entry_price = row["Close"]
                stop_loss = max(row["Low"] * 0.99, entry_price * (1 - initial_sl_pct))
                max_price = entry_price
                df.iloc[i, df.columns.get_loc("Buy_Marker")] = row["Low"] * 0.96

            elif in_trade:
                max_price = max(max_price, row["High"])
                gain_pct = (max_price - entry_price) / entry_price
                active_stop = max(stop_loss, row["Trail_EMA"]) if (gain_pct >= trail_trigger_pct and pd.notna(row["Trail_EMA"])) else stop_loss

                is_last_bar = (i == len(df) - 1)
                if row["Close"] < active_stop or is_last_bar:
                    exit_price = row["Close"]
                    holding_days = (curr_date - entry_date).days
                    status = "OPEN (Active Trend)" if (is_last_bar and row["Close"] >= active_stop) else "CLOSED"
                    if status == "CLOSED":
                        df.iloc[i, df.columns.get_loc("Sell_Marker")] = row["High"] * 1.04

                    trades.append({
                        "Ticker": ticker.replace(".NS", ""),
                        "Category": cap_cat,
                        "Status": status,
                        "Entry Date": entry_date.strftime("%Y-%m-%d"),
                        "Exit Date": curr_date.strftime("%Y-%m-%d"),
                        "Holding Days": holding_days,
                        "Entry (INR)": round(entry_price, 2),
                        "Exit/Curr (INR)": round(exit_price, 2),
                        "Return (%)": round(((exit_price - entry_price) / entry_price) * 100, 2),
                        "Peak Gain (%)": round(((max_price - entry_price) / entry_price) * 100, 2),
                        "6M+ Runner": holding_days >= 180
                    })
                    in_trade = False

        stock_dfs[ticker.replace(".NS", "")] = df

    return pd.DataFrame(trades), pd.DataFrame(live_signals), stock_dfs

def plot_tradingview_chart(df, ticker_name, trail_weeks):
    buy_indices = df.index[df["Buy_Marker"].notna()]
    if len(buy_indices) > 0:
        first_buy_loc = max(0, df.index.get_loc(buy_indices[0]) - 120)
        plot_df = df.iloc[first_buy_loc:]
    else:
        plot_df = df.tail(400)

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        vertical_spacing=0.03, row_heights=[0.78, 0.22]
    )

    fig.add_trace(go.Candlestick(
        x=plot_df.index,
        open=plot_df["Open"], high=plot_df["High"],
        low=plot_df["Low"], close=plot_df["Close"],
        increasing_line_color="#26a69a", decreasing_line_color="#ef5350",
        increasing_fillcolor="#26a69a", decreasing_fillcolor="#ef5350",
        name="Price"
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=plot_df.index, y=plot_df["Trail_EMA"],
        line=dict(color="#2962ff", width=2),
        name=f"{trail_weeks}W Trailing EMA"
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=plot_df.index, y=plot_df["SMA50"],
        line=dict(color="#ff9800", width=1.2, dash="dot"),
        name="50 DMA"
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=plot_df.index, y=plot_df["Breakout_Level"],
        line=dict(color="#9c27b0", width=1, dash="dash"),
        name="Multi-Year Resistance"
    ), row=1, col=1)

    buys = plot_df[plot_df["Buy_Marker"].notna()]
    if not buys.empty:
        fig.add_trace(go.Scatter(
            x=buys.index, y=buys["Buy_Marker"],
            mode="markers+text",
            marker=dict(symbol="triangle-up", size=16, color="#00e676", line=dict(width=1, color="#ffffff")),
            text=["BUY"] * len(buys), textposition="bottom center",
            textfont=dict(color="#00e676", size=11),
            name="Scanner Trigger (BUY)"
        ), row=1, col=1)

    sells = plot_df[plot_df["Sell_Marker"].notna()]
    if not sells.empty:
        fig.add_trace(go.Scatter(
            x=sells.index, y=sells["Sell_Marker"],
            mode="markers+text",
            marker=dict(symbol="triangle-down", size=16, color="#ff1744", line=dict(width=1, color="#ffffff")),
            text=["EXIT"] * len(sells), textposition="top center",
            textfont=dict(color="#ff1744", size=11),
            name="Trailing Stop Exit"
        ), row=1, col=1)

    vol_colors = ["#26a69a" if c >= o else "#ef5350" for c, o in zip(plot_df["Close"], plot_df["Open"])]
    fig.add_trace(go.Bar(
        x=plot_df.index, y=plot_df["Volume"],
        marker_color=vol_colors, opacity=0.7, name="Volume"
    ), row=2, col=1)

    fig.update_layout(
        title=f"{ticker_name} - TradingView Chart with Scanner Trigger Markers",
        template="plotly_dark",
        paper_bgcolor="#131722",
        plot_bgcolor="#131722",
        xaxis_rangeslider_visible=False,
        height=680,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=10, r=10, t=50, b=10)
    )
    fig.update_xaxes(gridcolor="#1e222d", showspikes=True, spikemode="across", spikesnap="cursor")
    fig.update_yaxes(gridcolor="#1e222d", side="right")
    return fig

if uploaded_csv is not None:
    csv_df = pd.read_csv(uploaded_csv)
    sym_col = [c for c in csv_df.columns if "SYMBOL" in c.upper()][0]
    cap_map = {f"{s.strip()}.NS": "Custom NSE List" for s in csv_df[sym_col].dropna().unique()[:250]}
else:
    cap_map = {t: cap for cap in selected_caps for t in UNIVERSE[cap]}

if not cap_map:
    st.warning("Select at least one Market Cap segment in the sidebar.")
else:
    breakout_days = breakout_months * 21
    end_dt = datetime.today()
    start_dt = end_dt - timedelta(days=(years_back * 365) + (breakout_months * 32) + 100)

    with st.spinner("Running scanner across NSE stocks..."):
        raw_data = fetch_data(list(cap_map.keys()), start_dt.strftime("%Y-%m-%d"), end_dt.strftime("%Y-%m-%d"))
        trades_df, live_df, stock_dfs = run_backtest_and_scan(
            raw_data, cap_map, breakout_days, vcp_days, vcp_tightness,
            vol_mult, use_stage2, min_rs_pct, initial_sl_pct, trail_trigger_pct, trail_ema_weeks
        )

    tab1, tab2, tab3 = st.tabs(["Visual Chart & Trigger Markers", "Backtest Performance Table", "Recent Live Triggers (Last 5 Days)"])

    with tab1:
        if not stock_dfs:
            st.error("Could not load stock data.")
        else:
            triggered_tickers = sorted(trades_df["Ticker"].unique().tolist()) if not trades_df.empty else []
            all_tickers = sorted(list(stock_dfs.keys()))

            col_sel1, col_sel2 = st.columns(2)
            with col_sel1:
                show_only_triggered = st.checkbox("Show only stocks where scanner triggered", value=len(triggered_tickers) > 0)
                stock_choices = triggered_tickers if (show_only_triggered and triggered_tickers) else all_tickers

            with col_sel2:
                selected_stock = st.selectbox("Select Stock to Inspect Chart", stock_choices)

            if selected_stock:
                if not trades_df.empty and selected_stock in trades_df["Ticker"].values:
                    st.dataframe(trades_df[trades_df["Ticker"] == selected_stock], use_container_width=True)
                st.plotly_chart(plot_tradingview_chart(stock_dfs[selected_stock], selected_stock, trail_ema_weeks), use_container_width=True)

    with tab2:
        if trades_df.empty:
            st.info("No historical breakouts matched your current slider settings. Try loosening Max Coil Range (%) or lowering Volume Surge in the sidebar.")
        else:
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Total Triggers", len(trades_df))
            c2.metric("Win Rate", f"{(trades_df['Return (%)'] > 0).mean()*100:.1f}%")
            c3.metric("Avg Return", f"{trades_df['Return (%)'].mean():.1f}%")
            c4.metric("6M+ Runners", f"{int(trades_df['6M+ Runner'].sum())}")
            c5.metric("3x Winners (+200%)", f"{int((trades_df['Peak Gain (%)'] >= 200).sum())}")

            st.subheader("All Historical Signals (Select any Ticker in Tab 1 to view its chart)")
            st.dataframe(trades_df.sort_values(by="Return (%)", ascending=False), use_container_width=True)

    with tab3:
        st.subheader("Stocks Triggered in the Last 5 Trading Days")
        if live_df.empty:
            st.info("No stocks triggered in the last 5 trading sessions under these strict settings.")
        else:
            st.dataframe(live_df, use_container_width=True)
