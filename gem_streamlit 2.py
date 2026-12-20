import io
import itertools
import urllib.request
import warnings
import pandas as pd
import streamlit as st
import yfinance as yf

warnings.filterwarnings("ignore")

st.set_page_config(page_title="GEM Scanner Optimizer", layout="wide")
st.title("GEM Breakout Scanner — Iterative Optimizer")

# ---------------------------------------------------------
# BUILT-IN NSE UNIVERSE PRESETS (NO MANUAL TYPING NEEDED)
# ---------------------------------------------------------
NIFTY_100_SAMPLE = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "BHARTIARTL.NS", "ICICIBANK.NS",
    "INFY.NS", "SBIN.NS", "HINDUNILVR.NS", "ITC.NS", "LT.NS",
    "BAJFINANCE.NS", "HCLTECH.NS", "MARUTI.NS", "SUNPHARMA.NS", "ADANIENT.NS",
    "KOTAKBANK.NS", "TITAN.NS", "ONGC.NS", "TATAMOTORS.NS", "NTPC.NS",
    "AXISBANK.NS", "ADANIPORTS.NS", "ULTRACEMCO.NS", "M&M.NS", "POWERGRID.NS",
    "BAJAJFINSV.NS", "COALINDIA.NS", "WIPRO.NS", "HAL.NS", "ASIANPAINT.NS",
    "TATASTEEL.NS", "BEL.NS", "SIEMENS.NS", "TRENT.NS", "ZOMATO.NS",
    "IOC.NS", "DLF.NS", "VBL.NS", "JIOFIN.NS", "GRASIM.NS",
    "HINDZINC.NS", "PIDILITIND.NS", "PFC.NS", "RECLTD.NS", "TECHM.NS",
    "GAIL.NS", "INDIGO.NS", "AMBUJACEM.NS", "BANKBARODA.NS", "GODREJCP.NS",
    "DIVISLAB.NS", "CIPLA.NS", "EICHERMOT.NS", "BPCL.NS", "PNB.NS",
    "TVSMOTOR.NS", "CHOLAFIN.NS", "ABB.NS", "HAVELLS.NS", "DABUR.NS",
    "UNIONBANK.NS", "CANBK.NS", "SHRIRAMFIN.NS", "DRREDDY.NS", "HEROMOTOCO.NS",
    "TATAPOWER.NS", "JSWSTEEL.NS", "INDHOTEL.NS", "MOTHERSON.NS", "CGPOWER.NS",
    "POLYCAB.NS", "PERSISTENT.NS", "DIXON.NS", "SUZLON.NS", "RVNL.NS",
    "IRFC.NS", "MAZDOCK.NS", "COCHINSHIP.NS", "BHEL.NS", "CUMMINSIND.NS",
    "MAXHEALTH.NS", "APOLLOHOSP.NS", "LUPIN.NS", "AUROPHARMA.NS", "TORNTPHARM.NS",
    "BOSCHLTD.NS", "ICICIGI.NS", "SBILIFE.NS", "HDFCLIFE.NS", "BAJAJ-AUTO.NS",
    "BRITANNIA.NS", "NESTLEIND.NS", "COLPAL.NS", "MARICO.NS", "BERGEPAINT.NS",
    "SRF.NS", "PIIND.NS", "ASTRAL.NS", "SUPREMEIND.NS", "BALKRISIND.NS"
]

@st.cache_data(show_spinner=False)
def load_nse_universe(choice, uploaded_file):
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        col = next((c for c in df.columns if "SYMBOL" in c.upper()), df.columns[0])
        syms = df[col].dropna().astype(str).str.strip().str.upper().tolist()
        return [s if s.endswith(".NS") else f"{s}.NS" for s in syms if s]

    url_map = {
        "Nifty 500 (Live from NSE)": "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv",
        "Nifty Midcap 150 (Live from NSE)": "https://nsearchives.nseindia.com/content/indices/ind_niftymidcap150list.csv",
        "Nifty Smallcap 250 (Live from NSE)": "https://nsearchives.nseindia.com/content/indices/ind_niftysmallcap250list.csv",
    }
    if choice in url_map:
        try:
            req = urllib.request.Request(
                url_map[choice],
                headers={"User-Agent": "Mozilla/5.0"}
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                df = pd.read_csv(io.BytesIO(resp.read()))
                syms = df["Symbol"].dropna().astype(str).str.strip().str.upper().tolist()
                return [f"{s}.NS" for s in syms if s]
        except Exception:
            st.warning("Could not fetch live NSE CSV (network/firewall). Falling back to built-in 100-stock NSE list.")
            return NIFTY_100_SAMPLE

    return NIFTY_100_SAMPLE

# ---------------------------------------------------------
# SIDEBAR CONFIGURATION
# ---------------------------------------------------------
st.sidebar.header("1. Stock Universe")
universe_choice = st.sidebar.selectbox(
    "Choose NSE Stock Universe",
    [
        "Nifty 500 (Live from NSE)",
        "Nifty Midcap 150 (Live from NSE)",
        "Nifty Smallcap 250 (Live from NSE)",
        "Built-in Top 100 NSE Stocks"
    ]
)
uploaded_csv = st.sidebar.file_uploader("Or Upload Custom Symbol CSV (Column: Symbol)", type=["csv"])

st.sidebar.header("2. Backtest & Success Rules")
start_date = st.sidebar.text_input("Start Date (YYYY-MM-DD)", "2016-01-01")
min_green = st.sidebar.slider("Min Green Months (out of next 6)", 1, 6, 5)
min_trades = st.sidebar.number_input("Min Signals Required", min_value=1, value=3)

st.sidebar.header("3. Filter Relaxation (Optional)")
relax_base = st.sidebar.checkbox("Include relaxed Base/Pullback check (3M ago <= 1.05 * EMA6)", value=True)
relax_bb = st.sidebar.checkbox("Include wider Upper BB buffer (up to 1.08x)", value=True)

# ---------------------------------------------------------
# DATA FETCHING (CHUNKED + CACHED)
# ---------------------------------------------------------
@st.cache_data(show_spinner=False)
def fetch_monthly_data(symbols, start_date):
    data = {}
    chunk_size = 50
    for i in range(0, len(symbols), chunk_size):
        batch = symbols[i:i + chunk_size]
        try:
            raw = yf.download(batch, start=start_date, progress=False, group_by="ticker", threads=True)
        except Exception:
            continue

        for sym in batch:
            try:
                df = raw[sym].dropna() if len(batch) > 1 else raw.dropna()
                if df.empty:
                    continue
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
                    m_df["NEXT_6_GREEN_COUNT"] = sum(is_green.shift(-k) for k in range(1, 7))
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
            (df["Close"].shift(3) <= df["EMA_6"].shift(3) * params["base_ema_mult"]) &
            (df["ATR_14"].shift(2) <= df["ATR_14"].shift(5) * params["atr_contraction"]) &
            (df["Close"] <= df["BB_UPPER"] * params["bb_buffer"]) &
            ((df["Close"] * df["Volume"]) > params["min_turnover"]) &
            (df["NEXT_6_GREEN_COUNT"].notna())
        )

        for dt, row in df[cond].iterrows():
            green_cnt = int(row["NEXT_6_GREEN_COUNT"])
            signals.append({
                "Date": dt.strftime("%Y-%m-%d"),
                "Symbol": sym.replace(".NS", ""),
                "Entry": round(row["Close"], 2),
                "Green_Months": green_cnt,
                "Fwd_6M_Ret_%": round(row["FWD_6M_RET"] * 100, 2),
                "Win": int(green_cnt >= min_green_target)
            })
    return pd.DataFrame(signals)

if st.button("Run Iterative Optimizer", type="primary"):
    symbols = load_nse_universe(universe_choice, uploaded_csv)
    with st.spinner(f"Downloading monthly data for {len(symbols)} NSE stocks (cached after first run)..."):
        market_data = fetch_monthly_data(symbols, start_date)

    st.info(f"Loaded valid monthly history for **{len(market_data)}** stocks.")

    param_grid = {
        "breakout_months": [12, 18, 24],
        "vol_surge_mult":  [1.4, 1.8, 2.2],
        "vol_accum_mult":  [1.10, 1.25],
        "base_ema_mult":   [1.015, 1.05] if relax_base else [1.015],
        "atr_contraction": [0.95, 1.05],
        "bb_buffer":       [1.01, 1.04, 1.08] if relax_bb else [1.01, 1.03],
        "min_turnover":    [1_000_000, 25_000_000]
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
        st.warning("Still 0 combinations met Min Signals. Try lowering Min Signals to 1 or setting Start Date to 2012-01-01.")
    else:
        leaderboard = pd.DataFrame(results).sort_values(
            by=["Win_Rate_%", "Avg_Green_Mos", "Avg_6M_Ret_%"], ascending=False
        )
        st.subheader(f"Top Parameter Combinations (Target: >= {min_green}/6 Green Months)")
        st.dataframe(leaderboard, use_container_width=True)

        st.download_button(
            "Download Leaderboard CSV",
            leaderboard.to_csv(index=False).encode("utf-8"),
            "gem_optimizer_leaderboard.csv",
            "text/csv"
        )

        best_params = leaderboard.iloc[0].to_dict()
        st.subheader("Individual Signals for #1 Ranked Setting")
        best_signals = run_gem_scan(market_data, best_params, min_green)
        st.dataframe(best_signals, use_container_width=True)

        st.download_button(
            "Download Winning Signals CSV",
            best_signals.to_csv(index=False).encode("utf-8"),
            "gem_winning_signals.csv",
            "text/csv"
        )
