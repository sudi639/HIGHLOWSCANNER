import io
import urllib.request
import datetime
import streamlit as st
import pandas as pd
import yfinance as yf
from pathlib import Path

DATA_FOLDER = Path("stock_data")
SYMBOL_FILE = Path("nifty500.csv")
TIMEFRAMES = ["weekly", "monthly", "quarterly"]
DEFAULT_SYMBOLS = [
    "RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS",
    "HINDUNILVR.NS", "SBIN.NS", "AXISBANK.NS", "KOTAKBANK.NS", "LT.NS",
    "BAJFINANCE.NS", "ITC.NS", "MARUTI.NS", "SUNPHARMA.NS", "HCLTECH.NS",
    "TATAMOTORS.NS", "NESTLEIND.NS", "M&M.NS", "ULTRACEMCO.NS", "HDFC.NS",
    "HDFCLIFE.NS", "TITAN.NS", "BHARTIARTL.NS", "ASIANPAINT.NS", "WIPRO.NS",
    "POWERGRID.NS", "NTPC.NS", "ONGC.NS", "ADANIENT.NS", "HINDALCO.NS",
]
NSE_SYMBOLS_URL = "https://www1.nseindia.com/content/indices/ind_nifty500list.csv"


def ensure_data_folder() -> None:
    DATA_FOLDER.mkdir(parents=True, exist_ok=True)


def fetch_nse_symbols() -> list[str]:
    try:
        request = urllib.request.Request(NSE_SYMBOLS_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=15) as response:
            text = response.read().decode("utf-8", errors="replace")

        df = pd.read_csv(io.StringIO(text))
        if "Symbol" in df.columns:
            symbols = df["Symbol"].dropna().astype(str).str.strip().unique().tolist()
        elif 0 in df.columns:
            symbols = df.iloc[:, 0].dropna().astype(str).str.strip().unique().tolist()
        else:
            return []

        return [
            sym + ".NS" if not sym.upper().endswith(".NS") else sym.upper()
            for sym in symbols
            if sym.strip()
        ]
    except Exception:
        return []


@st.cache_data(show_spinner=False)
def load_symbols() -> tuple[list[str], str]:
    if SYMBOL_FILE.exists():
        df = pd.read_csv(SYMBOL_FILE)
        if "Symbol" not in df.columns:
            raise ValueError("nifty500.csv must contain a column named 'Symbol'.")

        symbols = df["Symbol"].dropna().astype(str).str.strip().unique().tolist()
        return [symbol + ".NS" if not symbol.upper().endswith(".NS") else symbol for symbol in symbols if symbol], "local"

    symbols = fetch_nse_symbols()
    if symbols:
        return symbols, "remote"

    return DEFAULT_SYMBOLS.copy(), "default"


@st.cache_data(show_spinner=False)
def load_symbol_data(symbol: str) -> pd.DataFrame | None:
    filename = DATA_FOLDER / f"{symbol.replace('.', '_')}.csv"
    if not filename.exists():
        return None

    data = pd.read_csv(filename, index_col=0, parse_dates=True)
    if not pd.api.types.is_datetime64_any_dtype(data.index):
        data.index = pd.to_datetime(data.index, errors="coerce")
    data = data.loc[~data.index.isna()]
    return data


@st.cache_data(show_spinner=False)
def download_symbol_data(symbol: str, period: str = "1y", interval: str = "1d") -> pd.DataFrame | None:
    try:
        data = yf.download(symbol, period=period, interval=interval, progress=False, threads=False)
    except Exception as exc:
        st.warning(f"Download failed for {symbol}: {exc}")
        return None

    if data is None or data.empty:
        return None

    data.index = pd.to_datetime(data.index)
    filename = DATA_FOLDER / f"{symbol.replace('.', '_')}.csv"
    data.to_csv(filename)
    return data


def get_period_start(date: pd.Timestamp, timeframe: str) -> pd.Timestamp:
    if timeframe == "weekly":
        return (date - pd.Timedelta(days=date.weekday())).normalize()

    if timeframe == "monthly":
        return date.replace(day=1).normalize()

    if timeframe == "quarterly":
        quarter_start_month = ((date.month - 1) // 3) * 3 + 1
        return date.replace(month=quarter_start_month, day=1).normalize()

    raise ValueError(f"Unknown timeframe: {timeframe}")


def get_period_high_low(data: pd.DataFrame, timeframe: str) -> tuple[float | None, float | None]:
    latest_date = data.index.max()
    if pd.isna(latest_date):
        return None, None

    if not isinstance(latest_date, (pd.Timestamp, datetime.datetime)):
        latest_date = pd.to_datetime(latest_date, errors="coerce")

    if pd.isna(latest_date):
        return None, None

    start = get_period_start(latest_date, timeframe)
    period_data = data.loc[data.index >= start]
    if period_data.empty:
        return None, None

    high_col = period_data["High"]
    low_col = period_data["Low"]

    if isinstance(high_col, pd.DataFrame):
        high_col = high_col.iloc[:, 0] if high_col.shape[1] == 1 else high_col.max(axis=1)
    if isinstance(low_col, pd.DataFrame):
        low_col = low_col.iloc[:, 0] if low_col.shape[1] == 1 else low_col.min(axis=1)

    high_col = pd.to_numeric(high_col, errors="coerce")
    low_col = pd.to_numeric(low_col, errors="coerce")

    high_value = high_col.max() if isinstance(high_col, pd.Series) else high_col
    low_value = low_col.min() if isinstance(low_col, pd.Series) else low_col

    if pd.isna(high_value) or pd.isna(low_value):
        return None, None

    return float(high_value), float(low_value)


def scan_symbols(symbols: list[str], threshold_pct: float) -> pd.DataFrame:
    rows = []
    progress_bar = st.progress(0)
    status_text = st.empty()

    for index, symbol in enumerate(symbols, start=1):
        status_text.text(f"Scanning {symbol} ({index}/{len(symbols)})")
        data = load_symbol_data(symbol)
        if data is None:
            data = download_symbol_data(symbol)

        if data is None or data.empty:
            continue

        if "Close" not in data.columns:
            continue

        close_value = data["Close"].iloc[-1]
        if isinstance(close_value, pd.Series):
            close_value = close_value.iloc[-1] if not close_value.empty else float("nan")

        try:
            close = float(close_value)
        except (TypeError, ValueError):
            continue

        if pd.isna(close):
            continue

        row = {
            "Symbol": symbol,
            "Close": close,
        }

        for timeframe in TIMEFRAMES:
            high, low = get_period_high_low(data, timeframe)
            row[f"{timeframe.title()} High"] = high
            row[f"{timeframe.title()} Low"] = low

            if high is None or low is None:
                row[f"{timeframe.title()} Near High"] = False
                row[f"{timeframe.title()} Near Low"] = False
                row[f"{timeframe.title()} High Distance %"] = None
                row[f"{timeframe.title()} Low Distance %"] = None
                continue

            high_dist_pct = (high - close) / high * 100 if high else None
            low_dist_pct = (close - low) / low * 100 if low else None
            row[f"{timeframe.title()} Near High"] = high_dist_pct is not None and high_dist_pct <= threshold_pct
            row[f"{timeframe.title()} Near Low"] = low_dist_pct is not None and low_dist_pct <= threshold_pct
            row[f"{timeframe.title()} High Distance %"] = round(high_dist_pct, 3) if high_dist_pct is not None else None
            row[f"{timeframe.title()} Low Distance %"] = round(low_dist_pct, 3) if low_dist_pct is not None else None

        rows.append(row)
        progress_bar.progress(index / len(symbols))

    status_text.empty()
    progress_bar.empty()
    return pd.DataFrame(rows)


def filter_by_timeframe(results: pd.DataFrame, timeframe: str) -> dict[str, pd.DataFrame]:
    if results.empty:
        return {}

    high_col = f"{timeframe.title()} Near High"
    low_col = f"{timeframe.title()} Near Low"
    high_df = results.loc[results[high_col]].sort_values(f"{timeframe.title()} High Distance %")
    low_df = results.loc[results[low_col]].sort_values(f"{timeframe.title()} Low Distance %")
    return {
        "near_high": high_df,
        "near_low": low_df,
    }


def show_summary(results: pd.DataFrame) -> None:
    if results.empty:
        st.info("No symbols were successfully scanned. Please check your CSV file or internet connection.")
        return

    counts = {}
    for timeframe in TIMEFRAMES:
        counts[f"{timeframe.title()} Near High"] = int(results[f"{timeframe.title()} Near High"].sum())
        counts[f"{timeframe.title()} Near Low"] = int(results[f"{timeframe.title()} Near Low"].sum())

    st.markdown("### Scan summary")
    st.write(counts)


def show_results(results: pd.DataFrame, timeframe: str) -> None:
    groups = filter_by_timeframe(results, timeframe)
    st.subheader(f"Stocks near {timeframe.title()} Highs")
    if groups.get("near_high") is not None and not groups["near_high"].empty:
        st.dataframe(groups["near_high"][ ["Symbol", "Close", f"{timeframe.title()} High", f"{timeframe.title()} High Distance %"] ])
    else:
        st.write(f"No stocks are within the selected threshold of {timeframe.title()} highs.")

    st.subheader(f"Stocks near {timeframe.title()} Lows")
    if groups.get("near_low") is not None and not groups["near_low"].empty:
        st.dataframe(groups["near_low"][ ["Symbol", "Close", f"{timeframe.title()} Low", f"{timeframe.title()} Low Distance %"] ])
    else:
        st.write(f"No stocks are within the selected threshold of {timeframe.title()} lows.")

    st.markdown("---")
    st.write("### All timeframe counts")
    show_summary(results)


def main() -> None:
    st.set_page_config(page_title="High/Low Stock Scanner", layout="wide")
    st.title("High/Low Stock Scanner")
    st.markdown(
        "Find Nifty 500 stocks closing near weekly, monthly, and quarterly highs or lows. "
        "The app downloads data to `stock_data/` and saves one CSV per symbol."
    )
    st.sidebar.header("Scan settings")
    threshold_pct = st.sidebar.slider("Threshold (%)", min_value=0.1, max_value=5.0, value=1.0, step=0.1)
    st.sidebar.markdown("---")
    st.sidebar.markdown("If `stock_data/` already contains downloaded symbol files, the app will reuse them.")

    try:
        symbols, symbol_source = load_symbols()
    except Exception as exc:
        st.error(str(exc))
        return

    if symbol_source == "remote":
        st.sidebar.success("Symbol list fetched automatically from NSE.")
    elif symbol_source == "default":
        st.sidebar.warning("Could not fetch symbol list online; using a built-in default NSE sample list.")
    else:
        st.sidebar.info("Loaded symbols from local nifty500.csv file.")

    ensure_data_folder()

    if st.button("Scan QUATERLY"):
        st.session_state.scan_button = "quarterly"
    if st.button("Scan Monthly"):
        st.session_state.scan_button = "monthly"
    if st.button("Scan Weekly"):
        st.session_state.scan_button = "weekly"

    selected_scan = st.session_state.get("scan_button")
    if selected_scan:
        st.markdown(f"## Running {selected_scan.title()} scan")
        with st.spinner("Downloading or loading data and calculating ranges..."):
            results = scan_symbols(symbols, threshold_pct)
        show_results(results, selected_scan)
    else:
        st.info("Select a scan button above to start checking stocks near higher timeframe highs and lows.")


if __name__ == "__main__":
    main()
