"""Market data sources, user CSV imports, and the Kenneth French Data Library."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO, StringIO
from pathlib import Path
import re
import time
from typing import Callable, Optional
import zipfile

import numpy as np
import pandas as pd
import requests

from .core import ResearchError, monthly_prices, normalize_factors, normalize_fundamentals

FRENCH_ROOT = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FRENCH_FILES = {
    "FF5": "F-F_Research_Data_5_Factors_2x3_CSV.zip",
    "FF3": "F-F_Research_Data_Factors_CSV.zip",
}
SP500_CSV_URL = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
DEFAULT_SP500_CACHE = Path.home() / ".factorlab_cache" / "sp500_constituents.csv"


def parse_sp500_csv(text: str) -> list[str]:
    """Parse constituent tickers from datasets/s-and-p-500-companies CSV.

    Converts dot share-class suffixes (e.g. BRK.B) to hyphens (BRK-B) for Yahoo Finance.
    """
    try:
        df = pd.read_csv(StringIO(text))
    except Exception as exc:
        raise ResearchError(f"Could not parse S&P 500 CSV: {exc}") from exc
    col = next((c for c in df.columns if str(c).strip().lower() in ("symbol", "ticker")), None)
    if col is None:
        raise ResearchError("The S&P 500 CSV is missing a Symbol column.")
    symbols = list(dict.fromkeys(
        str(val).strip().upper().replace(".", "-")
        for val in df[col].dropna()
        if str(val).strip()
    ))
    if not symbols:
        raise ResearchError("No ticker symbols were found in the S&P 500 CSV.")
    return symbols


def get_sp500_tickers(cache_path: Optional[Path] = DEFAULT_SP500_CACHE,
                      max_age_hours: float = 24.0) -> list[str]:
    """Fetch current S&P 500 constituents from datasets/s-and-p-500-companies with local caching."""
    if cache_path is not None and cache_path.exists():
        age_hours = (time.time() - cache_path.stat().st_mtime) / 3600
        if age_hours < max_age_hours:
            return parse_sp500_csv(cache_path.read_text(encoding="utf-8"))
    try:
        response = requests.get(
            SP500_CSV_URL,
            timeout=20,
            headers={"User-Agent": "FactorLab/1.0 research toolkit"},
        )
        response.raise_for_status()
        text = response.text
    except requests.RequestException as exc:
        raise ResearchError(f"S&P 500 constituent download failed: {exc}") from exc
    symbols = parse_sp500_csv(text)
    if cache_path is not None:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(text, encoding="utf-8")
        except OSError:
            pass
    return symbols


def get_yahoo_prices(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Download daily adjusted close prices and return monthly prices."""
    try:
        import yfinance as yf
    except ImportError as exc:
        raise ResearchError("yfinance is missing: install packages from requirements.txt.") from exc
    symbols = list(dict.fromkeys(t.strip().upper() for t in tickers if t.strip()))
    if not symbols:
        raise ResearchError("Enter at least one ticker symbol.")
    try:
        start_ts = pd.Timestamp(start)
        end_ts = pd.Timestamp(end)
    except (TypeError, ValueError) as exc:
        raise ResearchError("Start and end dates must use YYYY-MM-DD format.") from exc
    if start_ts >= end_ts:
        raise ResearchError("Start date must be before end date.")
    end_exclusive = (end_ts + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    try:
        df = yf.download(symbols, start=start, end=end_exclusive, interval="1d",
                         auto_adjust=True, group_by="column", multi_level_index=True,
                         progress=False, threads=True)
    except Exception as exc:
        raise ResearchError(f"Yahoo Finance download failed: {exc}") from exc
    if df is None or df.empty:
        raise ResearchError("Yahoo Finance returned no price data.")
    if isinstance(df.columns, pd.MultiIndex):
        try:
            if "Close" in df.columns.get_level_values(0):
                close = df.xs("Close", axis=1, level=0)
            else:
                close = df.xs("Close", axis=1, level=1)
        except KeyError as exc:
            raise ResearchError("The Yahoo Finance response has no Close column.") from exc
    else:
        if "Close" not in df:
            raise ResearchError("Close column is missing.")
        close = df[["Close"]].rename(columns={"Close": symbols[0]})
    if isinstance(close, pd.Series):
        close = close.to_frame(name=symbols[0])
    close.columns = [str(c).upper() for c in close.columns]
    missing = [x for x in symbols if x not in close.columns or close[x].dropna().empty]
    if missing:
        raise ResearchError("No prices found for: " + ", ".join(missing))
    # Exclude the current partial month.
    dates = pd.DatetimeIndex(close.index)
    if dates.tz is not None:
        dates = dates.tz_localize(None)
    close = close.loc[dates.to_period("M") != pd.Timestamp.now().to_period("M")]
    if close.empty:
        raise ResearchError("No completed monthly prices are available in the requested date range.")
    return monthly_prices(close[symbols])


def _safe_float(value) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return np.nan
    return num if np.isfinite(num) else np.nan


def get_yahoo_snapshot(tickers: list[str],
                       max_workers: int = 6,
                       progress_cb: Optional[Callable[[int, int], None]] = None) -> pd.DataFrame:
    """Current fundamental snapshot for exploration/screening only, never for backtesting."""
    try:
        import yfinance as yf
    except ImportError as exc:
        raise ResearchError("yfinance is missing.") from exc
    symbols = list(dict.fromkeys(t.upper().strip() for t in tickers if t and t.strip()))
    if not symbols:
        raise ResearchError("Enter at least one ticker symbol.")

    def fetch_one(ticker: str) -> dict:
        try:
            data = yf.Ticker(ticker).info or {}
            price_to_book = _safe_float(data.get("priceToBook"))
            bm = 1 / price_to_book if pd.notna(price_to_book) and price_to_book > 0 else np.nan
            return {
                "ticker": ticker,
                "name": data.get("shortName", ""),
                "market_cap": _safe_float(data.get("marketCap")),
                "trailing_pe": _safe_float(data.get("trailingPE")),
                "forward_pe": _safe_float(data.get("forwardPE")),
                "book_to_market": bm,
                "roe_proxy": _safe_float(data.get("returnOnEquity")),
                "status": "ok",
            }
        except Exception as exc:
            return {
                "ticker": ticker,
                "name": "",
                "market_cap": np.nan,
                "trailing_pe": np.nan,
                "forward_pe": np.nan,
                "book_to_market": np.nan,
                "roe_proxy": np.nan,
                "status": str(exc)[:110],
            }

    total = len(symbols)
    results: dict[str, dict] = {}
    if total > 10 and max_workers > 1:
        done = 0
        with ThreadPoolExecutor(max_workers=min(max_workers, total)) as pool:
            futures = {pool.submit(fetch_one, sym): sym for sym in symbols}
            for fut in as_completed(futures):
                sym = futures[fut]
                results[sym] = fut.result()
                done += 1
                if progress_cb and (done % 10 == 0 or done == total):
                    progress_cb(done, total)
    else:
        for done, sym in enumerate(symbols, 1):
            results[sym] = fetch_one(sym)
            if progress_cb:
                progress_cb(done, total)
    return pd.DataFrame([results[sym] for sym in symbols])


def get_french_factors(model: str = "FF5") -> pd.DataFrame:
    if model not in FRENCH_FILES:
        raise ResearchError("Choose FF3 or FF5.")
    url = FRENCH_ROOT + FRENCH_FILES[model]
    try:
        response = requests.get(url, timeout=35, headers={"User-Agent": "FactorLab/1.0 research toolkit"})
        response.raise_for_status()
        with zipfile.ZipFile(BytesIO(response.content)) as z:
            csv_name = next((name for name in z.namelist() if name.lower().endswith(".csv")), None)
            if not csv_name:
                raise ResearchError("The Kenneth French archive contains no CSV.")
            text = z.read(csv_name).decode("utf-8-sig", errors="replace")
    except (requests.RequestException, OSError, zipfile.BadZipFile) as exc:
        raise ResearchError(f"Kenneth French download failed: {exc}") from exc
    return parse_french_csv(text, model)


def parse_french_csv(text: str, model: str = "FF5") -> pd.DataFrame:
    """Read the monthly YYYYMM section, not the annual YYYY section."""
    wanted = ["MKT_RF", "SMB", "HML", "RMW", "CMA", "RF"] if model == "FF5" else ["MKT_RF", "SMB", "HML", "RF"]
    rows = []
    started = False
    for line in text.splitlines():
        fields = [c.strip() for c in line.split(",")]
        is_month = bool(fields and re.fullmatch(r"\d{6}", fields[0]))
        if not is_month:
            if started:
                break
            continue
        started = True
        if len(fields) < len(wanted) + 1:
            raise ResearchError("Incomplete monthly row in the Kenneth French dataset.")
        try:
            period = pd.Period(fields[0], freq="M")
            values = [float(value) / 100 for value in fields[1:len(wanted) + 1]]
        except (ValueError, TypeError) as exc:
            raise ResearchError("Could not parse monthly Kenneth French values.") from exc
        rows.append([period, *values])
    if not rows:
        raise ResearchError("No YYYYMM monthly rows found in Kenneth French CSV.")
    frame = pd.DataFrame(rows, columns=["date", *wanted]).set_index("date")
    # Some Kenneth French datasets use -99.99 or -999.00 as missing values.
    frame = frame.mask(frame <= -0.999)
    return normalize_factors(frame)


def read_prices_csv(path: str | Path) -> pd.DataFrame:
    """Wide CSV: date,AAPL,MSFT. Long CSV: date,ticker,close."""
    try:
        raw = pd.read_csv(path)
    except Exception as exc:
        raise ResearchError(f"Could not read prices CSV: {exc}") from exc
    cols = {str(c).strip().lower(): c for c in raw.columns}
    date_col = cols.get("date") or cols.get("datetime")
    if date_col is None:
        raise ResearchError("A date column is required.")
    raw[date_col] = pd.to_datetime(raw[date_col], errors="coerce")
    if raw[date_col].isna().any():
        raise ResearchError("The price dataset contains invalid dates.")
    if "ticker" in cols:
        value_col = cols.get("close") or cols.get("adjusted_close") or cols.get("adj close")
        if not value_col:
            raise ResearchError("Long-form prices CSV requires date,ticker,close columns.")
        raw[cols["ticker"]] = raw[cols["ticker"]].astype(str).str.upper().str.strip()
        if raw.duplicated([date_col, cols["ticker"]]).any():
            raise ResearchError("Duplicate date/ticker pairs in price data.")
        p = raw.pivot(index=date_col, columns=cols["ticker"], values=value_col)
    else:
        p = raw.set_index(date_col)
    return monthly_prices(p)


def read_fundamentals_csv(path: str | Path) -> pd.DataFrame:
    try:
        return normalize_fundamentals(pd.read_csv(path))
    except (OSError, pd.errors.ParserError) as exc:
        raise ResearchError(f"Could not read fundamentals CSV: {exc}") from exc


def read_factors_csv(path: str | Path) -> pd.DataFrame:
    """Read date,MKT_RF,SMB,HML,RMW,CMA,RF in percentage points.

    Convention: 2.0 represents 2 percent (converted to 0.02).
    """
    try:
        raw = pd.read_csv(path)
    except Exception as exc:
        raise ResearchError(f"Could not read factor CSV: {exc}") from exc
    col = next((c for c in raw.columns if c.strip().lower() == "date"), None)
    if col is None:
        raise ResearchError("Factor CSV requires a date column (YYYY-MM).")
    try:
        dates = pd.PeriodIndex(raw[col].astype(str), freq="M")
    except Exception as exc:
        raise ResearchError("Factor CSV contains invalid dates (use YYYY-MM).") from exc
    fac = raw.drop(columns=[col])
    fac.index = dates
    fac = fac.apply(pd.to_numeric, errors="coerce") / 100
    return normalize_factors(fac)
