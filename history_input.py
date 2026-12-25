"""Choose exactly one ticker before sorting, deduplicating or calculating returns."""
import re
import pandas as pd
from market_context import _read, PAGES, _positive
import time


def select_series(df, symbol=None):
    df = df.copy()
    selected = str(symbol or "").strip().upper()
    if "Symbol" not in df:
        if not selected:
            raise ValueError("This CSV needs a Symbol column or a --symbol argument.")
        df["Symbol"] = selected
    df["Symbol"] = df["Symbol"].astype("string").str.strip().str.upper()
    names = df.loc[df["Symbol"].notna() & (df["Symbol"] != ""), "Symbol"].unique()
    if not selected:
        if len(names) != 1:
            raise ValueError("Use --symbol to analyze one ticker per run. The CSV contains multiple or missing symbols.")
        selected = names[0]
    df = df.loc[df["Symbol"] == selected].copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df = df.loc[df["Date"].notna() & (df["Close"] > 0) & (df["Close"] < float("inf"))]
    if df.empty:
        raise ValueError(f"No usable closing prices for {selected}")
    return df.drop_duplicates(subset="Date", keep="last").set_index("Date").sort_index()


def saved_daily(symbol):
    s = symbol.strip().upper()
    if not re.fullmatch("[A-Z]{1,6}", s):
        raise ValueError("Expected a US stock or ETF.")
    raw = _read(PAGES + "data/raw/" + s + ".json")
    frame = (raw.get("timeframes") or {}).get("1D") or {}
    if raw.get("symbol") != s or frame.get("quality") != "PASS":
        raise ValueError(f"Q-State daily archive unavailable for {s}")
    rows = []
    for b in frame.get("bars") or []:
        if (isinstance(b, dict) and b.get("complete") is True and _positive(b.get("end_ts"))
                and b["end_ts"] <= time.time() and _positive(b.get("close"))):
            rows.append(dict(Symbol=s, Date=b.get("date"), Close=b["close"], Volume=b.get("volume"),
                             Open=b.get("open"), High=b.get("high"), Low=b.get("low")))
    if len(rows) < 80:
        raise ValueError("Fewer than 80 completed archive bars.")
    return pd.DataFrame(rows)
