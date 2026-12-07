"""
Download all raw data for the project from Yahoo Finance (via yfinance) and Wikipedia.

Run ONCE, by person A only, from the repository root:

    python src/download_data.py               # full S&P 500
    python src/download_data.py --limit 20    # quick test on the first 20 tickers

Outputs (committed to Git, read by everyone's notebook):
    data/raw/universe.csv          one row per stock: Ticker, Name, Sector, SubIndustry, SectorETF
    data/raw/events_raw.csv.gz     one row per analyst event (ratings and price targets)
    data/raw/splits.csv            one row per stock split
    data/raw/prices.csv.gz         one row per stock-day: Date, Ticker, Open, High, Low, Close

Safety features (changes vs. the code in the spec):
  * Every ticker is saved to data/raw/_cache/ as soon as it is downloaded, and tickers
    already in the cache are skipped. If the run crashes or Yahoo rate-limits you,
    just run the script again and it continues where it stopped.
  * Large files are written gzip-compressed so they stay well under GitHub's file limits.
    pandas reads them directly: pd.read_csv("data/raw/prices.csv.gz").

Note: Yahoo's data is for personal, non-commercial use. Keep this repository private.
"""

import argparse
import time
from pathlib import Path

import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CACHE = RAW / "_cache"
PRICE_START = "2018-12-01"  # 252 trading days before Jan 2020 targets, so 12-month momentum exists (was 2019-06-01)

SECTOR_ETF = {
    "Information Technology": "XLK", "Financials": "XLF", "Health Care": "XLV",
    "Energy": "XLE", "Consumer Discretionary": "XLY", "Consumer Staples": "XLP",
    "Industrials": "XLI", "Utilities": "XLU", "Materials": "XLB",
    "Real Estate": "XLRE", "Communication Services": "XLC",
}
BENCHMARKS = ["SPY"] + list(SECTOR_ETF.values())


# ---------------------------------------------------------------- step 1: universe
def get_universe() -> pd.DataFrame:
    """Current S&P 500 members with GICS sector, from Wikipedia's first table."""
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    uni = pd.read_html(url, storage_options={"User-Agent": "Mozilla/5.0"})[0]
    uni = uni.rename(columns={"Symbol": "Ticker", "Security": "Name",
                              "GICS Sector": "Sector", "GICS Sub-Industry": "SubIndustry"})
    uni["Ticker"] = uni["Ticker"].str.replace(".", "-", regex=False)  # BRK.B -> BRK-B (Yahoo format)
    uni["SectorETF"] = uni["Sector"].map(SECTOR_ETF)
    return uni[["Ticker", "Name", "Sector", "SubIndustry", "SectorETF"]]


# ---------------------------------------------------- step 2a: analyst events + splits
def download_ticker(t: str) -> None:
    """Download one ticker's analyst events and splits and save both to the cache."""
    tk = yf.Ticker(t)

    ud = tk.upgrades_downgrades
    if ud is None or ud.empty:
        ud = pd.DataFrame()  # still saved, so the ticker counts as done
    else:
        ud = ud.reset_index().assign(Ticker=t)
    ud.to_csv(CACHE / f"events_{t}.csv", index=False)

    sp = tk.splits
    sp = pd.DataFrame({"Date": sp.index.tz_localize(None) if len(sp) else [],
                       "Ticker": t, "Ratio": sp.values})
    sp.to_csv(CACHE / f"splits_{t}.csv", index=False)


def download_events(tickers: list[str], pause: float = 1.5) -> list[str]:
    """Loop over tickers, skipping cached ones. Returns tickers that failed."""
    failed = []
    for i, t in enumerate(tickers, 1):
        if (CACHE / f"events_{t}.csv").exists() and (CACHE / f"splits_{t}.csv").exists():
            continue
        try:
            download_ticker(t)
            print(f"[{i}/{len(tickers)}] {t} ok")
        except Exception as e:  # mostly rate limits: back off, re-run the script later
            failed.append(t)
            print(f"[{i}/{len(tickers)}] {t} FAILED: {e}")
            time.sleep(30)
        time.sleep(pause)
    return failed


def read_cached(prefix: str, tickers: list[str]) -> pd.DataFrame:
    """Combine the per-ticker cache files of one kind into a single table."""
    frames = []
    for t in tickers:
        f = CACHE / f"{prefix}_{t}.csv"
        if f.exists() and f.stat().st_size > 1:
            try:
                frames.append(pd.read_csv(f))
            except pd.errors.EmptyDataError:
                pass
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# --------------------------------------------------------------- step 2b: prices
def to_long(px: pd.DataFrame) -> pd.DataFrame:
    """yf.download(..., group_by='ticker') returns wide columns (Ticker, Field).
    Reshape to one row per Date and Ticker."""
    long = px.stack(level=0, future_stack=True).rename_axis(["Date", "Ticker"]).reset_index()
    return long[["Date", "Ticker", "Open", "High", "Low", "Close"]].dropna(subset=["Close"])


def download_prices(tickers: list[str], batch_size: int = 100) -> None:
    """Daily OHLC prices in batches; each batch is cached separately."""
    for k in range(0, len(tickers), batch_size):
        f = CACHE / f"prices_batch_{k // batch_size:03d}.csv"
        if f.exists():
            continue
        batch = tickers[k:k + batch_size]
        px = yf.download(batch, start=PRICE_START, auto_adjust=False,
                         group_by="ticker", progress=False)
        to_long(px).to_csv(f, index=False)
        print(f"prices batch {k // batch_size + 1}: {len(batch)} tickers")
        time.sleep(5)


# ---------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="only the first N tickers (for testing)")
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)

    uni = get_universe()
    if args.limit:
        uni = uni.head(args.limit)
    uni.to_csv(RAW / "universe.csv", index=False)
    tickers = uni["Ticker"].tolist()
    print(f"Universe: {len(tickers)} stocks")

    failed = download_events(tickers)
    read_cached("events", tickers).to_csv(RAW / "events_raw.csv.gz", index=False)
    read_cached("splits", tickers).to_csv(RAW / "splits.csv", index=False)

    # Prices: batches are cached under a fixed ticker order, so don't change --limit between runs
    download_prices(tickers + BENCHMARKS)
    batches = sorted(CACHE.glob("prices_batch_*.csv"))
    pd.concat([pd.read_csv(f) for f in batches]).to_csv(RAW / "prices.csv.gz", index=False)

    print("Done. Saved files in data/raw/.")
    if failed:
        print(f"{len(failed)} tickers failed; run the script again to retry them: {failed}")


if __name__ == "__main__":
    main()
