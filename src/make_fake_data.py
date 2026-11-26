"""
Make a small FAKE dataset with exactly the columns of the real files, so every
notebook can run from top to bottom before the Yahoo download exists.

    python src/make_fake_data.py

Writes data/fake/:
    universe.csv, events_raw.csv.gz, splits.csv, prices.csv.gz      (like data/raw/)
    events_clean.csv.gz, events_outcomes.csv.gz, model_table.csv.gz (like data/processed/)

The numbers are random. They are only for checking that code runs and that the
columns fit together. Never put a result computed on fake data in the report.
"""

import numpy as np
import pandas as pd

from config import CONFIG

OUT = CONFIG["fake"]
rng = np.random.default_rng(CONFIG["seed"])

SECTORS = {"Information Technology": "XLK", "Financials": "XLF", "Health Care": "XLV",
           "Energy": "XLE", "Consumer Discretionary": "XLY", "Consumer Staples": "XLP",
           "Industrials": "XLI", "Utilities": "XLU", "Materials": "XLB",
           "Real Estate": "XLRE", "Communication Services": "XLC"}
FIRMS = ["Alpha Securities", "Beta Capital", "Gamma Partners", "Delta Research", "Epsilon Bank",
         "Zeta Markets", "Eta Advisors", "Theta Group", "Iota Brokers", "Kappa & Co",
         "Lambda Equity", "Mu Investments"]
GRADES = ["Buy", "Overweight", "Outperform", "Strong Buy", "Hold", "Neutral",
          "Equal-Weight", "Market Perform", "Underperform", "Sell", "Underweight"]
ACTIONS = ["up", "down", "main", "init", "reit"]


def prices_table(tickers):
    """Random-walk daily prices from June 2019, one block per ticker."""
    dates = pd.bdate_range("2019-06-03", "2026-11-20")
    frames = []
    for t in tickers:
        close = 50 * np.exp(np.cumsum(rng.normal(0.0004, 0.018, len(dates))))
        open_ = close * (1 + rng.normal(0, 0.004, len(dates)))
        high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.008, len(dates))))
        low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.008, len(dates))))
        frames.append(pd.DataFrame({"Date": dates, "Ticker": t, "Open": open_.round(2),
                                    "High": high.round(2), "Low": low.round(2),
                                    "Close": close.round(2)}))
    return pd.concat(frames, ignore_index=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    # ---- raw files -------------------------------------------------------
    sectors = list(SECTORS)
    tickers = [f"FK{i:02d}" for i in range(30)]
    universe = pd.DataFrame({"Ticker": tickers, "Name": [f"Fake Company {i}" for i in range(30)],
                             "Sector": [sectors[i % len(sectors)] for i in range(30)],
                             "SubIndustry": "Fake"})
    universe["SectorETF"] = universe["Sector"].map(SECTORS)
    universe.to_csv(OUT / "universe.csv", index=False)

    prices = prices_table(tickers + ["SPY"] + list(SECTORS.values()))
    prices.to_csv(OUT / "prices.csv.gz", index=False)
    last_close = prices.set_index(["Ticker", "Date"])["Close"]

    n = 4000
    dates = pd.to_datetime(rng.choice(pd.bdate_range("2019-01-02", "2026-06-30"), n))
    tick = rng.choice(tickers, n)
    ref = np.array([last_close.get((t, d), 50.0) for t, d in zip(tick, dates)])
    target = (ref * rng.normal(1.12, 0.15, n)).round(0)
    prior = np.where(rng.random(n) < 0.11, 0, (target * rng.normal(0.97, 0.05, n)).round(0))
    events = pd.DataFrame({
        "GradeDate": dates + pd.Timedelta(hours=13),
        "Firm": rng.choice(FIRMS, n), "ToGrade": rng.choice(GRADES, n), "FromGrade": rng.choice(GRADES, n),
        "Action": rng.choice(ACTIONS, n), "priceTargetAction": rng.choice(["Raises", "Lowers", "Maintains"], n),
        "currentPriceTarget": target, "priorPriceTarget": prior, "Ticker": tick})
    events["GradeDate"] = events["GradeDate"].dt.tz_localize("UTC")   # like Yahoo: with time zone
    events.to_csv(OUT / "events_raw.csv.gz", index=False)

    pd.DataFrame({"Date": pd.to_datetime(["2022-06-06", "2024-06-10"]), "Ticker": ["FK03", "FK07"],
                  "Ratio": [20.0, 10.0]}).to_csv(OUT / "splits.csv", index=False)

    # ---- processed files: one per notebook, so B, C and D can start alone ---
    ev = events.copy()
    ev["Date"] = dates.normalize()
    ev = ev[(ev["Date"] >= CONFIG["start"]) & (ev["Date"] <= CONFIG["end"])].copy()
    ev["Rating"] = rng.choice(["BUY", "HOLD", "SELL"], len(ev), p=[0.80, 0.17, 0.03])
    ev["Target"] = ev["currentPriceTarget"]
    ev["RefClose"] = ref[ev.index]
    ev["BadRatio"] = False
    ev["GapQuarter"] = False
    ev = ev.reset_index(drop=True)
    ev.to_csv(OUT / "events_clean.csv.gz", index=False)

    out = ev.merge(universe[["Ticker", "Sector", "SectorETF"]], on="Ticker", how="left")
    out["Gap"] = out["Target"] / out["RefClose"] - 1
    out["AbsGap"] = out["Gap"].abs()
    out["GapBucket"] = pd.cut(out["AbsGap"], bins=CONFIG["gap_bins"], labels=CONFIG["gap_labels"])
    out["Direction"] = np.where(out["Gap"] >= 0, "UP", "DOWN")
    p_hit = 1 / (1 + np.exp(-(1.2 - 6 * out["AbsGap"])))          # bigger gap, fewer hits
    out["Hit"] = (rng.random(len(out)) < p_hit).astype(int)
    out["DaysToHit"] = np.where(out["Hit"] == 1, rng.integers(1, CONFIG["horizon"] + 1, len(out)), np.nan)
    out["EntryDate"] = out["Date"] + pd.offsets.BDay(1)
    out["ExitDate"] = out["Date"] + pd.offsets.BDay(CONFIG["horizon"])
    out["Entry"] = out["RefClose"]
    out["StockRet"] = rng.normal(0.10, 0.30, len(out))
    out["Exit"] = out["Entry"] * (1 + out["StockRet"])
    out["SectorRetWindow"] = rng.normal(0.08, 0.15, len(out))
    out["ExcessRet"] = out["StockRet"] - out["SectorRetWindow"]
    out.to_csv(OUT / "events_outcomes.csv.gz", index=False)

    mt = out.copy()
    mt["Vol60"] = rng.uniform(0.15, 0.6, len(mt))
    mt["Mom3m"] = rng.normal(0.03, 0.12, len(mt))
    mt["Mom12m"] = rng.normal(0.12, 0.30, len(mt))
    mt["SPY3m"] = rng.normal(0.03, 0.06, len(mt))
    mt.to_csv(OUT / "model_table.csv.gz", index=False)

    print(f"Fake data written to {OUT}: {len(events)} raw events, {len(out)} outcomes, "
          f"{len(tickers)} stocks, {len(FIRMS)} banks. Random numbers: for testing code only.")


if __name__ == "__main__":
    main()
