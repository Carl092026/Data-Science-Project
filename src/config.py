"""
CONFIG: every date, threshold, seed and feature list of the project, in one place.

Functions never type these values themselves: the notebook passes the matching
CONFIG entry as an argument, e.g. clean_events(raw, CONFIG["start"], CONFIG["end"], ...).
A robustness check is then a one-line change here (e.g. horizon=126 for 6 months).

In a notebook (VS Code or Jupyter, started from notebooks/):
    import sys; sys.path.append("../src")
    from config import CONFIG
In Colab, with the repository as the working folder, use sys.path.append("src").

Which data a notebook uses is picked by raw_dir() and processed_file() below:
the full download if it exists, else the 10-stock sample, else the fake data
from make_fake_data.py. So every notebook runs before the download is done.

Only person A changes this file; ask A for a new setting.
"""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

CONFIG = dict(
    # Folders
    raw=ROOT / "data" / "raw",
    processed=ROOT / "data" / "processed",
    sample=ROOT / "data" / "sample",
    fake=ROOT / "data" / "fake",
    figures=ROOT / "report" / "figures",

    # Block A: which targets we study and how they are cleaned
    start="2020-01-01",                      # first target date
    end="2025-11-24",                        # last target date with a full 12-month window
    rating_words={                           # checked in this order: SELL, BUY, HOLD
        "SELL": ["underperform", "underweight", "sell", "reduce", "negative"],
        "BUY": ["outperform", "overweight", "buy", "positive", "accumulate", "add"],
        "HOLD": ["hold", "neutral", "equal", "perform", "weight", "in-line", "mixed", "peer"],
    },
    firm_aliases={},                         # name variant -> one name; fill after value_counts()
    ratio_bounds=(0.3, 3.0),                 # target / last close outside this range is flagged
    gap_min_median=3,                        # feed-gap flag: stocks with >= 3 events a quarter

    # Block B: outcomes
    horizon=252,                             # trading days = 12 months
    gap_bins=[0, 0.05, 0.15, 0.30, np.inf],  # buckets of |target / price - 1|
    gap_labels=["<5%", "5-15%", "15-30%", ">30%"],

    # Block C: features and models
    num_features=["Gap", "AbsGap", "Vol60", "Mom3m", "Mom12m", "SPY3m"],
    cat_features=["Sector", "Rating", "Action", "Direction"],
    test_start="2025-01-01",                 # time split: train before, test from this date
    test_size=0.2,                           # random split
    cv_splits=5,                             # TimeSeriesSplit folds for tuning
    seed=42,

    # Block D: bank scores
    min_targets=30,                          # banks ranked only with >= 30 targets ...
    min_stocks=15,                           # ... on >= 15 different stocks
    n_boot=500,                              # bootstrap samples (resampling whole stocks)
    share_days=365,                          # look-back window for BankSectorShare
    periods={"early": (2020, 2022), "late": (2023, 2025)},
    k_range=range(2, 7),                     # k-means: numbers of clusters to try
)


# ---------------------------------------------------------------------------
# Which data to use: full download, then the 10-stock sample, then fake data
# ---------------------------------------------------------------------------
_ORDER = ["raw", "sample", "fake"]


def raw_dir(source="auto"):
    """Folder with universe, events_raw, splits and prices.

    source="auto" takes the first that exists: full download, 10-stock sample,
    fake data. Pass "raw", "sample" or "fake" to force one.
    """
    order = _ORDER if source == "auto" else [source]
    for name in order:
        folder = CONFIG[name]
        if (folder / "events_raw.csv.gz").exists():
            _say(name, folder)
            return folder
    raise FileNotFoundError(
        f"No data in {', '.join(order)} yet. Run: python src/make_fake_data.py "
        "(fake data for testing code), or build the sample / full download.")


def processed_file(filename, source="auto"):
    """Path of an output file of an earlier notebook, e.g. "events_clean.csv.gz".

    Uses data/processed/ once the earlier notebook has saved it there; until
    then the fake version, so every notebook can run on its own.
    """
    real = CONFIG["processed"] / filename
    if source in ("auto", "processed") and real.exists():
        print(f"Using {filename} from data/processed/.")
        return real
    fake = CONFIG["fake"] / filename
    if source in ("auto", "fake") and fake.exists():
        _say("fake", fake)
        return fake
    raise FileNotFoundError(f"{filename} is not in data/processed/ yet, and no fake version exists. "
                            "Run: python src/make_fake_data.py")


def _say(name, path):
    if name == "fake":
        print(f"*** USING FAKE DATA ({path}). Random numbers: fine for testing code, "
              "never for results. ***")
    elif name == "sample":
        print(f"Using the 10-stock SAMPLE ({path}): for building code, not for results.")
    else:
        print(f"Using the FULL data ({path}).")
