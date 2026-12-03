"""
CONFIG: every date, threshold, seed and feature list of the project, in one place.

Functions never type these values themselves: the notebook passes the matching
CONFIG entry as an argument, e.g. clean_events(raw, CONFIG["start"], CONFIG["end"], ...).
A robustness check is then a one-line change here (e.g. horizon=126 for 6 months).

In a notebook (VS Code or Jupyter, started from notebooks/):
    import sys; sys.path.append("../src")
    from config import CONFIG
In Colab, with the repository as the working folder, use sys.path.append("src").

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
    figures=ROOT / "report" / "figures",

    # Block A: which targets we study and how they are cleaned
    start="2020-01-01",                      # first target date
    end="2025-11-24",                        # last target date with a full 12-month window
    rating_words={                           # checked in this order: SELL, BUY, HOLD
        "SELL": ["underperform", "underweight", "sell", "reduce", "negative"],
        "BUY": ["outperform", "overweight", "buy", "positive", "accumulate", "add"],
        "HOLD": ["hold", "neutral", "equal", "perform", "weight", "in-line", "mixed", "peer"],
    },
    firm_aliases={                           # spelling variants in Yahoo's feed (Jan 2021), checked with value_counts()
        "Deutsche bank": "Deutsche Bank",
        "KeyBanc": "Keybanc",
        "ScotiaBank": "Scotiabank",
        },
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
