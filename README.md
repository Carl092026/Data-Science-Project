# Analyst Price Targets & Institutional Trustworthiness

Group project for **Fundamentals of Data Science** (Prof. Dr. Harshita Kajaria-Montag, KLU).

## The project

We test whether sell-side banks' 12-month price targets on S&P 500 stocks come true, which banks beat expectations once market conditions are taken into account, and whether that skill persists.

- **Target variable:** `Hit`, whether a price target is reached within 252 trading days (12 months). If the target is above the price, the stock's High must reach it; if below, the Low must.
- **Data:** every analyst rating and price target issued from Jan 2020 to Nov 2025 on current S&P 500 members, plus daily prices.
- **Research questions:**
  - **a) Accuracy and timing:** what share of targets is hit, and how fast?
  - **b) Institutional trustworthiness:** which banks hit their targets more often than a model expects, given gap, sector, volatility and market conditions?
  - **c) Skill persistence:** do bank rankings from 2020–22 predict rankings in 2023–25?

The full plan is in [`docs/project_specification_v2.pdf`](docs/project_specification_v2.pdf).

## Data

| Source                                 | What                                                          | How                    |
| -------------------------------------- | ------------------------------------------------------------- | ---------------------- |
| Yahoo Finance (via `yfinance`)         | Analyst ratings and price targets, daily prices, stock splits | `src/download_data.py` |
| Wikipedia, "List of S&P 500 companies" | Stock universe and GICS sectors                               | `src/download_data.py` |

**Licensing:** Yahoo's data is for personal, non-commercial use only. **Keep this repository private** and don't publish the data anywhere else.

## Team and responsibilities

Each person owns one part end to end: the code, the presentation part and 3–4 report pages.

| Person | Name                    | Notebook                         | Owns                                                             | Report pages                                                 |
| ------ | ----------------------- | -------------------------------- | ---------------------------------------------------------------- | ------------------------------------------------------------ |
| A      | Philip Matern           | `A_data_preparation.ipynb`       | Download, cleaning, rating map, split correction, gap flags      | Business & data understanding, data preparation, limitations |
| B      | Nikita Zaplavskyi       | `B_accuracy_timing.ipynb`        | Outcomes (hit, days to hit, excess return), timing curves, EDA   | Accuracy and timing (question a)                             |
| C      | Carl Schmidt-Didlaukies | `C_prediction_models.ipynb`      | Stock/market features, classifier comparison, tuning, evaluation | Modelling and evaluation                                     |
| D      | Nicolas Lorenz          | `D_bank_trust_persistence.ipynb` | Bank features, bank scores, k-means of banks, persistence        | Bank trust, persistence, reflection (questions b, c)         |

## Repository structure

```
data/
  raw/         original downloaded data; only person A changes these files
  processed/   outputs of each notebook, used as input by the next one
  sample/      10-stock sample for prototyping before the full download is ready
src/
  config.py          CONFIG: every date, threshold, seed and feature list (only A changes it)
  download_data.py   downloads all raw data (person A runs it once)
notebooks/     one notebook per person
docs/          project specification
report/
  figures/     every chart saved from the notebooks, for the report and slides
slides/        the 5-minute presentation
```

### Data flow between notebooks

```
data/raw/*  ->  A  ->  processed/events_clean.csv.gz
                       B  ->  processed/events_outcomes.csv.gz
                              C  ->  processed/model_table.csv.gz
                                     D  ->  bank scores, clusters, persistence results
```

Large files are saved as `.csv.gz` (compressed). `pd.read_csv` reads them directly.

## Setup

1. Clone the repository (in VS Code: _Clone Git Repository_, or `git clone https://github.com/Carl092026/data-science-project`).
2. Use Python 3.13 and create a virtual environment: `python3.13 -m venv .venv`. Activate it, then install the libraries: `python -m pip install -r requirements.txt`.
3. In VS Code, select `.venv` as the notebook kernel. Open your own notebook in `notebooks/` and run the setup cell: it loads `CONFIG` from `src/config.py`.

Person A only: download the data once from the repository root with `python src/download_data.py`. Test it first with `--limit 20`. If it stops or Yahoo blocks requests, run it again: it skips tickers already downloaded.

## Working rules

- **Pull before you start, push when you finish** (VS Code: _Sync Changes_).
- **Only edit your own notebook.** Two people editing the same `.ipynb` causes merge conflicts that are hard to fix.
- **Only person A changes `data/raw/`.** Nobody else re-downloads.
- **Each notebook reads its inputs from and writes its outputs to `data/processed/`.**
- **Save every chart to `report/figures/`** with a descriptive name, e.g. `B_hit_rate_by_gap.png`.
- **Use AI for small functions only,** and check each one on 2–3 events by hand against a Yahoo chart.
- **Write short commit messages** that say what changed, e.g. "Add split correction".

## Timeline

| When                            | Milestone                                                                                                  |
| ------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| Thu 26 Nov                      | Pitch to the professor                                                                                     |
| Fri 27 – Sun 29 Nov             | Full data downloaded and cleaned; B, C, D prototype on the sample                                          |
| Mon 30 Nov – Wed 2 Dec          | Outcomes and features on the full data; first hit-rate tables                                              |
| Thu 3 – Mon 7 Dec               | Model comparison, bank scores, clustering, persistence. **Results frozen Mon 7 Dec**                       |
| Tue 8 Dec – presentation        | 5-minute deck and Q&A rehearsal (last sessions: 10–11 Dec)                                                 |
| By **Sun 20 Dec, midnight AOE** | Robustness checks, report (PDF) and final notebook submitted to Harshita.Montag@klu.org, all members in CC |

**Submission note:** the guide asks for a single Python file or notebook. Plan: merge the four notebooks into `final_submission.ipynb` in the last week.
